// Licensed under the MIT license.

#include "seal/valcheck.h"
#include <cmath>
#include "evaluate.h"
#include "state.h"

using namespace std;

namespace seal::cuda
{
    const SEALContext &DeviceContext::context() const noexcept
    {
        return state_->context;
    }

    namespace detail
    {
        State::State(const SEALContext &source) : context(source)
        {
            auto moduli = make_primes(context.key_context_data()->parms().coeff_modulus());
            primes.upload(moduli.data(), moduli.size());
#ifdef SEAL_THROW_ON_TRANSPARENT_CIPHERTEXT
            unsigned zero = 0;
            transparent.upload(&zero, 1);
#endif
        }

        void State::synchronize()
        {
#ifdef SEAL_THROW_ON_TRANSPARENT_CIPHERTEXT
            unsigned flag = 0;
            transparent.download(&flag, 1);
            if (flag)
            {
                check(cudaMemsetAsync(transparent.data(), 0, sizeof(unsigned), stream.get()), "reset result flag");
                throw logic_error("a CUDA operation produced a transparent ciphertext");
            }
#else
            stream.synchronize();
#endif
        }

        void validate_scale(const Level &level, double scale)
        {
            if (!isnormal(scale) || scale <= 0 ||
                static_cast<int>(log2(scale)) >= level->total_coeff_modulus_bit_count())
            {
                throw invalid_argument("scale out of bounds");
            }
        }

        const Storage &require_value(const unique_ptr<Storage> &object)
        {
            if (!object || !object->size)
            {
                throw invalid_argument("uninitialized device object");
            }
            return *object;
        }

        const Storage &read(const unique_ptr<Storage> &object, const shared_ptr<State> &state)
        {
            auto &data = require_value(object);
            if (data.state != state)
            {
                throw invalid_argument("device context mismatch");
            }
            return data;
        }

        Storage &write(unique_ptr<Storage> &object, const shared_ptr<State> &state)
        {
            state->stream.check_device();
            if (!object)
            {
                object = make_unique<Storage>(state);
            }
            else if (object->state != state)
            {
                throw invalid_argument("destination belongs to a different device context");
            }
            return *object;
        }

        Output::Output(Storage &destination, Level level, size_t size, double scale, bool use_scratch)
            : destination_(destination), level_(std::move(level)), size_(size), scale_(scale),
              buffer_(use_scratch ? destination.state->scratch : destination.words)
        {
            if (size_ < SEAL_CIPHERTEXT_SIZE_MIN || size_ > SEAL_CIPHERTEXT_SIZE_MAX)
            {
                throw invalid_argument("invalid ciphertext size");
            }
            validate_scale(level_, scale_);
            auto &parms = level_->parms();
            buffer_.reserve(util::mul_safe(size_, parms.poly_modulus_degree(), parms.coeff_modulus().size()));
        }

        void Output::commit()
        {
#ifdef SEAL_THROW_ON_TRANSPARENT_CIPHERTEXT
            auto &parms = level_->parms();
            auto stride = parms.poly_modulus_degree() * parms.coeff_modulus().size();
            auto &state = *destination_.state;
            check_transparent(data() + stride, stride * (size_ - 1), state.transparent.data(), state.stream.get());
#endif
            if (&buffer_ != &destination_.words)
            {
                destination_.words.swap(buffer_);
            }
            destination_.level = level_;
            destination_.size = size_;
            destination_.scale = scale_;
        }
    } // namespace detail

    template <typename Host>
    DeviceObject<Host>::DeviceObject() noexcept = default;

    template <typename Host>
    DeviceObject<Host>::~DeviceObject() = default;

    template <typename Host>
    DeviceObject<Host>::DeviceObject(DeviceObject &&) noexcept = default;

    template <typename Host>
    DeviceObject<Host> &DeviceObject<Host>::operator=(DeviceObject &&) noexcept = default;

    template <typename Host>
    size_t DeviceObject<Host>::size() const noexcept
    {
        return storage_ ? storage_->size : 0;
    }

    template <typename Host>
    parms_id_type DeviceObject<Host>::parms_id() const
    {
        return detail::require_value(storage_).level->parms_id();
    }

    template <typename Host>
    size_t DeviceObject<Host>::chain_index() const
    {
        return detail::require_value(storage_).level->chain_index();
    }

    template <typename Host>
    double DeviceObject<Host>::scale() const
    {
        return detail::require_value(storage_).scale;
    }

    template <typename Host>
    void DeviceObject<Host>::set_scale(double scale)
    {
        detail::validate_scale(detail::require_value(storage_).level, scale);
        storage_->scale = scale;
    }

    template class DeviceObject<Ciphertext>;
    template class DeviceObject<Plaintext>;

    DeviceContext::DeviceContext(const SEALContext &context)
    {
        if (!context.parameters_set() || context.first_context_data()->parms().scheme() != scheme_type::ckks)
        {
            throw invalid_argument("CUDA requires a valid CKKS context");
        }
        state_ = make_shared<detail::State>(context);
    }

    DeviceCiphertext DeviceContext::upload(const Ciphertext &source) const
    {
        DeviceCiphertext result;
        upload(source, result);
        return result;
    }

    DevicePlaintext DeviceContext::upload(const Plaintext &source) const
    {
        DevicePlaintext result;
        upload(source, result);
        return result;
    }

    void DeviceContext::upload(const Ciphertext &source, DeviceCiphertext &destination) const
    {
        if (!source.is_ntt_form() || source.size() < SEAL_CIPHERTEXT_SIZE_MIN || !is_valid_for(source, state_->context))
        {
            throw invalid_argument("invalid CKKS ciphertext");
        }
        auto level = state_->context.get_context_data(source.parms_id());
        detail::validate_scale(level, source.scale());
        auto &data = detail::write(destination.storage_, state_);
        data.words.upload(source.data(), source.size() * source.poly_modulus_degree() * source.coeff_modulus_size());
        data.level = std::move(level);
        data.size = source.size();
        data.scale = source.scale();
    }

    void DeviceContext::upload(const Plaintext &source, DevicePlaintext &destination) const
    {
        if (!source.is_ntt_form() || !is_valid_for(source, state_->context))
        {
            throw invalid_argument("invalid CKKS plaintext");
        }
        auto level = state_->context.get_context_data(source.parms_id());
        detail::validate_scale(level, source.scale());
        auto &data = detail::write(destination.storage_, state_);
        data.words.upload(source.data(), source.coeff_count());
        data.level = std::move(level);
        data.size = 1;
        data.scale = source.scale();
    }

    Ciphertext DeviceContext::download(const DeviceCiphertext &source) const
    {
        auto &data = detail::read(source.storage_, state_);
        Ciphertext result;
        result.resize(state_->context, data.level->parms_id(), data.size);
        result.is_ntt_form() = true;
        result.scale() = data.scale;
        data.words.download(result.data(), data.size * data.stride());
        synchronize();
        return result;
    }

    Plaintext DeviceContext::download(const DevicePlaintext &source) const
    {
        auto &data = detail::read(source.storage_, state_);
        Plaintext result(data.stride());
        result.parms_id() = data.level->parms_id();
        result.scale() = data.scale;
        data.words.download(result.data(), data.stride());
        synchronize();
        return result;
    }

    void DeviceContext::synchronize() const
    {
        state_->synchronize();
    }

    void DeviceContext::trim() const
    {
        synchronize();
        state_->stream.trim();
    }

    size_t DeviceContext::peak_memory_bytes() const
    {
        return state_->stream.peak_bytes();
    }
} // namespace seal::cuda
