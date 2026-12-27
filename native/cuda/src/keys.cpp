// Licensed under the MIT license.

#include "seal/valcheck.h"
#include "seal/util/numth.h"
#include "keys.h"
#include <algorithm>
#include <cstdlib>
#include "levels.h"
#include "rns.h"

using namespace std;

namespace seal::cuda
{
    namespace detail
    {
        const SwitchKey &KeyStorage::at(size_t index, size_t limbs) const
        {
            auto found = keys.find(index);
            if (found == keys.end() || found->second->limbs < limbs)
            {
                throw invalid_argument("evaluation key not present at this level");
            }
            return *found->second;
        }

        const KeyStorage &require_keys(const unique_ptr<KeyStorage> &keys, const shared_ptr<State> &state)
        {
            if (!keys || keys->state != state)
            {
                throw invalid_argument("invalid device evaluation keys");
            }
            return *keys;
        }

        template <typename Host>
        void import(
            const Host &source, const shared_ptr<State> &state, parms_id_type id, unique_ptr<KeyStorage> &destination)
        {
            auto &context = state->context;
            auto level = context.get_context_data(id);
            if (!context.using_keyswitching() || !level ||
                level->chain_index() > context.first_context_data()->chain_index() || !source.size() ||
                !is_metadata_valid_for(source, context) || !is_valid_for(source, context) ||
                (destination && destination->state != state))
            {
                throw invalid_argument("invalid evaluation keys or target level");
            }
            auto n = level->parms().poly_modulus_degree();
            auto limbs = level->parms().coeff_modulus().size();
            auto special = context.key_context_data()->parms().coeff_modulus().size() - 1;
            if (source.data().size() > n)
            {
                throw invalid_argument("invalid evaluation key index");
            }
            state->prepare_transforms();
            auto incoming = make_unique<KeyStorage>(state);
            vector<Word> packed(util::mul_safe(size_t(2), n, limbs, limbs + 1));
            for (size_t index = 0; index < source.data().size(); index++)
            {
                auto &digits = source.data()[index];
                if (digits.empty())
                {
                    continue;
                }
                if (destination && destination->keys.count(index))
                {
                    throw invalid_argument("duplicate evaluation key");
                }
                auto key = make_unique<SwitchKey>(state->stream, limbs);
                auto output = packed.data();
                for (size_t j = 0; j < limbs; j++)
                {
                    for (size_t k = 0; k < 2; k++)
                    {
                        auto input = digits[j].data().data(k);
                        output = copy_n(input, n * limbs, output);
                        output = copy_n(input + special * n, n, output);
                    }
                }
                key->data.upload(packed.data(), packed.size());
                incoming->keys.emplace(index, std::move(key));
            }
            if (destination)
            {
                destination->keys.merge(incoming->keys);
            }
            else
            {
                destination = std::move(incoming);
            }
        }

        void switch_component(
            const Storage &input, const SwitchKey &key, size_t power, uint32_t element, const Word *addend,
            Word *destination)
        {
            auto &state = *input.state;
            auto stream = state.stream.get();
            auto n = input.degree(), limbs = input.limbs(), stride = input.stride();
            auto special = state.context.key_context_data()->parms().coeff_modulus().size() - 1;
            auto primes = state.primes.data();
            auto active = state.transforms->view(primes);
            auto extra = state.transforms->view(primes, special);
            state.workspace.reserve((limbs + 5) * stride + 2 * n);
            auto permuted = state.workspace.data();
            auto target = permuted + stride;
            auto digits = target + stride;
            auto products = digits + (limbs + 1) * stride;
            auto last = products + 2 * stride;
            size_t addend_size = 2;
            if (element)
            {
                permute_ntt(input.words.data(), permuted, { n, limbs, 2 }, element, stream);
                addend = permuted;
                addend_size = 1;
            }
            else
            {
                check(
                    cudaMemcpyAsync(
                        target, input.words.data() + power * stride, stride * sizeof(Word), cudaMemcpyDeviceToDevice,
                        stream),
                    "copy key switching operand");
            }

            // SEAL's decomposition uses unsigned coefficient digits. A centered lift here
            // would produce a different ciphertext even if the decrypted values were close.
            transform(target, { n, limbs, 1 }, active, true, stream);
            expand_digits(target, digits, { n, limbs, 1 }, primes, special, stream);
            transform(digits, { n, limbs, limbs }, active, false, stream);
            transform(digits + limbs * stride, { n, 1, limbs }, extra, false, stream);
            key_product(digits, key.data.data(), key.limbs, products, { n, limbs, 2 }, primes, special, stream);

            // The decomposition is now dead, so its first two polynomials can hold the correction.
            mod_down(state, { n, limbs, 2 }, products, stride, last, special, digits, addend, addend_size, destination);
        }
    } // namespace detail

    template <typename Host>
    DeviceKeys<Host>::DeviceKeys() noexcept = default;

    template <typename Host>
    DeviceKeys<Host>::~DeviceKeys() = default;

    template <typename Host>
    DeviceKeys<Host>::DeviceKeys(DeviceKeys &&) noexcept = default;

    template <typename Host>
    DeviceKeys<Host> &DeviceKeys<Host>::operator=(DeviceKeys &&) noexcept = default;

    template <typename Host>
    size_t DeviceKeys<Host>::size() const noexcept
    {
        return storage_ ? storage_->keys.size() : 0;
    }

    template <typename Host>
    size_t DeviceKeys<Host>::bytes() const noexcept
    {
        size_t total = 0;
        if (storage_)
        {
            for (auto &entry : storage_->keys)
            {
                total += entry.second->data.capacity() * sizeof(detail::Word);
            }
        }
        return total;
    }

    template class DeviceKeys<RelinKeys>;
    template class DeviceKeys<GaloisKeys>;

    DeviceRelinKeys DeviceContext::upload(const RelinKeys &source) const
    {
        DeviceRelinKeys result;
        detail::import(source, state_, state_->context.first_parms_id(), result.storage_);
        return result;
    }

    DeviceGaloisKeys DeviceContext::upload(const GaloisKeys &source) const
    {
        DeviceGaloisKeys result;
        append(source, state_->context.first_parms_id(), result);
        return result;
    }

    void DeviceContext::append(const GaloisKeys &source, parms_id_type max_level, DeviceGaloisKeys &destination) const
    {
        detail::import(source, state_, max_level, destination.storage_);
    }

    void Evaluator::relinearize(
        const DeviceCiphertext &a, const DeviceRelinKeys &keys, DeviceCiphertext &destination) const
    {
        auto &input = detail::read(a.storage_, state_);
        auto &storage = detail::require_keys(keys.storage_, state_);
        if (input.size == 2)
        {
            mod_switch_to(a, a.parms_id(), destination);
            return;
        }
        for (size_t power = 2; power < input.size; power++)
        {
            storage.at(RelinKeys::get_index(power), input.limbs());
        }
        detail::Output result(detail::write(destination.storage_, state_), input.level, 2, input.scale, false);
        auto addend = input.words.data();
        for (size_t power = input.size - 1; power >= 2; power--)
        {
            auto &key = storage.at(RelinKeys::get_index(power), input.limbs());
            detail::switch_component(input, key, power, 0, addend, result.data());
            addend = result.data();
        }
        result.commit();
    }

    void Evaluator::apply_galois(
        const DeviceCiphertext &a, uint32_t element, const DeviceGaloisKeys &keys, DeviceCiphertext &destination) const
    {
        auto &input = detail::read(a.storage_, state_);
        if (input.size != 2 || !(element & 1) || element >= 2 * input.degree())
        {
            throw invalid_argument("invalid Galois operation");
        }
        auto &storage = detail::require_keys(keys.storage_, state_);
        auto &key = storage.at(GaloisKeys::get_index(element), input.limbs());
        detail::Output result(detail::write(destination.storage_, state_), input.level, 2, input.scale, false);
        detail::switch_component(input, key, 1, element, nullptr, result.data());
        result.commit();
    }

    void Evaluator::rotate_vector(
        const DeviceCiphertext &a, int steps, const DeviceGaloisKeys &keys, DeviceCiphertext &destination) const
    {
        auto &input = detail::read(a.storage_, state_);
        auto &storage = detail::require_keys(keys.storage_, state_);
        if (!steps)
        {
            mod_switch_to(a, a.parms_id(), destination);
            return;
        }
        auto tool = input.level->galois_tool();
        auto element = tool->get_elt_from_step(steps);
        if (storage.keys.count(GaloisKeys::get_index(element)))
        {
            apply_galois(a, element, keys, destination);
            return;
        }

        // Match SEAL's signed power-of-two decomposition and validate it before modifying an alias.
        vector<uint32_t> elements;
        for (int part : util::naf(steps))
        {
            if (static_cast<size_t>(abs(part)) != input.degree() / 2)
            {
                auto next = tool->get_elt_from_step(part);
                storage.at(GaloisKeys::get_index(next), input.limbs());
                elements.push_back(next);
            }
        }
        const DeviceCiphertext *current = &a;
        for (auto next : elements)
        {
            apply_galois(*current, next, keys, destination);
            current = &destination;
        }
    }

    void Evaluator::complex_conjugate(
        const DeviceCiphertext &a, const DeviceGaloisKeys &keys, DeviceCiphertext &destination) const
    {
        auto &input = detail::read(a.storage_, state_);
        apply_galois(a, static_cast<uint32_t>(2 * input.degree() - 1), keys, destination);
    }
} // namespace seal::cuda
