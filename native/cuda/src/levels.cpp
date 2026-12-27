// Licensed under the MIT license.

#include "levels.h"
#include "rns.h"

using namespace std;

namespace seal::cuda
{
    namespace detail
    {
        void State::prepare_transforms()
        {
            stream.check_device();
            if (transforms)
            {
                return;
            }
            auto key = context.key_context_data();
            auto count = key->parms().coeff_modulus().size();
            vector<Multiplier> factors(count * count);
            for (auto level = key; level; level = level->next_context_data())
            {
                auto last = level->parms().coeff_modulus().size() - 1;
                auto entries = level->rns_tool()->inv_q_last_mod_q();
                for (size_t i = 0; i < last; i++)
                {
                    factors[last * count + i] = { entries[i].operand, entries[i].quotient };
                }
            }
            inverses.upload(factors.data(), factors.size());
            transforms = make_unique<NTTTables>(stream, key->small_ntt_tables(), count);
        }

        void mod_down(
            State &state, Shape destination, const Word *input, size_t input_stride, Word *last, size_t last_index,
            Word *correction, const Word *addend, size_t addend_size, Word *output)
        {
            auto stream = state.stream.get();
            auto primes = state.primes.data();
            auto count = state.context.key_context_data()->parms().coeff_modulus().size();
            transform(
                last, { destination.degree, 1, destination.batch }, state.transforms->view(primes, last_index), true,
                stream);
            lift_centered(last, correction, destination, primes, last_index, stream);
            transform(correction, destination, state.transforms->view(primes), false, stream);
            divide_and_add(
                input, input_stride, correction, addend, addend_size, output, destination, primes,
                state.inverses.data() + last_index * count, stream);
        }

        Level next_level(const Storage &input)
        {
            auto level = input.level->next_context_data();
            if (!level)
            {
                throw invalid_argument("end of modulus switching chain");
            }
            return level;
        }

        Level lower_level(const Storage &input, parms_id_type id)
        {
            auto target = input.state->context.get_context_data(id);
            if (!target || target->chain_index() > input.level->chain_index())
            {
                throw invalid_argument("invalid modulus switching target");
            }
            validate_scale(target, input.scale);
            return target;
        }
    } // namespace detail

    void DeviceContext::prepare_transforms() const
    {
        state_->prepare_transforms();
    }

    void Evaluator::mod_switch_to_next(const DeviceCiphertext &a, DeviceCiphertext &destination) const
    {
        mod_switch_to(a, detail::next_level(detail::read(a.storage_, state_))->parms_id(), destination);
    }

    void Evaluator::mod_switch_to_next(const DevicePlaintext &a, DevicePlaintext &destination) const
    {
        mod_switch_to(a, detail::next_level(detail::read(a.storage_, state_))->parms_id(), destination);
    }

    void Evaluator::mod_switch_to(const DeviceCiphertext &a, parms_id_type id, DeviceCiphertext &destination) const
    {
        auto &input = detail::read(a.storage_, state_);
        auto level = detail::lower_level(input, id);
        auto &out = detail::write(destination.storage_, state_);
        if (&input == &out && level == input.level)
        {
            return;
        }
        detail::Output result(out, level, input.size, input.scale, &input == &out);
        auto width = input.degree() * level->parms().coeff_modulus().size() * sizeof(detail::Word);
        detail::check(
            cudaMemcpy2DAsync(
                result.data(), width, input.words.data(), input.stride() * sizeof(detail::Word), width, input.size,
                cudaMemcpyDeviceToDevice, state_->stream.get()),
            "drop ciphertext moduli");
        result.commit();
    }

    void Evaluator::mod_switch_to(const DevicePlaintext &a, parms_id_type id, DevicePlaintext &destination) const
    {
        auto &input = detail::read(a.storage_, state_);
        auto level = detail::lower_level(input, id);
        auto &out = detail::write(destination.storage_, state_);
        if (&input != &out)
        {
            auto count = input.degree() * level->parms().coeff_modulus().size();
            out.words.reserve(count);
            detail::check(
                cudaMemcpyAsync(
                    out.words.data(), input.words.data(), count * sizeof(detail::Word), cudaMemcpyDeviceToDevice,
                    state_->stream.get()),
                "drop plaintext moduli");
        }
        out.level = level;
        out.size = 1;
        out.scale = input.scale;
    }

    void Evaluator::rescale_to_next(const DeviceCiphertext &a, DeviceCiphertext &destination) const
    {
        auto &input = detail::read(a.storage_, state_);
        auto next = detail::next_level(input);
        auto dropped = input.level->parms().coeff_modulus().back().value();
        double new_scale = input.scale / static_cast<double>(dropped);
        detail::validate_scale(next, new_scale);
        state_->prepare_transforms();
        auto n = input.degree(), limbs = input.limbs() - 1;
        state_->workspace.reserve(input.stride() * input.size);
        auto last = state_->workspace.data();
        auto correction = last + n * input.size;
        auto &out = detail::write(destination.storage_, state_);
        detail::Output result(out, next, input.size, new_scale, &input == &out);
        auto bytes = n * sizeof(detail::Word);
        detail::check(
            cudaMemcpy2DAsync(
                last, bytes, input.words.data() + n * limbs, input.stride() * sizeof(detail::Word), bytes, input.size,
                cudaMemcpyDeviceToDevice, state_->stream.get()),
            "gather last residues");
        detail::mod_down(
            *state_, { n, limbs, input.size }, input.words.data(), input.stride(), last, limbs, correction, nullptr, 0,
            result.data());
        result.commit();
    }
} // namespace seal::cuda
