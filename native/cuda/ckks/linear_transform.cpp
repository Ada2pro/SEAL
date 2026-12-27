// Licensed under the MIT license.

#include "seal/ckks.h"
#include "seal/cuda/linear_transform.h"
#include "seal/util/common.h"
#include <algorithm>
#include <cmath>
#include <set>
#include "diagonal.h"
#include "state.h"

using namespace std;

namespace seal::cuda::ckks
{
    namespace
    {
        using Diagonals = LinearTransformPlan::Diagonals;

        detail::Level data_level(const SEALContext &context, parms_id_type id)
        {
            auto level = context.get_context_data(id);
            if (!level || level->chain_index() > context.first_context_data()->chain_index())
            {
                throw invalid_argument("invalid CKKS data level");
            }
            return level;
        }

        // For each possible power-of-two block size, count actual non-trivial rotations.
        // This also handles merged butterflies whose shifts share a large common stride.
        size_t choose_span(size_t slots, const Diagonals &diagonals, TransformStrategy strategy)
        {
            if (strategy == TransformStrategy::direct)
            {
                return 1;
            }
            if (strategy != TransformStrategy::baby_step_giant_step &&
                strategy != TransformStrategy::fused_baby_step_giant_step)
            {
                throw invalid_argument("unknown transform strategy");
            }
            size_t best = 1, cost = slots + 1;
            for (size_t span = 1; span <= slots; span *= 2)
            {
                set<size_t> baby{ 0 }, giant{ 0 };
                for (auto &entry : diagonals)
                {
                    baby.insert(entry.first % span);
                    giant.insert(entry.first / span);
                }
                auto candidate = baby.size() + giant.size() - 2;
                if (candidate < cost)
                {
                    best = span;
                    cost = candidate;
                }
            }
            return best;
        }

        uint32_t element_for(const detail::Level &level, size_t shift, bool logical)
        {
            if (!shift)
            {
                return 0;
            }
            auto element = level->galois_tool()->get_elt_from_step(static_cast<int>(shift));
            // The factorized embedding uses powers of -3. Odd shifts include conjugation.
            if (logical && (shift & 1))
            {
                element = static_cast<uint32_t>(2 * level->parms().poly_modulus_degree()) - element;
            }
            return element;
        }
    } // namespace

    RotationPlan::RotationPlan(const SEALContext &context) : context_(context)
    {
        if (!context.parameters_set() || context.first_context_data()->parms().scheme() != scheme_type::ckks ||
            !context.using_keyswitching())
        {
            throw invalid_argument("rotation planning requires a CKKS key switching context");
        }
    }

    void RotationPlan::require(uint32_t element, parms_id_type level)
    {
        auto target = data_level(context_, level);
        if (!(element & 1) || element >= 2 * target->parms().poly_modulus_degree())
        {
            throw invalid_argument("invalid rotation element");
        }
        auto found = entries_.find(element);
        if (found == entries_.end() || data_level(context_, found->second)->chain_index() < target->chain_index())
        {
            entries_[element] = level;
        }
    }

    void RotationPlan::merge(const RotationPlan &other)
    {
        if (context_.key_parms_id() != other.context_.key_parms_id())
        {
            throw invalid_argument("incompatible rotation plans");
        }
        for (auto &entry : other.entries_)
        {
            require(entry.first, entry.second);
        }
    }

    const map<uint32_t, parms_id_type> &RotationPlan::entries() const noexcept
    {
        return entries_;
    }

    size_t RotationPlan::bytes() const
    {
        size_t total = 0;
        for (auto &entry : entries_)
        {
            const auto &parms = data_level(context_, entry.second)->parms();
            auto l = parms.coeff_modulus().size();
            total = util::add_safe(total, util::mul_safe(size_t(16), parms.poly_modulus_degree(), l, l + 1));
        }
        return total;
    }

    struct LinearTransformPlan::Impl
    {
        struct Term
        {
            size_t baby;
            DevicePlaintext diagonal;
        };

        struct Group
        {
            uint32_t element;
            vector<Term> terms;
        };

        Impl(
            const DeviceContext &device, parms_id_type id, double input_scale, double output_scale,
            const Diagonals &diagonals, TransformStrategy strategy, bool logical)
            : evaluator(device), rotations(device.context()), level(id), source_scale(input_scale),
              result_scale(output_scale), state(device.state_),
              fused(strategy == TransformStrategy::fused_baby_step_giant_step)
        {
            auto data = data_level(device.context(), id);
            auto next = data->next_context_data();
            if (!next || diagonals.empty())
            {
                throw invalid_argument("an empty transform or a terminal level cannot be used");
            }
            const auto &parms = data->parms();
            size_t slots = parms.poly_modulus_degree() / 2;
            double drop = static_cast<double>(parms.coeff_modulus().back().value());
            double scale = drop * output_scale / input_scale;
            detail::validate_scale(data, input_scale);
            detail::validate_scale(next, output_scale);
            detail::validate_scale(data, scale);
            detail::validate_scale(data, input_scale * scale);
            size_t span = choose_span(slots, diagonals, strategy);
            CKKSEncoder encoder(device.context());
            vector<complex<double>> values(slots);
            Plaintext encoded;
            map<size_t, size_t> baby_indices{ { 0, 0 } };
            size_t previous = slots;
            for (const auto &[shift, diagonal] : diagonals)
            {
                if (shift >= slots || diagonal.size() != slots)
                {
                    throw invalid_argument("invalid transform diagonal");
                }
                auto baby = shift % span, giant = shift - baby;
                if (giant != previous)
                {
                    auto element = element_for(data, giant, logical);
                    if (element)
                    {
                        rotations.require(element, id);
                        info.giant_rotations++;
                    }
                    groups.push_back({ element, {} });
                    previous = giant;
                }
                auto index = baby_indices.emplace(baby, baby_indices.size());
                if (index.second)
                {
                    auto element = element_for(data, baby, logical);
                    rotations.require(element, id);
                    babies.push_back(element);
                }
                // D_(b+g) R_(b+g) = R_g (R_(-g)(D_(b+g)) R_b).
                for (size_t i = 0; i < slots; i++)
                {
                    auto value = diagonal[(i + slots - giant) % slots];
                    if (!isfinite(value.real()) || !isfinite(value.imag()))
                    {
                        throw invalid_argument("non-finite transform diagonal");
                    }
                    values[i] = logical && (i & 1) ? conj(value) : value;
                }
                encoder.encode(values, id, scale, encoded);
                if (encoded.is_zero())
                {
                    throw invalid_argument("transform diagonal vanishes at the requested scale");
                }
                groups.back().terms.push_back({ index.first->second, device.upload(encoded) });
                info.plaintext_bytes += encoded.coeff_count() * sizeof(uint64_t);
            }
            info.baby_rotations = babies.size();
            info.diagonals = diagonals.size();
            device.prepare_transforms();
        }

        Evaluator evaluator;
        RotationPlan rotations;
        TransformInfo info;
        parms_id_type level;
        double source_scale;
        double result_scale;
        shared_ptr<detail::State> state;
        bool fused;
        vector<uint32_t> babies;
        vector<Group> groups;
    };

    LinearTransformPlan::LinearTransformPlan(
        const DeviceContext &device, parms_id_type level, double input_scale, double output_scale,
        const Diagonals &diagonals, TransformStrategy strategy)
        : LinearTransformPlan(device, level, input_scale, output_scale, diagonals, strategy, false)
    {}

    LinearTransformPlan::LinearTransformPlan(
        const DeviceContext &device, parms_id_type level, double input_scale, double output_scale,
        const Diagonals &diagonals, TransformStrategy strategy, bool logical_slots)
        : impl_(make_shared<Impl>(device, level, input_scale, output_scale, diagonals, strategy, logical_slots))
    {}

    const RotationPlan &LinearTransformPlan::rotations() const noexcept
    {
        return impl_->rotations;
    }

    TransformInfo LinearTransformPlan::info() const noexcept
    {
        return impl_->info;
    }

    void LinearTransformPlan::apply(
        const DeviceCiphertext &input, const DeviceGaloisKeys &keys, DeviceCiphertext &output,
        LinearTransformWorkspace &work) const
    {
        const auto &plan = *impl_;
        const auto &gpu = plan.evaluator;
        if (input.size() != 2 || input.parms_id() != plan.level || !util::are_close(input.scale(), plan.source_scale))
        {
            throw invalid_argument("unexpected linear transform input");
        }
        if (work.babies_.size() < plan.babies.size())
        {
            work.babies_.resize(plan.babies.size());
        }
        for (size_t i = 0; i < plan.babies.size(); i++)
        {
            gpu.apply_galois(input, plan.babies[i], keys, work.babies_[i]);
        }
        bool first_group = true;
        for (auto &group : plan.groups)
        {
            if (plan.fused && group.terms.size() > 1 && group.terms.size() <= detail::DiagonalGroup::capacity)
            {
                auto &source = detail::read(input.storage_, plan.state);
                auto &target = detail::write(work.group_.storage_, plan.state);
                detail::DiagonalGroup batch{};
                unsigned count = 0;
                for (auto &term : group.terms)
                {
                    auto &x = term.baby ? work.babies_[term.baby - 1] : input;
                    batch.inputs[count] = detail::read(x.storage_, plan.state).words.data();
                    batch.weights[count] = detail::read(term.diagonal.storage_, plan.state).words.data();
                    count++;
                }
                auto scale = source.scale * group.terms.front().diagonal.scale();
                detail::Output result(target, source.level, 2, scale, false);
                unsigned *transparent = nullptr;
#ifdef SEAL_THROW_ON_TRANSPARENT_CIPHERTEXT
                transparent = plan.state->transparent.data();
#endif
                detail::diagonal_product(
                    batch, count, { source.degree(), source.limbs(), 2 }, plan.state->primes.data(), result.data(),
                    transparent, plan.state->stream.get());
                result.commit();
            }
            else
            {
                bool first_term = true;
                for (auto &term : group.terms)
                {
                    auto &x = term.baby ? work.babies_[term.baby - 1] : input;
                    gpu.multiply_plain(x, term.diagonal, first_term ? work.group_ : work.term_);
                    if (!first_term)
                    {
                        gpu.add(work.group_, work.term_, work.group_);
                    }
                    first_term = false;
                }
            }
            if (group.element)
            {
                gpu.apply_galois(work.group_, group.element, keys, work.group_);
            }
            if (first_group)
            {
                swap(work.total_, work.group_);
            }
            else
            {
                gpu.add(work.total_, work.group_, work.total_);
            }
            first_group = false;
        }
        gpu.rescale_to_next(work.total_, output);
        // The plaintext scale includes the exact dropped prime. Align floating-point roundoff only.
        output.set_scale(plan.result_scale);
    }
} // namespace seal::cuda::ckks
