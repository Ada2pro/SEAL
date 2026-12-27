// Licensed under the MIT license.

#include "seal/cuda/linear_transform.h"
#include "seal/util/ntt.h"
#include <algorithm>
#include <cmath>
#include "state.h"

using namespace std;

namespace seal::cuda::ckks
{
    namespace
    {
        using Complex = complex<double>;
        using Diagonals = LinearTransformPlan::Diagonals;

        // Left-multiply a sparse diagonal map by one two-input butterfly stage.
        // Each row reads its current slot and the one at offset +/- h.
        Diagonals compose(const Diagonals &input, size_t slots, size_t h, bool inverse)
        {
            vector<Complex> twiddles(h);
            size_t modulus = 8 * h, exponent = 1;
            double unit = 2 * acos(-1.0) / static_cast<double>(modulus);
            for (size_t j = 0; j < h; j++)
            {
                auto angle = static_cast<double>(exponent) * unit;
                twiddles[j] = polar(inverse ? 0.5 : 1.0, inverse ? -angle : angle);
                exponent = (exponent * (modulus - 3)) % modulus;
            }
            Diagonals result;
            for (auto &[shift, diagonal] : input)
            {
                auto &same = result.try_emplace(shift, slots).first->second;
                auto &plus = result.try_emplace((shift + h) % slots, slots).first->second;
                auto &minus = result.try_emplace((shift + slots - h) % slots, slots).first->second;
                for (size_t i = 0; i < slots; i += 2 * h)
                {
                    for (size_t j = 0; j < h; j++)
                    {
                        auto a = i + j, b = a + h;
                        const auto &w = twiddles[j];
                        same[a] += inverse ? 0.5 * diagonal[a] : diagonal[a];
                        same[b] -= w * diagonal[b];
                        plus[a] += inverse ? 0.5 * diagonal[b] : w * diagonal[b];
                        minus[b] += inverse ? w * diagonal[a] : diagonal[a];
                    }
                }
            }
            return result;
        }

        Diagonals make_layer(size_t slots, size_t start, size_t count, bool inverse, double factor)
        {
            Diagonals diagonals;
            diagonals.emplace(0, vector<Complex>(slots, factor));
            for (size_t i = start; i < start + count; i++)
            {
                size_t h = inverse ? slots >> (i + 1) : size_t(1) << i;
                diagonals = compose(diagonals, slots, h, inverse);
            }
            return diagonals;
        }

        // In the logical ordering all roots have exponent 1 mod 4. X^(N/2) is exactly i.
        // A coefficient monomial at scale one avoids a level for splitting or combining channels.
        DevicePlaintext monomial(const DeviceContext &device, const detail::Level &level, bool negative)
        {
            const auto &parms = level->parms();
            size_t n = parms.poly_modulus_degree();
            const auto &primes = parms.coeff_modulus();
            Plaintext plain(n * primes.size());
            plain.set_zero();
            for (size_t i = 0; i < primes.size(); i++)
            {
                auto limb = plain.data() + i * n;
                limb[n / 2] = negative ? primes[i].value() - 1 : 1;
                util::ntt_negacyclic_harvey(limb, level->small_ntt_tables()[i]);
            }
            plain.parms_id() = level->parms_id();
            plain.scale() = 1;
            return device.upload(plain);
        }
    } // namespace

    struct DFTPlan::Impl
    {
        Impl(const DeviceContext &device, const DFTParameters &parameters)
            : evaluator(device), rotations(device.context()), direction(parameters.direction)
        {
            const auto &context = device.context();
            auto first = context.get_context_data(parameters.input_level);
            bool inverse = direction == DFTDirection::coeff_to_slot;
            if ((!inverse && direction != DFTDirection::slot_to_coeff) || !first ||
                first->chain_index() > context.first_context_data()->chain_index() ||
                first->chain_index() < parameters.layers.size() || parameters.layers.empty() ||
                !isnormal(parameters.multiplier))
            {
                throw invalid_argument("invalid DFT parameters or insufficient levels");
            }
            auto n = first->parms().poly_modulus_degree();
            size_t slots = n / 2, stages = 0;
            for (size_t width = 1; width < slots; width *= 2)
            {
                stages++;
            }
            auto level = first;
            size_t total = 0;
            for (auto &layer : parameters.layers)
            {
                // Bound the number of diagonals per layer independently of the ring degree.
                if (!layer.stages || layer.stages > 8)
                {
                    throw invalid_argument("a DFT layer must merge between one and eight stages");
                }
                total += layer.stages;
                level = level->next_context_data();
                detail::validate_scale(level, layer.output_scale);
            }
            if (total != stages)
            {
                throw invalid_argument("DFT layers must cover every stage exactly once");
            }
            detail::validate_scale(first, parameters.input_scale);
            level = first;
            double scale = parameters.input_scale;
            // Absorb the split's factor of 1/2 and distribute the multiplier across the layers.
            double factor =
                pow(abs(parameters.multiplier) * (inverse ? 0.5 : 1.0),
                    1.0 / static_cast<double>(parameters.layers.size()));
            size_t start = 0;
            for (auto &layer : parameters.layers)
            {
                double gain = !start && parameters.multiplier < 0 ? -factor : factor;
                auto diagonals = make_layer(slots, start, layer.stages, inverse, gain);
                maps.push_back(LinearTransformPlan(
                    device, level->parms_id(), scale, layer.output_scale, diagonals, parameters.strategy, true));
                auto &map = maps.back();
                rotations.merge(map.rotations());
                info.push_back(map.info());
                bytes += map.info().plaintext_bytes;
                start += layer.stages;
                level = level->next_context_data();
                scale = layer.output_scale;
            }
            if (inverse)
            {
                rotations.require(static_cast<uint32_t>(2 * n - 1), level->parms_id());
            }
            auto mono_level = inverse ? level : first;
            unit = monomial(device, mono_level, inverse);
            bytes += n * mono_level->parms().coeff_modulus().size() * sizeof(uint64_t);
            result_level = level->parms_id();
            result_scale = scale;
        }

        Evaluator evaluator;
        RotationPlan rotations;
        DFTDirection direction;
        vector<LinearTransformPlan> maps;
        vector<TransformInfo> info;
        DevicePlaintext unit;
        size_t bytes = 0;
        parms_id_type result_level;
        double result_scale;
    };

    DFTPlan::DFTPlan(const DeviceContext &device, const DFTParameters &parameters)
        : impl_(make_shared<Impl>(device, parameters))
    {}

    const RotationPlan &DFTPlan::rotations() const noexcept
    {
        return impl_->rotations;
    }

    const vector<TransformInfo> &DFTPlan::layers() const noexcept
    {
        return impl_->info;
    }

    size_t DFTPlan::plaintext_bytes() const noexcept
    {
        return impl_->bytes;
    }

    parms_id_type DFTPlan::output_level() const noexcept
    {
        return impl_->result_level;
    }

    double DFTPlan::output_scale() const noexcept
    {
        return impl_->result_scale;
    }

    void DFTPlan::coeff_to_slot(
        const DeviceCiphertext &input, const DeviceGaloisKeys &keys, DeviceCiphertext &real, DeviceCiphertext &imag,
        DFTWorkspace &work) const
    {
        const auto &plan = *impl_;
        if (plan.direction != DFTDirection::coeff_to_slot || &real == &imag)
        {
            throw invalid_argument("invalid coefficient-to-slot call");
        }
        const DeviceCiphertext *current = &input;
        for (const auto &layer : plan.maps)
        {
            layer.apply(*current, keys, work.value_, work.linear_);
            current = &work.value_;
        }
        plan.evaluator.complex_conjugate(work.value_, keys, work.temporary_);
        plan.evaluator.add(work.value_, work.temporary_, real);
        plan.evaluator.sub(work.value_, work.temporary_, imag);
        plan.evaluator.multiply_plain(imag, plan.unit, imag);
    }

    void DFTPlan::slot_to_coeff(
        const DeviceCiphertext &real, const DeviceCiphertext &imag, const DeviceGaloisKeys &keys,
        DeviceCiphertext &output, DFTWorkspace &work) const
    {
        const auto &plan = *impl_;
        if (plan.direction != DFTDirection::slot_to_coeff)
        {
            throw invalid_argument("invalid slot-to-coefficient call");
        }
        plan.evaluator.multiply_plain(imag, plan.unit, work.temporary_);
        plan.evaluator.add(real, work.temporary_, work.value_);
        for (auto &layer : plan.maps)
        {
            auto &destination = &layer == &plan.maps.back() ? output : work.value_;
            layer.apply(work.value_, keys, destination, work.linear_);
        }
    }
} // namespace seal::cuda::ckks
