// Licensed under the MIT license.

#include "seal/ckks.h"
#include "seal/cuda/modular_reduction.h"
#include <algorithm>
#include <cmath>
#include "state.h"

using namespace std;

namespace seal::cuda::ckks
{
    namespace
    {
        using Coefficients = vector<double>;

        void trim(Coefficients &c)
        {
            while (c.size() > 1 && abs(c.back()) < 1e-13)
            {
                c.pop_back();
            }
        }

        // Project the even cosine onto the Chebyshev basis at Gauss-Chebyshev nodes.
        // Use a separate grid, including both endpoints, to catch unsuitable parameter sets.
        Coefficients approximate_cosine(const EvalModParameters &p, double &observed)
        {
            size_t limit = size_t(1) << p.polynomial_depth;
            size_t samples = 4 * limit;
            long double pi = acos(-1.0L);
            long double frequency = 2 * pi * p.range / static_cast<long double>(size_t(1) << p.double_angles);
            if (frequency >= static_cast<long double>(limit))
            {
                throw invalid_argument("cosine frequency exceeds the polynomial budget");
            }
            vector<long double> sums(limit);
            for (size_t j = 0; j < samples; j++)
            {
                auto angle = pi * (static_cast<long double>(j) + 0.5L) / samples;
                auto value = cos(frequency * cos(angle));
                for (size_t k = 0; k < limit; k += 2)
                {
                    sums[k] += value * cos(k * angle);
                }
            }
            Coefficients c(limit);
            for (size_t k = 0; k < limit; k += 2)
            {
                c[k] = static_cast<double>((k ? 2 : 1) * sums[k] / samples);
            }
            trim(c);
            observed = 0;
            for (size_t j = 0; j <= samples * 4; j++)
            {
                long double x = static_cast<long double>(j) / (2 * samples) - 1;
                long double previous = 1, current = x, approximation = c[0];
                for (size_t k = 2; k < c.size(); k++)
                {
                    auto next = 2 * x * current - previous;
                    approximation += c[k] * next;
                    previous = current;
                    current = next;
                }
                observed = max(observed, static_cast<double>(abs(approximation - cos(frequency * x))));
            }
            if (c.size() < 3 || !isfinite(observed) || observed > 1e-8)
            {
                throw invalid_argument("insufficient cosine approximation accuracy");
            }
            return c;
        }

        // For even P of degree below 2m use P = T_m Q + R and
        // 2 T_m T_j = T_(m+j) + T_(m-j). Both Q and R have degree below m.
        struct Polynomial
        {
            size_t depth = 0;
            double scale = 0;
            DevicePlaintext factor;
            DevicePlaintext offset;
            unique_ptr<Polynomial> quotient;
            unique_ptr<Polynomial> remainder;
        };

        struct Preparation
        {
            const DeviceContext &device;
            const vector<detail::Level> &levels;
            const vector<double> &powers;
            CKKSEncoder encoder;
            size_t bytes = 0;

            DevicePlaintext constant(double value, size_t index, double scale, bool required = true)
            {
                detail::validate_scale(levels.at(index), scale);
                Plaintext encoded;
                encoder.encode(value, levels[index]->parms_id(), scale, encoded);
                if (encoded.is_zero())
                {
                    if (required)
                    {
                        throw invalid_argument("polynomial coefficient rounded to zero");
                    }
                    return {};
                }
                bytes += encoded.coeff_count() * sizeof(uint64_t);
                return device.upload(encoded);
            }

            unique_ptr<Polynomial> split(Coefficients c, size_t depth, double scale)
            {
                if (depth < 2 || c.size() < 3 || c.size() > (size_t(1) << depth))
                {
                    throw logic_error("invalid Chebyshev block");
                }
                detail::validate_scale(levels.at(depth), scale);
                auto node = make_unique<Polynomial>();
                node->depth = depth;
                node->scale = scale;
                size_t m = size_t(1) << (depth - 1);
                if (c.size() <= m)
                {
                    node->remainder = split(std::move(c), depth - 1, scale);
                    return node;
                }

                Coefficients q(c.size() - m);
                q[0] = c[m];
                for (size_t j = 1; j < q.size(); j++)
                {
                    q[j] = 2 * c[m + j];
                    c[m - j] -= c[m + j];
                }
                c.resize(m);
                trim(q);
                trim(c);
                auto drop = static_cast<double>(levels[depth - 1]->parms().coeff_modulus().back().value());
                double q_scale = scale * drop / powers[depth - 1];
                detail::validate_scale(levels[depth - 1], q_scale * powers[depth - 1]);
                if (q.size() == 1)
                {
                    node->factor = constant(q.front(), depth - 1, q_scale);
                }
                else
                {
                    node->quotient = split(std::move(q), depth - 1, q_scale);
                }
                if (c.size() == 1)
                {
                    node->offset = constant(c.front(), depth, scale, false);
                }
                else
                {
                    node->remainder = split(std::move(c), depth - 1, scale);
                }
                return node;
            }
        };

        double dropped_prime(const detail::Level &level)
        {
            return static_cast<double>(level->parms().coeff_modulus().back().value());
        }
    } // namespace

    struct EvalModPlan::Impl
    {
        Impl(const DeviceContext &device, parms_id_type input_level, double scale, const EvalModParameters &p)
            : evaluator(device), parameters(p), input_scale(scale)
        {
            auto first = device.context().get_context_data(input_level);
            if (!first || first->chain_index() > device.context().first_context_data()->chain_index() ||
                !isfinite(p.range) || p.range < 1 || p.polynomial_depth < 2 || p.polynomial_depth > 8 ||
                p.double_angles > 12 || first->chain_index() < p.polynomial_depth + p.double_angles)
            {
                throw invalid_argument("invalid EvalMod parameters or insufficient levels");
            }
            auto depth = p.polynomial_depth;
            levels.push_back(first);
            for (size_t i = 0; i < depth + p.double_angles; i++)
            {
                levels.push_back(levels.back()->next_context_data());
            }
            detail::validate_scale(first, scale);
            detail::validate_scale(levels.back(), p.output_scale);
            auto coefficients = approximate_cosine(p, error);
            degree = coefficients.size() - 1;
            vector<double> powers(depth);
            powers[0] = input_scale;
            Preparation prepare{ device, levels, powers, CKKSEncoder(device.context()) };
            shift = prepare.constant(-0.25 / p.range, 0, input_scale);
            for (size_t i = 1; i < depth; i++)
            {
                double product = powers[i - 1] * powers[i - 1];
                detail::validate_scale(levels[i - 1], product);
                powers[i] = product / dropped_prime(levels[i - 1]);
                power_offsets.push_back(prepare.constant(-1, i, powers[i]));
            }

            // Propagate scales backwards from the last double angle to avoid scale drift.
            double result = p.output_scale;
            angles.resize(p.double_angles);
            for (size_t i = p.double_angles; i; i--)
            {
                auto &step = angles[i - 1];
                step.scale = result;
                step.offset = prepare.constant(-1, depth + i, result);
                double product = result * dropped_prime(levels[depth + i - 1]);
                detail::validate_scale(levels[depth + i - 1], product);
                result = sqrt(product);
            }
            polynomial = prepare.split(std::move(coefficients), depth, result);
            bytes = prepare.bytes;
            device.prepare_transforms();
        }

        void twice(
            const DeviceCiphertext &source, const DeviceRelinKeys &keys, const DevicePlaintext &offset,
            DeviceCiphertext &result) const
        {
            evaluator.square(source, result);
            evaluator.relinearize(result, keys, result);
            evaluator.rescale_to_next(result, result);
            result.set_scale(offset.scale());
            evaluator.add(result, result, result);
            evaluator.add_plain(result, offset, result);
        }

        void evaluate(
            const Polynomial &node, const DeviceRelinKeys &keys, const vector<DeviceCiphertext> &powers,
            vector<DeviceCiphertext> &work, DeviceCiphertext &result) const
        {
            if (!node.quotient && !node.factor.size())
            {
                evaluate(*node.remainder, keys, powers, work, result);
                evaluator.mod_switch_to_next(result, result);
                return;
            }
            const auto &pivot = powers[node.depth - 1];
            if (node.quotient)
            {
                evaluate(*node.quotient, keys, powers, work, result);
                evaluator.multiply(pivot, result, result);
                evaluator.relinearize(result, keys, result);
            }
            else
            {
                evaluator.multiply_plain(pivot, node.factor, result);
            }
            evaluator.rescale_to_next(result, result);
            result.set_scale(node.scale);
            if (node.remainder)
            {
                auto &low = work[node.depth - 1];
                evaluate(*node.remainder, keys, powers, work, low);
                evaluator.mod_switch_to_next(low, low);
                evaluator.add(result, low, result);
            }
            else if (node.offset.size())
            {
                evaluator.add_plain(result, node.offset, result);
            }
        }

        struct Angle
        {
            double scale;
            DevicePlaintext offset;
        };

        Evaluator evaluator;
        EvalModParameters parameters;
        double input_scale;
        vector<detail::Level> levels;
        DevicePlaintext shift;
        vector<DevicePlaintext> power_offsets;
        vector<Angle> angles;
        unique_ptr<Polynomial> polynomial;
        size_t degree = 0;
        size_t bytes = 0;
        double error = 0;
    };

    EvalModPlan::EvalModPlan(
        const DeviceContext &device, parms_id_type input_level, double input_scale, const EvalModParameters &parameters)
        : impl_(make_shared<Impl>(device, input_level, input_scale, parameters))
    {}

    parms_id_type EvalModPlan::output_level() const noexcept
    {
        return impl_->levels.back()->parms_id();
    }

    double EvalModPlan::output_scale() const noexcept
    {
        return impl_->parameters.output_scale;
    }

    size_t EvalModPlan::degree() const noexcept
    {
        return impl_->degree;
    }

    size_t EvalModPlan::plaintext_bytes() const noexcept
    {
        return impl_->bytes;
    }

    double EvalModPlan::sampled_error() const noexcept
    {
        return impl_->error;
    }

    void EvalModPlan::apply(
        const DeviceCiphertext &input, const DeviceRelinKeys &keys, DeviceCiphertext &output,
        EvalModWorkspace &work) const
    {
        auto &plan = *impl_;
        if (input.size() != 2 || input.parms_id() != plan.levels.front()->parms_id() ||
            !util::are_close(input.scale(), plan.input_scale))
        {
            throw invalid_argument("unexpected EvalMod input");
        }
        auto depth = plan.parameters.polynomial_depth;
        work.powers_.resize(depth);
        work.remainders_.resize(depth);
        plan.evaluator.add_plain(input, plan.shift, work.powers_[0]);
        for (size_t k = 1; k < depth; k++)
        {
            plan.twice(work.powers_[k - 1], keys, plan.power_offsets[k - 1], work.powers_[k]);
        }
        plan.evaluate(*plan.polynomial, keys, work.powers_, work.remainders_, output);
        for (auto &angle : plan.angles)
        {
            plan.twice(output, keys, angle.offset, output);
        }
    }
} // namespace seal::cuda::ckks
