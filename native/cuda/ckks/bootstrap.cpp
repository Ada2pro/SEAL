// Licensed under the MIT license.

#include "seal/cuda/bootstrap.h"
#include <cmath>
#include "state.h"

using namespace std;

namespace seal::cuda::ckks
{
    BootstrapExample bootstrap_example(size_t residual_levels)
    {
        constexpr size_t n = 32768;
        EncryptionParameters parms(scheme_type::ckks);
        parms.set_poly_modulus_degree(n);
        BootstrapParameters circuit;
        // From low to high: bottom, residual levels, S2C, double angles, cosine, C2S, special.
        // The first Chebyshev square deliberately starts with a smaller dropped prime.
        vector<int> bits;
        if (residual_levels == 1)
        {
            bits = { 40, 36, 30, 30, 39, 42, 45, 47, 50, 52, 48, 52, 54, 56, 58, 42, 50, 50, 60 };
        }
        else if (residual_levels == 2)
        {
            bits = { 36, 32, 32, 25, 25, 41, 43, 45, 47, 49, 52, 43, 51, 55, 56, 58, 37, 47, 47, 60 };
            circuit.scale = 0x1p32;
            circuit.coeff_to_slot = { { 7, 0x1p42 }, { 7, exp2(46.5) } };
            circuit.slot_to_coeff = { { 7, 0x1p36 }, { 7, 0x1p32 } };
        }
        else
        {
            throw invalid_argument("the example supports one or two residual levels");
        }
        parms.set_coeff_modulus(CoeffModulus::Create(n, bits));
        return { std::move(parms), std::move(circuit) };
    }

    namespace
    {
        double validate(const SEALContext &context, const BootstrapParameters &p)
        {
            auto key = context.key_context_data();
            auto bottom = context.last_context_data();
            auto first = context.first_context_data();
            if (key->qualifiers().sec_level == sec_level_type::none || !context.using_keyswitching() ||
                bottom->parms().coeff_modulus().size() != 1 || p.coeff_to_slot.empty() || p.slot_to_coeff.empty() ||
                !isfinite(p.eval_mod.range) || p.eval_mod.range < 1 || p.eval_mod.polynomial_depth < 2 ||
                p.eval_mod.polynomial_depth > 8 || p.eval_mod.double_angles > 12)
            {
                throw invalid_argument("invalid bootstrap parameters or incomplete CKKS context");
            }
            auto depth = p.coeff_to_slot.size() + p.eval_mod.polynomial_depth + p.eval_mod.double_angles +
                         p.slot_to_coeff.size();
            if (first->chain_index() <= depth || !util::are_close(p.slot_to_coeff.back().output_scale, p.scale))
            {
                throw invalid_argument("bootstrap must restore the input scale and at least one level");
            }
            detail::validate_scale(bottom, p.scale);
            return static_cast<double>(bottom->parms().coeff_modulus().front().value());
        }
    } // namespace

    struct BootstrapPlan::Impl
    {
        Impl(const DeviceContext &device, const BootstrapParameters &p)
            : bottom(device.context().last_parms_id()), scale(p.scale), q0(validate(device.context(), p)),
              raise(device), c2s(device, { DFTDirection::coeff_to_slot, device.context().first_parms_id(), q0,
                                           p.coeff_to_slot, 1.0 / p.eval_mod.range, p.strategy }),
              reduction(device, c2s.output_level(), c2s.output_scale(), p.eval_mod),
              s2c(device, { DFTDirection::slot_to_coeff, reduction.output_level(), reduction.output_scale(),
                            p.slot_to_coeff, q0 / (2 * acos(-1.0) * scale), p.strategy }),
              rotations(c2s.rotations())
        {
            rotations.merge(s2c.rotations());
        }

        parms_id_type bottom;
        double scale;
        double q0;
        ModulusRaise raise;
        DFTPlan c2s;
        EvalModPlan reduction;
        DFTPlan s2c;
        RotationPlan rotations;
    };

    BootstrapPlan::BootstrapPlan(const DeviceContext &device, const BootstrapParameters &p)
        : impl_(make_shared<Impl>(device, p))
    {}

    const RotationPlan &BootstrapPlan::rotations() const noexcept
    {
        return impl_->rotations;
    }

    const ModulusRaise &BootstrapPlan::mod_raise() const noexcept
    {
        return impl_->raise;
    }

    const DFTPlan &BootstrapPlan::coeff_to_slot() const noexcept
    {
        return impl_->c2s;
    }

    const EvalModPlan &BootstrapPlan::eval_mod() const noexcept
    {
        return impl_->reduction;
    }

    const DFTPlan &BootstrapPlan::slot_to_coeff() const noexcept
    {
        return impl_->s2c;
    }

    size_t BootstrapPlan::plaintext_bytes() const noexcept
    {
        return impl_->c2s.plaintext_bytes() + impl_->reduction.plaintext_bytes() + impl_->s2c.plaintext_bytes();
    }

    parms_id_type BootstrapPlan::output_level() const noexcept
    {
        return impl_->s2c.output_level();
    }

    double BootstrapPlan::scale() const noexcept
    {
        return impl_->scale;
    }

    void BootstrapPlan::apply(
        const DeviceCiphertext &input, const DeviceRelinKeys &relin, const DeviceGaloisKeys &keys,
        DeviceCiphertext &output, BootstrapWorkspace &work) const
    {
        auto &plan = *impl_;
        if (input.size() != 2 || input.parms_id() != plan.bottom || abs(log2(input.scale()) - log2(plan.scale)) > 0.5)
        {
            throw invalid_argument("bootstrap requires two components at the bottom level and the planned scale");
        }
        auto input_scale = input.scale();
        plan.raise.apply(input, work.real_);
        plan.c2s.coeff_to_slot(work.real_, keys, work.real_, work.imag_, work.transforms_);
        plan.reduction.apply(work.real_, relin, work.real_, work.reduction_);
        plan.reduction.apply(work.imag_, relin, work.imag_, work.reduction_);
        plan.s2c.slot_to_coeff(work.real_, work.imag_, keys, output, work.transforms_);
        // The nominal scale cancels the inverse factor in S2C. The refreshed polynomial
        // therefore represents the original scaled message, including any rescale drift.
        output.set_scale(input_scale);
    }
} // namespace seal::cuda::ckks
