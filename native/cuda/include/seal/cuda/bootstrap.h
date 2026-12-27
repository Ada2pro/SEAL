// Licensed under the MIT license.

#pragma once

#include "seal/cuda/linear_transform.h"
#include "seal/cuda/modular_reduction.h"

namespace seal::cuda::ckks
{
    struct BootstrapParameters
    {
        double scale = 0x1p36;
        std::vector<DFTLayer> coeff_to_slot{ { 7, 0x1p45 }, { 7, 0x1p49 } };
        EvalModParameters eval_mod{ 352.0, 6, 6, 0x1p40 };
        std::vector<DFTLayer> slot_to_coeff{ { 7, 0x1p38 }, { 7, 0x1p36 } };
        TransformStrategy strategy = TransformStrategy::baby_step_giant_step;
    };

    struct BootstrapExample
    {
        EncryptionParameters encryption;
        BootstrapParameters circuit;
    };

    /** Research examples with one or two residual levels, using SEAL's default context checks. */
    BootstrapExample bootstrap_example(std::size_t residual_levels = 1);

    /** Reuse on a single stream, with serialized host access. */
    class BootstrapWorkspace
    {
    private:
        friend class BootstrapPlan;
        DeviceCiphertext real_, imag_;
        DFTWorkspace transforms_;
        EvalModWorkspace reduction_;
    };

    /**
    A prepared, full-slot CKKS bootstrap with sine-based approximate modular reduction.
    The input must have two components at the last prime and a scale within half a bit
    of the configured scale. The output retains the actual scale after prior rescaling.
    Accuracy depends on the encrypted message and approximation domain. In particular,
    each scaled message coefficient must be small compared to the bottom prime.
    */
    class BootstrapPlan
    {
    public:
        explicit BootstrapPlan(const DeviceContext &device, const BootstrapParameters &parameters = {});

        const RotationPlan &rotations() const noexcept;

        const ModulusRaise &mod_raise() const noexcept;

        const DFTPlan &coeff_to_slot() const noexcept;

        const EvalModPlan &eval_mod() const noexcept;

        const DFTPlan &slot_to_coeff() const noexcept;

        std::size_t plaintext_bytes() const noexcept;

        parms_id_type output_level() const noexcept;

        double scale() const noexcept;

        /** Enqueue a refresh, allowing output to alias input. Synchronize before consuming host data. */
        void apply(
            const DeviceCiphertext &input, const DeviceRelinKeys &relin, const DeviceGaloisKeys &rotations,
            DeviceCiphertext &output, BootstrapWorkspace &workspace) const;

    private:
        struct Impl;
        std::shared_ptr<const Impl> impl_;
    };
} // namespace seal::cuda::ckks
