// Licensed under the MIT license.

#pragma once

#include "seal/cuda.h"
#include <complex>
#include <map>
#include <vector>

namespace seal::cuda::ckks
{
    /** Exact Galois elements and their highest required levels, for DeviceContext::append. */
    class RotationPlan
    {
    public:
        explicit RotationPlan(const SEALContext &context);

        void require(std::uint32_t element, parms_id_type level);

        void merge(const RotationPlan &other);

        const std::map<std::uint32_t, parms_id_type> &entries() const noexcept;

        /** Bytes required by level-limited imports of the distinct requested elements. */
        std::size_t bytes() const;

    private:
        SEALContext context_;
        std::map<std::uint32_t, parms_id_type> entries_;
    };

    enum class TransformStrategy
    {
        direct,
        baby_step_giant_step,
        fused_baby_step_giant_step
    };

    struct TransformInfo
    {
        std::size_t diagonals = 0;
        std::size_t baby_rotations = 0;
        std::size_t giant_rotations = 0;
        std::size_t plaintext_bytes = 0;
    };

    /** Scratch ciphertexts reused by successive linear maps on one execution stream. */
    class LinearTransformWorkspace
    {
    private:
        friend class LinearTransformPlan;
        std::vector<DeviceCiphertext> babies_;
        DeviceCiphertext term_, group_, total_;
    };

    /**
    Prepares a one-level sum of plaintext diagonals times cyclic left rotations of a ciphertext.
    Each key in Diagonals is a shift in [0, slot_count). Values are in native SEAL slot order.
    */
    class LinearTransformPlan
    {
    public:
        using Diagonals = std::map<std::size_t, std::vector<std::complex<double>>>;

        LinearTransformPlan(
            const DeviceContext &device, parms_id_type level, double input_scale, double output_scale,
            const Diagonals &diagonals, TransformStrategy strategy = TransformStrategy::baby_step_giant_step);

        const RotationPlan &rotations() const noexcept;

        TransformInfo info() const noexcept;

        void apply(
            const DeviceCiphertext &input, const DeviceGaloisKeys &keys, DeviceCiphertext &output,
            LinearTransformWorkspace &workspace) const;

    private:
        friend class DFTPlan;
        LinearTransformPlan(
            const DeviceContext &device, parms_id_type level, double input_scale, double output_scale,
            const Diagonals &diagonals, TransformStrategy strategy, bool logical_slots);

        struct Impl;
        std::shared_ptr<const Impl> impl_;
    };

    enum class DFTDirection
    {
        coeff_to_slot,
        slot_to_coeff
    };

    /** Merge this many adjacent FFT stages before rescaling once. */
    struct DFTLayer
    {
        std::size_t stages;
        double output_scale;
    };

    struct DFTParameters
    {
        DFTDirection direction;
        parms_id_type input_level;
        double input_scale;
        std::vector<DFTLayer> layers;
        double multiplier = 1.0;
        TransformStrategy strategy = TransformStrategy::baby_step_giant_step;
    };

    class DFTWorkspace
    {
    private:
        friend class DFTPlan;
        LinearTransformWorkspace linear_;
        DeviceCiphertext value_, temporary_;
    };

    /**
    A factorized CKKS embedding. For N = 2s and bit reversal on log2(s) bits,
    coeff_to_slot returns real channels c[rev(j)] and c[s + rev(j)] in slot j.
    slot_to_coeff accepts that order. Each direction applies its configured multiplier.
    */
    class DFTPlan
    {
    public:
        DFTPlan(const DeviceContext &device, const DFTParameters &parameters);

        const RotationPlan &rotations() const noexcept;

        const std::vector<TransformInfo> &layers() const noexcept;

        std::size_t plaintext_bytes() const noexcept;

        parms_id_type output_level() const noexcept;

        double output_scale() const noexcept;

        /** The two outputs must be distinct. Either may alias the input. */
        void coeff_to_slot(
            const DeviceCiphertext &input, const DeviceGaloisKeys &keys, DeviceCiphertext &real, DeviceCiphertext &imag,
            DFTWorkspace &workspace) const;

        void slot_to_coeff(
            const DeviceCiphertext &real, const DeviceCiphertext &imag, const DeviceGaloisKeys &keys,
            DeviceCiphertext &output, DFTWorkspace &workspace) const;

    private:
        struct Impl;
        std::shared_ptr<const Impl> impl_;
    };
} // namespace seal::cuda::ckks
