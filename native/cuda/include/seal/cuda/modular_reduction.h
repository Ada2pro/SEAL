// Licensed under the MIT license.

#pragma once

#include "seal/cuda.h"
#include <vector>

namespace seal::cuda::ckks
{
    /**
    Lift each ciphertext component from centered representatives at the bottom prime q0.
    The output at the first data level has scale q0. Decryption includes an integer
    polynomial in addition to the small scaled message. This is a bootstrap intermediate.
    */
    class ModulusRaise
    {
    public:
        explicit ModulusRaise(const DeviceContext &device);

        void apply(const DeviceCiphertext &input, DeviceCiphertext &output) const;

    private:
        std::shared_ptr<detail::State> state_;
    };

    struct EvalModParameters
    {
        /** The input slots are real values t / range. Keep |t - 1/4| within range. */
        double range = 352.0;
        std::size_t polynomial_depth = 6;
        std::size_t double_angles = 6;
        double output_scale = 0x1p42;
    };

    class EvalModWorkspace
    {
    private:
        friend class EvalModPlan;
        std::vector<DeviceCiphertext> powers_, remainders_;
    };

    /**
    Evaluate sin(2 pi t) on real slots holding t / range. The following linear map
    supplies the inverse 2 pi normalization when extracting a small fractional part.
    Constants, Chebyshev splitting and scale planning are prepared on the host.
    */
    class EvalModPlan
    {
    public:
        EvalModPlan(
            const DeviceContext &device, parms_id_type input_level, double input_scale,
            const EvalModParameters &parameters);

        parms_id_type output_level() const noexcept;

        double output_scale() const noexcept;

        std::size_t degree() const noexcept;

        std::size_t plaintext_bytes() const noexcept;

        /** Maximum cosine approximation error observed on the preparation grid. */
        double sampled_error() const noexcept;

        void apply(
            const DeviceCiphertext &input, const DeviceRelinKeys &keys, DeviceCiphertext &output,
            EvalModWorkspace &workspace) const;

    private:
        struct Impl;
        std::shared_ptr<const Impl> impl_;
    };
} // namespace seal::cuda::ckks
