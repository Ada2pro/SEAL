// Licensed under the MIT license.

#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace seal::cuda::detail
{
    using Word = std::uint64_t;

    struct Prime
    {
        Word value;
        // Little-endian limbs of floor(2^128 / value).
        Word ratio_low;
        Word ratio_high;
    };

    struct Multiplier
    {
        Word operand;
        Word quotient;
    };

    struct Shape
    {
        std::size_t degree;
        std::size_t limbs;
        std::size_t batch;
    };

    enum class Operation
    {
        add,
        sub,
        negate,
        product,
        scalar,
        reduce
    };

    // Contiguous [polynomial][limb][coefficient]. Input and output may coincide.
    void arithmetic(
        Operation operation, Shape shape, const Prime *primes, const Word *left, const Word *right, Word *result,
        cudaStream_t stream, const Multiplier *scalars = nullptr);
}
