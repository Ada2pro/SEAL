// Licensed under the MIT license.

#pragma once

#include "arithmetic.h"

namespace seal::cuda::detail
{
    // A small BSGS group fits in CUDA kernel parameters. The arrays refer to resident
    // ciphertexts and prepared plaintexts with the same N and active data primes.
    struct DiagonalGroup
    {
        static constexpr unsigned capacity = 16;
        const Word *inputs[capacity];
        const Word *weights[capacity];
    };

    void diagonal_product(
        const DiagonalGroup &group, unsigned count, Shape shape, const Prime *primes, Word *output,
        unsigned *transparent, cudaStream_t stream);
} // namespace seal::cuda::detail
