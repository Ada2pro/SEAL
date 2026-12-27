// Licensed under the MIT license.

#pragma once

#include "arithmetic.h"

namespace seal::cuda::detail
{
    void multiply_polynomials(
        Shape shape, const Prime *primes, const Word *left, std::size_t left_size, const Word *right,
        std::size_t right_size, Word *result, cudaStream_t stream);

    void check_transparent(const Word *data, std::size_t count, unsigned *flag, cudaStream_t stream);
} // namespace seal::cuda::detail
