// Licensed under the MIT license.

#pragma once

#include "arithmetic.h"

namespace seal::cuda::detail
{
    // Map centered representatives from one prime to a prefix of the context's RNS basis.
    void lift_centered(
        const Word *input, Word *output, Shape shape, const Prime *primes, std::size_t last, cudaStream_t stream);

    // Divide a polynomial by the removed prime after subtracting the transformed centered residue.
    void divide_and_add(
        const Word *input, std::size_t input_stride, const Word *correction, const Word *addend,
        std::size_t addend_size, Word *output, Shape shape, const Prime *primes, const Multiplier *inverses,
        cudaStream_t stream);

    // Expand each decomposition digit from coefficient form into all active primes plus the special prime.
    void expand_digits(
        const Word *coefficients, Word *digits, Shape shape, const Prime *primes, std::size_t special,
        cudaStream_t stream);

    void key_product(
        const Word *digits, const Word *key, std::size_t key_limbs, Word *products, Shape shape, const Prime *primes,
        std::size_t special, cudaStream_t stream);

    void permute_ntt(const Word *input, Word *output, Shape shape, unsigned element, cudaStream_t stream);
} // namespace seal::cuda::detail
