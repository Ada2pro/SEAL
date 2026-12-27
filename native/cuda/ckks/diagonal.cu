// Licensed under the MIT license.

#include "diagonal.h"
#include "modular.cuh"
#include "runtime.h"

namespace seal::cuda::detail
{
    namespace
    {
        template <unsigned size>
        __global__ void diagonal_kernel(
            DiagonalGroup group, unsigned count, std::size_t n, const Prime *primes, Word *output)
        {
            auto t = blockIdx.x * blockDim.x + threadIdx.x;
            if (t >= n)
            {
                return;
            }
            auto i = blockIdx.y * n + t;
            auto stride = gridDim.y * n;
            Word low0 = 0, high0 = 0, low1 = 0, high1 = 0;
            // Sixteen products of canonical 60-bit residues require at most 124 bits.
#pragma unroll
            for (unsigned j = 0; j < size; j++)
            {
                if (j < count)
                {
                    auto weight = group.weights[j][i];
                    add_product(group.inputs[j][i], weight, low0, high0);
                    add_product(group.inputs[j][stride + i], weight, low1, high1);
                }
            }
            const auto &p = primes[blockIdx.y];
            output[i] = reduce_wide(low0, high0, p);
            output[stride + i] = reduce_wide(low1, high1, p);
        }

        // The unfused evaluator checks every product and partial sum for transparency.
        // A warp records one nonzero witness per intermediate. Most groups need only the
        // first 32 coefficients. Scan every limb if a witness is missing.
        __global__ void check_intermediates(
            DiagonalGroup group, unsigned count, std::size_t n, std::size_t stride, const Prime *primes, unsigned *flag)
        {
            unsigned seen = 0;
            auto all = static_cast<unsigned>((Word(1) << (2 * count)) - 1);
            for (std::size_t base = 0; base < stride; base += 32)
            {
                auto i = base + threadIdx.x;
                if (i < stride)
                {
                    const auto &prime = primes[i / n];
                    Word sum = 0;
                    for (unsigned j = 0; j < count; j++)
                    {
                        auto value = multiply_mod(group.inputs[j][stride + i], group.weights[j][i], prime);
                        sum = add_mod(sum, value, prime.value);
                        seen |= static_cast<unsigned>(value != 0) << (2 * j);
                        seen |= static_cast<unsigned>(sum != 0) << (2 * j + 1);
                    }
                }
#pragma unroll
                for (unsigned mask = 16; mask; mask >>= 1)
                {
                    seen |= __shfl_xor_sync(0xffffffffU, seen, mask);
                }
                if (seen == all)
                {
                    return;
                }
            }
            if (!threadIdx.x)
            {
                *flag = 1;
            }
        }
    } // namespace

    void diagonal_product(
        const DiagonalGroup &group, unsigned count, Shape shape, const Prime *primes, Word *output,
        unsigned *transparent, cudaStream_t stream)
    {
        if (!count || count > DiagonalGroup::capacity || shape.batch != 2)
        {
            throw std::invalid_argument("invalid diagonal group size");
        }
        constexpr unsigned threads = 256;
        dim3 grid(static_cast<unsigned>((shape.degree + threads - 1) / threads), static_cast<unsigned>(shape.limbs));
        if (count <= 4)
        {
            diagonal_kernel<4><<<grid, threads, 0, stream>>>(group, count, shape.degree, primes, output);
        }
        else if (count <= 8)
        {
            diagonal_kernel<8><<<grid, threads, 0, stream>>>(group, count, shape.degree, primes, output);
        }
        else
        {
            diagonal_kernel<16><<<grid, threads, 0, stream>>>(group, count, shape.degree, primes, output);
        }
        check(cudaGetLastError(), "launch grouped diagonal products");
        if (transparent)
        {
            check_intermediates<<<1, 32, 0, stream>>>(
                group, count, shape.degree, shape.degree * shape.limbs, primes, transparent);
            check(cudaGetLastError(), "check grouped intermediate results");
        }
    }
} // namespace seal::cuda::detail
