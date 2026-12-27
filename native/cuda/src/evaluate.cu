// Licensed under the MIT license.

#include "evaluate.h"
#include "modular.cuh"
#include "runtime.h"

namespace seal::cuda::detail
{
    namespace
    {
        constexpr unsigned threads = 256;

        __device__ __forceinline__ void accumulate(Word a, Word b, Word &low, Word &high)
        {
            Word sum = low + a * b;
            high += __umul64hi(a, b) + static_cast<Word>(sum < low);
            low = sum;
        }

        template <bool square>
        __global__ void multiply_two(
            std::size_t degree, const Prime *primes, const Word *left, const Word *right, Word *result)
        {
            auto index = blockIdx.x * blockDim.x + threadIdx.x;
            if (index >= degree)
            {
                return;
            }
            auto i = blockIdx.y * degree + index;
            auto stride = gridDim.y * degree;
            const auto &p = primes[blockIdx.y];
            Word a0 = left[i], a1 = left[i + stride];
            Word b0 = square ? a0 : right[i], b1 = square ? a1 : right[i + stride];
            Word low = a0 * b1, high = __umul64hi(a0, b1);
            if constexpr (square)
            {
                high = (high << 1) | (low >> 63);
                low <<= 1;
            }
            else
            {
                accumulate(a1, b0, low, high);
            }
            result[i] = multiply_mod(a0, b0, p);
            result[i + stride] = reduce_wide(low, high, p);
            result[i + 2 * stride] = multiply_mod(a1, b1, p);
        }

        __global__ void multiply_many(
            std::size_t degree, const Prime *primes, const Word *left, unsigned left_size, const Word *right,
            unsigned right_size, Word *result)
        {
            auto index = blockIdx.x * blockDim.x + threadIdx.x;
            if (index >= degree)
            {
                return;
            }
            auto i = blockIdx.y * degree + index;
            auto stride = gridDim.y * degree;
            auto k = blockIdx.z;
            unsigned start = k < right_size ? 0 : k + 1 - right_size;
            Word low = 0, high = 0;
            // At most 16 products of two 60-bit residues fit in a two-word accumulator.
            for (unsigned j = start; j <= k && j < left_size; j++)
            {
                accumulate(left[i + j * stride], right[i + (k - j) * stride], low, high);
            }
            result[i + k * stride] = reduce_wide(low, high, primes[blockIdx.y]);
        }

        // One block can exit as soon as it sees any nonzero coefficient in c[1..size).
        // Never clear an earlier error on this stream before it has been reported to the host.
        __global__ void detect_transparent(const Word *data, std::size_t count, unsigned *flag)
        {
            for (std::size_t i = 0; i < count; i += blockDim.x)
            {
                auto j = i + threadIdx.x;
                if (__syncthreads_or(j < count && data[j] != 0))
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

    void multiply_polynomials(
        Shape shape, const Prime *primes, const Word *left, std::size_t left_size, const Word *right,
        std::size_t right_size, Word *result, cudaStream_t stream)
    {
        dim3 grid(static_cast<unsigned>((shape.degree + threads - 1) / threads), static_cast<unsigned>(shape.limbs));
        if (left_size == 2 && right_size == 2)
        {
            if (left == right)
            {
                multiply_two<true><<<grid, threads, 0, stream>>>(shape.degree, primes, left, right, result);
            }
            else
            {
                multiply_two<false><<<grid, threads, 0, stream>>>(shape.degree, primes, left, right, result);
            }
        }
        else
        {
            grid.z = static_cast<unsigned>(left_size + right_size - 1);
            multiply_many<<<grid, threads, 0, stream>>>(
                shape.degree, primes, left, static_cast<unsigned>(left_size), right, static_cast<unsigned>(right_size),
                result);
        }
        check(cudaGetLastError(), "launch CKKS multiplication");
    }

    void check_transparent(const Word *data, std::size_t count, unsigned *flag, cudaStream_t stream)
    {
        detect_transparent<<<1, threads, 0, stream>>>(data, count, flag);
        check(cudaGetLastError(), "launch transparent ciphertext check");
    }
} // namespace seal::cuda::detail
