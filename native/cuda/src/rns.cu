// Licensed under the MIT license.

#include "modular.cuh"
#include "rns.h"
#include "runtime.h"

namespace seal::cuda::detail
{
    namespace
    {
        constexpr unsigned threads = 256;

        dim3 blocks(Shape shape)
        {
            return dim3(
                static_cast<unsigned>((shape.degree + threads - 1) / threads), static_cast<unsigned>(shape.limbs),
                static_cast<unsigned>(shape.batch));
        }

        __global__ void centered_kernel(
            const Word *input, Word *output, std::size_t n, const Prime *primes, std::size_t last)
        {
            auto t = blockIdx.x * blockDim.x + threadIdx.x;
            if (t >= n)
            {
                return;
            }
            const auto &p = primes[blockIdx.y];
            auto q = primes[last].value;
            Word x = input[blockIdx.z * n + t];
            bool negative = x > (q >> 1);
            Word reduced = reduce_word(negative ? q - x : x, p);
            output[(blockIdx.z * gridDim.y + blockIdx.y) * n + t] = negative ? negate_mod(reduced, p.value) : reduced;
        }

        __global__ void divide_kernel(
            const Word *input, std::size_t input_stride, const Word *correction, const Word *addend,
            std::size_t addend_size, Word *output, std::size_t n, const Prime *primes, const Multiplier *inverses)
        {
            auto t = blockIdx.x * blockDim.x + threadIdx.x;
            if (t >= n)
            {
                return;
            }
            auto q = primes[blockIdx.y].value;
            auto i = blockIdx.y * n + t;
            auto j = blockIdx.z * (n * gridDim.y) + i;
            auto delta = input[blockIdx.z * input_stride + i] + q - correction[j];
            auto value = multiply_mod(delta, inverses[blockIdx.y], q);
            output[j] = blockIdx.z < addend_size ? add_mod(value, addend[j], q) : value;
        }

        // Keep the special-prime transforms contiguous even at a lower level.
        // The ordinary input to the NTT has layout [digit][active prime][coefficient].
        __global__ void expand_kernel(
            const Word *coefficients, Word *digits, std::size_t n, const Prime *primes, std::size_t special)
        {
            auto t = blockIdx.x * blockDim.x + threadIdx.x;
            if (t >= n)
            {
                return;
            }
            auto limbs = gridDim.y - 1;
            auto row = blockIdx.z;
            auto i = blockIdx.y;
            auto prime = i == limbs ? special : i;
            auto index = i == limbs ? limbs * limbs + row : row * limbs + i;
            digits[index * n + t] = reduce_word(coefficients[row * n + t], primes[prime]);
        }

        __global__ void key_product_kernel(
            const Word *digits, const Word *key, std::size_t key_limbs, Word *products, std::size_t n,
            const Prime *primes, std::size_t special)
        {
            auto t = blockIdx.x * blockDim.x + threadIdx.x;
            if (t >= n)
            {
                return;
            }
            auto limbs = gridDim.y - 1;
            auto i = blockIdx.y;
            bool last = i == limbs;
            const auto &p = primes[last ? special : i];
            auto key_stride = (key_limbs + 1) * n;
            auto k = key + (last ? key_limbs : i) * n + t;
            Word lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
            // All factors are canonical and q < 2^60. Up to 256 products fit without overflow.
            for (unsigned j = 0; j < limbs; j++)
            {
                auto digit = last ? limbs * limbs + j : j * limbs + i;
                auto value = digits[digit * n + t];
                add_product(value, k[2 * j * key_stride], lo0, hi0);
                add_product(value, k[(2 * j + 1) * key_stride], lo1, hi1);
            }
            auto index = (last ? 2 * limbs : i) * n + t;
            products[index] = reduce_wide(lo0, hi0, p);
            products[index + (last ? 1 : limbs) * n] = reduce_wide(lo1, hi1, p);
        }

        __global__ void permute_kernel(const Word *input, Word *output, unsigned log_n, unsigned element)
        {
            unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
            unsigned n = 1U << log_n;
            if (t >= n)
            {
                return;
            }
            // Bit-reversed evaluations at odd powers of the primitive 2N-th root.
            unsigned odd = (__brev(t) >> (32 - log_n)) * 2 + 1;
            unsigned source = __brev((odd * element) >> 1) >> (32 - log_n);
            auto base = static_cast<std::size_t>(blockIdx.z * gridDim.y + blockIdx.y) * n;
            output[base + t] = input[base + source];
        }
    } // namespace

    void lift_centered(
        const Word *input, Word *output, Shape shape, const Prime *primes, std::size_t last, cudaStream_t stream)
    {
        centered_kernel<<<blocks(shape), threads, 0, stream>>>(input, output, shape.degree, primes, last);
        check(cudaGetLastError(), "launch centered RNS lift");
    }

    void divide_and_add(
        const Word *input, std::size_t input_stride, const Word *correction, const Word *addend,
        std::size_t addend_size, Word *output, Shape shape, const Prime *primes, const Multiplier *inverses,
        cudaStream_t stream)
    {
        divide_kernel<<<blocks(shape), threads, 0, stream>>>(
            input, input_stride, correction, addend, addend_size, output, shape.degree, primes, inverses);
        check(cudaGetLastError(), "launch RNS division");
    }

    void expand_digits(
        const Word *coefficients, Word *digits, Shape shape, const Prime *primes, std::size_t special,
        cudaStream_t stream)
    {
        dim3 grid = blocks({ shape.degree, shape.limbs + 1, shape.limbs });
        expand_kernel<<<grid, threads, 0, stream>>>(coefficients, digits, shape.degree, primes, special);
        check(cudaGetLastError(), "launch key switching decomposition");
    }

    void key_product(
        const Word *digits, const Word *key, std::size_t key_limbs, Word *products, Shape shape, const Prime *primes,
        std::size_t special, cudaStream_t stream)
    {
        dim3 grid = blocks({ shape.degree, shape.limbs + 1, 1 });
        key_product_kernel<<<grid, threads, 0, stream>>>(
            digits, key, key_limbs, products, shape.degree, primes, special);
        check(cudaGetLastError(), "launch key switching products");
    }

    void permute_ntt(const Word *input, Word *output, Shape shape, unsigned element, cudaStream_t stream)
    {
        unsigned log_n = 0;
        while ((1U << log_n) < shape.degree)
        {
            log_n++;
        }
        permute_kernel<<<blocks(shape), threads, 0, stream>>>(input, output, log_n, element);
        check(cudaGetLastError(), "launch Galois permutation");
    }
} // namespace seal::cuda::detail
