// Licensed under the MIT license.

#include "modular.cuh"
#include "ntt.h"
#include "runtime.h"

namespace seal::cuda::detail
{
    namespace
    {
        constexpr unsigned threads = 256;
        constexpr unsigned log_tile = 10;
        constexpr unsigned tile = 1U << log_tile;

        template <bool inverse>
        __device__ __forceinline__ void butterfly(Word &a, Word &b, const Multiplier &root, Word q)
        {
            // The CT path keeps both outputs below 4q. The GS path keeps both below 2q.
            Word x = a, y = b;
            if constexpr (inverse)
            {
                a = subtract_if_ge(x + y, 2 * q);
                b = multiply_lazy(x + 2 * q - y, root, q);
            }
            else
            {
                x = subtract_if_ge(x, 2 * q);
                y = multiply_lazy(y, root, q);
                a = x + y;
                b = x + 2 * q - y;
            }
        }

        template <bool inverse>
        __device__ __forceinline__ Word finish(Word a, Word q, const Multiplier *normalization)
        {
            if constexpr (inverse)
            {
                return multiply_mod(a, *normalization, q);
            }
            else
            {
                return subtract_if_ge(subtract_if_ge(a, 2 * q), q);
            }
        }

        // SEAL consumes one root per group. There are m-1 earlier roots in the forward
        // traversal and N-2m earlier roots in the inverse traversal. Entry 0 is unused.
        template <bool inverse>
        __device__ __forceinline__ unsigned root_index(unsigned n, unsigned m, unsigned group)
        {
            return (inverse ? n - 2 * m + 1 : m) + group;
        }

        template <bool inverse>
        __global__ void stage_kernel(Word *values, unsigned n, unsigned log_gap, NTTView tables)
        {
            unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
            if (tid >= n / 2)
            {
                return;
            }
            unsigned limb = blockIdx.y;
            auto offset = static_cast<std::size_t>(blockIdx.z * gridDim.y + limb) * n;
            unsigned group = tid >> log_gap;
            unsigned gap = 1U << log_gap;
            unsigned i = tid + (group << log_gap);
            auto roots = (inverse ? tables.inverse : tables.forward) + limb * n;
            Word q = tables.primes[limb].value;
            Word a = values[offset + i], b = values[offset + i + gap];
            butterfly<inverse>(a, b, roots[root_index<inverse>(n, n >> (log_gap + 1), group)], q);
            if (inverse ? gap == n / 2 : gap == 1)
            {
                a = finish<inverse>(a, q, tables.inverse_degree + limb);
                b = finish<inverse>(b, q, tables.inverse_degree + limb);
            }
            values[offset + i] = a;
            values[offset + i + gap] = b;
        }

        // A high pass owns consecutive columns of a (N/tile) x tile matrix. A low pass owns
        // one complete row. This covers the original butterfly graph without a transpose.
        template <bool inverse, bool high, bool radix4>
        __global__ void tile_kernel(Word *values, unsigned log_n, unsigned log_width, NTTView tables)
        {
            extern __shared__ Word local[];
            unsigned n = 1U << log_n;
            unsigned rows_log = high ? log_n - log_tile : log_tile;
            unsigned width_mask = (1U << log_width) - 1;
            unsigned size = 1U << (rows_log + log_width);
            unsigned limb = blockIdx.y;
            Word q = tables.primes[limb].value;
            auto roots = (inverse ? tables.inverse : tables.forward) + limb * n;
            auto base = values + static_cast<std::size_t>(blockIdx.z * gridDim.y + limb) * n +
                        (high ? blockIdx.x << log_width : blockIdx.x << log_tile);
            for (unsigned i = threadIdx.x; i < size; i += blockDim.x)
            {
                unsigned index = high ? ((i >> log_width) << log_tile) + (i & width_mask) : i;
                local[i] = base[index];
            }
            __syncthreads();

            unsigned pass = 0;
            while (pass < rows_log)
            {
                bool paired = radix4 && pass + 1 < rows_log;
                unsigned stages = paired ? 2 : 1;
                unsigned log_gap = inverse ? pass : rows_log - pass - stages;
                unsigned shift = log_width + log_gap;
                unsigned stride = 1U << shift;
                unsigned local_groups = (1U << rows_log) >> (log_gap + stages);
                unsigned m = high ? local_groups : n >> (log_gap + stages);
                unsigned first = high ? 0 : blockIdx.x * local_groups;
                for (unsigned t = threadIdx.x; t < (size >> stages); t += blockDim.x)
                {
                    unsigned group = t >> shift;
                    unsigned i = t + ((group * (paired ? 3U : 1U)) << shift);
                    unsigned g = first + group;
                    Word a = local[i], b = local[i + stride];
                    auto root = roots[root_index<inverse>(n, m, g)];
                    if (paired)
                    {
                        Word c = local[i + 2 * stride], d = local[i + 3 * stride];
                        unsigned j = root_index<inverse>(n, 2 * m, 2 * g);
                        auto r0 = roots[j], r1 = roots[j + 1];
                        if constexpr (inverse)
                        {
                            butterfly<true>(a, b, r0, q);
                            butterfly<true>(c, d, r1, q);
                            butterfly<true>(a, c, root, q);
                            butterfly<true>(b, d, root, q);
                        }
                        else
                        {
                            butterfly<false>(a, c, root, q);
                            butterfly<false>(b, d, root, q);
                            butterfly<false>(a, b, r0, q);
                            butterfly<false>(c, d, r1, q);
                        }
                        local[i + 2 * stride] = c;
                        local[i + 3 * stride] = d;
                    }
                    else
                    {
                        butterfly<inverse>(a, b, root, q);
                    }
                    local[i] = a;
                    local[i + stride] = b;
                }
                __syncthreads();
                pass += stages;
            }
            for (unsigned i = threadIdx.x; i < size; i += blockDim.x)
            {
                unsigned index = high ? ((i >> log_width) << log_tile) + (i & width_mask) : i;
                Word result = local[i];
                if ((inverse && (high || n == tile)) || (!inverse && !high))
                {
                    result = finish<inverse>(result, q, tables.inverse_degree + limb);
                }
                base[index] = result;
            }
        }

        template <bool inverse, bool radix4>
        void tiled(Word *data, unsigned log_n, dim3 grid, NTTView tables, cudaStream_t stream)
        {
            unsigned log_rows = log_n - log_tile;
            unsigned log_width = log_rows < 5 ? log_tile - log_rows : 5;
            auto high = [&] {
                if (log_rows)
                {
                    grid.x = tile >> log_width;
                    auto bytes = sizeof(Word) << (log_rows + log_width);
                    tile_kernel<inverse, true, radix4>
                        <<<grid, threads, bytes, stream>>>(data, log_n, log_width, tables);
                    check(cudaGetLastError(), "launch NTT column pass");
                }
            };
            if constexpr (!inverse)
            {
                high();
            }
            grid.x = 1U << log_rows;
            tile_kernel<inverse, false, radix4><<<grid, threads, tile * sizeof(Word), stream>>>(data, log_n, 0, tables);
            check(cudaGetLastError(), "launch NTT row pass");
            if constexpr (inverse)
            {
                high();
            }
        }

        template <bool inverse>
        void launch(Word *data, Shape shape, NTTView tables, cudaStream_t stream, NTTPlan plan)
        {
            unsigned n = static_cast<unsigned>(shape.degree);
            unsigned log_n = 0;
            while ((1U << log_n) < n)
            {
                log_n++;
            }
            dim3 grid(1, static_cast<unsigned>(shape.limbs), static_cast<unsigned>(shape.batch));
            if (plan == NTTPlan::staged || n < tile)
            {
                grid.x = (n / 2 + threads - 1) / threads;
                for (unsigned stage = 0; stage < log_n; stage++)
                {
                    unsigned log_gap = inverse ? stage : log_n - 1 - stage;
                    stage_kernel<inverse><<<grid, threads, 0, stream>>>(data, n, log_gap, tables);
                    check(cudaGetLastError(), "launch NTT stage");
                }
            }
            else if (plan == NTTPlan::tiled)
            {
                tiled<inverse, false>(data, log_n, grid, tables, stream);
            }
            else
            {
                tiled<inverse, true>(data, log_n, grid, tables, stream);
            }
        }
    } // namespace

    void transform(Word *data, Shape shape, NTTView tables, bool inverse, cudaStream_t stream, NTTPlan plan)
    {
        if (!data || !tables.primes || !tables.forward || !tables.inverse || !tables.inverse_degree ||
            shape.degree < 2 || shape.degree > (1U << 17) || (shape.degree & (shape.degree - 1)) || !shape.limbs ||
            shape.limbs > 256 || !shape.batch || shape.batch > 65535 ||
            (plan != NTTPlan::radix4 && plan != NTTPlan::tiled && plan != NTTPlan::staged))
        {
            throw std::invalid_argument("invalid CUDA NTT arguments");
        }
        if (inverse)
        {
            launch<true>(data, shape, tables, stream, plan);
        }
        else
        {
            launch<false>(data, shape, tables, stream, plan);
        }
    }
} // namespace seal::cuda::detail
