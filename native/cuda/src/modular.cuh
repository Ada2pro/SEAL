// Licensed under the MIT license.

#pragma once

#include "arithmetic.h"

namespace seal::cuda::detail
{
    // All public residues are canonical, and q has at most 60 bits.
    __device__ __forceinline__ Word subtract_if_ge(Word a, Word q)
    {
        return a >= q ? a - q : a;
    }

    __device__ __forceinline__ Word add_mod(Word a, Word b, Word q)
    {
        return subtract_if_ge(a + b, q);
    }

    __device__ __forceinline__ Word sub_mod(Word a, Word b, Word q)
    {
        return a < b ? a + q - b : a - b;
    }

    __device__ __forceinline__ Word negate_mod(Word a, Word q)
    {
        return a ? q - a : 0;
    }

    __device__ __forceinline__ Word reduce_word(Word a, const Prime &p)
    {
        return subtract_if_ge(a - __umul64hi(a, p.ratio_high) * p.value, p.value);
    }

    __device__ __forceinline__ Word reduce_wide(Word low, Word high, const Prime &p)
    {
        // Compute limb 2 of (high:low) * floor(2^128 / q). Higher limbs cancel modulo 2^64.
        // The quotient is at most one short, so the residual fits in [0,2q).
        Word mid = __umul64hi(low, p.ratio_low);
        Word first = mid + low * p.ratio_high;
        Word second = first + high * p.ratio_low;
        Word quotient = high * p.ratio_high + __umul64hi(low, p.ratio_high) + __umul64hi(high, p.ratio_low) +
                        static_cast<Word>(first < mid) + static_cast<Word>(second < first);
        return subtract_if_ge(low - quotient * p.value, p.value);
    }

    __device__ __forceinline__ Word multiply_mod(Word a, Word b, const Prime &p)
    {
        return reduce_wide(a * b, __umul64hi(a, b), p);
    }

    __device__ __forceinline__ void add_product(Word x, Word y, Word &low, Word &high)
    {
        auto next = low + x * y;
        high += __umul64hi(x, y) + static_cast<Word>(next < low);
        low = next;
    }

    // Shoup multiplication. For a < 2^64, b < q, quotient = floor(b * 2^64 / q),
    // the returned residue is less than 2q.
    __device__ __forceinline__ Word multiply_lazy(Word a, const Multiplier &b, Word q)
    {
        return a * b.operand - __umul64hi(a, b.quotient) * q;
    }

    __device__ __forceinline__ Word multiply_mod(Word a, const Multiplier &b, Word q)
    {
        return subtract_if_ge(multiply_lazy(a, b, q), q);
    }
} // namespace seal::cuda::detail
