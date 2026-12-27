// Licensed under the MIT license.

#pragma once

#include "arithmetic.h"

namespace seal::cuda::detail
{
    struct NTTView
    {
        const Prime *primes;
        const Multiplier *forward;
        const Multiplier *inverse;
        const Multiplier *inverse_degree;
    };

    enum class NTTPlan
    {
        staged,
        tiled,
        radix4
    };

    // In place, canonical output in the same order as SEAL's negacyclic Harvey transforms.
    // Forward accepts [0,4q), inverse accepts [0,2q).
    void transform(
        Word *data, Shape shape, NTTView tables, bool inverse, cudaStream_t stream, NTTPlan plan = NTTPlan::radix4);
} // namespace seal::cuda::detail
