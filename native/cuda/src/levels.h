// Licensed under the MIT license.

#pragma once

#include "state.h"

namespace seal::cuda::detail
{
    // Divide by the prime at last_index, rounding in coefficient form.
    // The final, separate residue is temporary and is overwritten by the inverse NTT.
    void mod_down(
        State &state, Shape destination, const Word *input, std::size_t input_stride, Word *last,
        std::size_t last_index, Word *correction, const Word *addend, std::size_t addend_size, Word *output);
} // namespace seal::cuda::detail
