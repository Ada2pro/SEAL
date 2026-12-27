// Licensed under the MIT license.

#pragma once

#include "seal/modulus.h"
#include "seal/util/uintarithsmallmod.h"
#include <vector>
#include "arithmetic.h"

namespace seal::cuda::detail
{
    inline std::vector<Prime> make_primes(const std::vector<Modulus> &moduli)
    {
        std::vector<Prime> result;
        result.reserve(moduli.size());
        for (auto &modulus : moduli)
        {
            if (modulus.is_zero() || modulus.bit_count() > SEAL_USER_MOD_BIT_COUNT_MAX)
            {
                throw std::invalid_argument("unsupported CUDA modulus");
            }
            result.push_back({ modulus.value(), modulus.const_ratio()[0], modulus.const_ratio()[1] });
        }
        return result;
    }

    inline Multiplier make_multiplier(Word value, const Modulus &modulus)
    {
        util::MultiplyUIntModOperand operand;
        operand.set(value, modulus);
        return { operand.operand, operand.quotient };
    }
} // namespace seal::cuda::detail
