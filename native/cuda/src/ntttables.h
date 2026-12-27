// Licensed under the MIT license.

#pragma once

#include "seal/util/ntt.h"
#include "ntt.h"
#include "runtime.h"

namespace seal::cuda::detail
{
    class NTTTables
    {
    public:
        NTTTables(Stream &stream, const util::NTTTables *tables, std::size_t count);

        // A level uses a prefix of the key tables. The special prime can also be selected on its own.
        NTTView view(const Prime *primes, std::size_t first = 0) const;

    private:
        std::size_t degree_;
        std::size_t count_;
        Buffer<Multiplier> forward_, inverse_, inverse_degree_;
    };
} // namespace seal::cuda::detail
