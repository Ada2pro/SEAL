// Licensed under the MIT license.

#include "ntttables.h"
#include <vector>

using namespace std;

namespace seal::cuda::detail
{
    NTTTables::NTTTables(Stream &stream, const util::NTTTables *tables, size_t count)
        : degree_(0), count_(count), forward_(stream), inverse_(stream), inverse_degree_(stream)
    {
        if (!tables || !count || count > SEAL_COEFF_MOD_COUNT_MAX)
        {
            throw invalid_argument("invalid NTT tables");
        }
        degree_ = tables[0].coeff_count();
        vector<Multiplier> roots(degree_ * count);
        vector<Multiplier> normalization(count);
        for (size_t j = 0; j < count; j++)
        {
            if (tables[j].coeff_count() != degree_ || tables[j].modulus().bit_count() > SEAL_USER_MOD_BIT_COUNT_MAX)
            {
                throw invalid_argument("inconsistent NTT tables");
            }
            auto &scalar = tables[j].inv_degree_modulo();
            normalization[j] = { scalar.operand, scalar.quotient };
        }
        inverse_degree_.upload(normalization.data(), count);
        for (bool inverse : { false, true })
        {
            for (size_t j = 0; j < count; j++)
            {
                auto source = inverse ? tables[j].get_from_inv_root_powers() : tables[j].get_from_root_powers();
                for (size_t i = 0; i < degree_; i++)
                {
                    roots[j * degree_ + i] = { source[i].operand, source[i].quotient };
                }
            }
            (inverse ? inverse_ : forward_).upload(roots.data(), roots.size());
        }
    }

    NTTView NTTTables::view(const Prime *primes, size_t first) const
    {
        if (!primes || first >= count_)
        {
            throw invalid_argument("invalid NTT table offset");
        }
        return { primes + first, forward_.data() + first * degree_, inverse_.data() + first * degree_,
                 inverse_degree_.data() + first };
    }
} // namespace seal::cuda::detail
