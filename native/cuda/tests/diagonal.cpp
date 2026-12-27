// Licensed under the MIT license.

#include "diagonal.h"
#include <algorithm>
#include <random>
#include "gtest/gtest.h"
#include "runtime.h"
#include "tables.h"

using namespace std;
using namespace seal;
using namespace seal::cuda::detail;

namespace
{
    TEST(CUDADiagonal, WideAccumulators)
    {
        Stream stream;
        auto moduli = CoeffModulus::Create(8192, { 30, 45, 60 });
        auto primes = make_primes(moduli);
        Buffer<Prime> p(stream);
        p.upload(primes.data(), primes.size());
        constexpr size_t n = 257;
        size_t stride = n * moduli.size();
        constexpr size_t terms = DiagonalGroup::capacity;
        vector<Word> x(2 * terms * stride), weight(terms * stride);
        mt19937_64 rng(234);
        for (size_t i = 0; i < x.size(); i++)
        {
            auto q = moduli[(i / n) % moduli.size()].value();
            x[i] = i % n ? rng() % q : q - 1;
            if (i < weight.size())
            {
                weight[i] = i % n ? rng() % q : q - 1;
            }
        }
        Buffer<Word> inputs(stream), diagonals(stream), output(stream);
        inputs.upload(x.data(), x.size());
        diagonals.upload(weight.data(), weight.size());
        output.reserve(2 * stride);
        DiagonalGroup group{};
        for (size_t j = 0; j < terms; j++)
        {
            group.inputs[j] = inputs.data() + 2 * j * stride;
            group.weights[j] = diagonals.data() + j * stride;
        }
        Shape shape{ n, moduli.size(), 2 };
        EXPECT_THROW(
            diagonal_product(group, 17, shape, p.data(), output.data(), nullptr, stream.get()), invalid_argument);
        for (unsigned count = 1; count <= terms; count++)
        {
            diagonal_product(group, count, shape, p.data(), output.data(), nullptr, stream.get());
            vector<Word> actual(2 * stride);
            output.download(actual.data(), actual.size());
            for (size_t i = 0; i < actual.size(); i++)
            {
                auto &q = moduli[(i / n) % moduli.size()];
                Word expected = 0;
                for (size_t j = 0; j < count; j++)
                {
                    auto product = util::multiply_uint_mod(x[2 * j * stride + i], weight[j * stride + i % stride], q);
                    expected = util::add_uint_mod(expected, product, q);
                }
                ASSERT_EQ(expected, actual[i]);
            }
        }
    }

    TEST(CUDADiagonal, TransparentProductOrPrefix)
    {
        Stream stream;
        auto primes = make_primes(CoeffModulus::Create(8192, { 40 }));
        Buffer<Prime> p(stream);
        p.upload(primes.data(), primes.size());
        constexpr size_t n = 129;
        vector<Word> ct(2 * n), weights(16 * n, 1);
        // Only the last coefficient of the second component witnesses non-transparency.
        ct.back() = 1;
        Buffer<Word> x(stream), w(stream), y(stream);
        Buffer<unsigned> status(stream);
        x.upload(ct.data(), ct.size());
        y.reserve(2 * n);
        auto check_flag = [&](unsigned count, unsigned previous) {
            w.upload(weights.data(), weights.size());
            status.upload(&previous, 1);
            DiagonalGroup group{};
            for (size_t i = 0; i < count; i++)
            {
                group.inputs[i] = x.data();
                group.weights[i] = w.data() + i * n;
            }
            diagonal_product(group, count, { n, 1, 2 }, p.data(), y.data(), status.data(), stream.get());
            unsigned value;
            status.download(&value, 1);
            return value;
        };
        EXPECT_EQ(check_flag(16, 0), 0U);
        EXPECT_EQ(check_flag(16, 1), 1U);
        weights[2 * n - 1] = 0;
        EXPECT_EQ(check_flag(4, 0), 1U);
        weights[2 * n - 1] = primes.front().value - 1;
        EXPECT_EQ(check_flag(4, 0), 1U);
        weights[2 * n - 1] = 1;
        weights.back() = 0;
        EXPECT_EQ(check_flag(16, 0), 1U);
    }
} // namespace
