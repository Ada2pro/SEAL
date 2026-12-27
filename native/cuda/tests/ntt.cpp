// Licensed under the MIT license.

#include <algorithm>
#include <random>
#include "gtest/gtest.h"
#include "ntttables.h"
#include "tables.h"

using namespace std;
using namespace seal;
using namespace seal::cuda::detail;

namespace
{
    void equal_coefficients(const vector<Word> &expected, const vector<Word> &actual)
    {
        ASSERT_EQ(expected.size(), actual.size());
        auto pos = mismatch(expected.begin(), expected.end(), actual.begin());
        if (pos.first != expected.end())
        {
            FAIL() << "coefficient " << distance(expected.begin(), pos.first) << ", expected " << *pos.first << ", got "
                   << *pos.second;
        }
    }

    TEST(CUDANTT, ExactTransforms)
    {
        // Low-level transforms do not imply support for cryptographic parameters at these sizes.
        Stream stream;
        mt19937_64 random(12481);
        for (int log_n : { 7, 10, 11, 12, 13, 14, 15, 16, 17 })
        {
            SCOPED_TRACE(log_n);
            size_t n = size_t(1) << log_n;
            auto moduli = CoeffModulus::Create(n, { 32, 50, 59, 60 });
            auto primes = make_primes(moduli);
            Buffer<Prime> device_primes(stream);
            device_primes.upload(primes.data(), primes.size());
            util::Pointer<util::NTTTables> tables;
            util::CreateNTTTables(log_n, moduli, tables, MemoryManager::GetPool());
            NTTTables device_tables(stream, tables.get(), moduli.size());
            EXPECT_THROW(device_tables.view(device_primes.data(), moduli.size()), invalid_argument);
            for (auto shape : { Shape{ n, 1, 1 }, Shape{ n, moduli.size(), 3 } })
            {
                size_t count = n * shape.limbs * shape.batch;
                vector<Word> a(count), lazy(count), transformed(count), inverse(count), actual(count);
                for (size_t j = 0; j < shape.limbs * shape.batch; j++)
                {
                    auto limb = j % shape.limbs;
                    auto q = moduli[limb].value();
                    for (size_t i = j * n; i < (j + 1) * n; i++)
                    {
                        auto value = i % n < 2 ? (i % 2 ? q - 1 : 0) : random() % q;
                        a[i] = transformed[i] = inverse[i] = value;
                        lazy[i] = value + (i % 4) * q;
                    }
                    util::ntt_negacyclic_harvey(transformed.data() + j * n, tables[limb]);
                    util::inverse_ntt_negacyclic_harvey(inverse.data() + j * n, tables[limb]);
                }
                Buffer<Word> data(stream);
                auto view = device_tables.view(device_primes.data());
                for (auto plan : { NTTPlan::staged, NTTPlan::tiled, NTTPlan::radix4 })
                {
                    SCOPED_TRACE(static_cast<int>(plan));
                    data.upload(lazy.data(), count);
                    transform(data.data(), shape, view, false, stream.get(), plan);
                    data.download(actual.data(), count);
                    ASSERT_NO_FATAL_FAILURE(equal_coefficients(transformed, actual));
                    transform(data.data(), shape, view, true, stream.get(), plan);
                    data.download(actual.data(), count);
                    ASSERT_NO_FATAL_FAILURE(equal_coefficients(a, actual));
                    for (size_t i = 0; i < count; i++)
                    {
                        actual[i] += (i % 2) * moduli[(i / n) % shape.limbs].value();
                    }
                    data.upload(actual.data(), count);
                    transform(data.data(), shape, view, true, stream.get(), plan);
                    data.download(actual.data(), count);
                    ASSERT_NO_FATAL_FAILURE(equal_coefficients(inverse, actual));
                }
            }
        }
    }

    TEST(CUDANTT, NegacyclicConvolution)
    {
        Stream stream;
        mt19937_64 random(8124);
        for (int log_n : { 8, 12, 13, 14, 15, 16 })
        {
            size_t n = size_t(1) << log_n;
            auto moduli = CoeffModulus::Create(n, { 50, 60 });
            auto primes = make_primes(moduli);
            Buffer<Prime> device_primes(stream);
            device_primes.upload(primes.data(), primes.size());
            util::Pointer<util::NTTTables> tables;
            util::CreateNTTTables(log_n, moduli, tables, MemoryManager::GetPool());
            NTTTables device_tables(stream, tables.get(), moduli.size());
            auto view = device_tables.view(device_primes.data());
            Shape shape{ n, moduli.size(), 2 };
            size_t count = n * shape.limbs * shape.batch;
            vector<Word> a(count), b(count), expected(count), actual(count);
            for (size_t j = 0; j < shape.limbs * shape.batch; j++)
            {
                auto &q = moduli[j % shape.limbs];
                auto offset = n * j;
                for (size_t i = 0; i < n; i++)
                {
                    a[offset + i] = random() % q.value();
                }
                // Compare to direct polynomial multiplication modulo X^N+1, independently of either NTT.
                for (auto k : { size_t(0), size_t(1), n / 2, n - 1 })
                {
                    Word factor = random() % q.value();
                    b[offset + k] = factor;
                    for (size_t i = 0; i < n; i++)
                    {
                        auto &sum = expected[offset + (i + k) % n];
                        auto term = util::multiply_uint_mod(a[offset + i], factor, q);
                        sum = i + k < n ? util::add_uint_mod(sum, term, q) : util::sub_uint_mod(sum, term, q);
                    }
                }
            }
            Buffer<Word> x(stream), y(stream);
            x.upload(a.data(), count);
            y.upload(b.data(), count);
            transform(x.data(), shape, view, false, stream.get());
            transform(y.data(), shape, view, false, stream.get());
            arithmetic(Operation::product, shape, view.primes, x.data(), y.data(), x.data(), stream.get());
            transform(x.data(), shape, view, true, stream.get());
            x.download(actual.data(), count);
            ASSERT_NO_FATAL_FAILURE(equal_coefficients(expected, actual));
        }
    }
} // namespace
