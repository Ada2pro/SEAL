// Licensed under the MIT license.

#include <algorithm>
#include <array>
#include <random>
#include <vector>
#include "gtest/gtest.h"
#include "runtime.h"
#include "tables.h"

using namespace std;
using namespace seal;
using namespace seal::cuda::detail;

namespace
{
    Word reference(Operation op, Word a, Word b, Word scalar, const Modulus &modulus)
    {
        switch (op)
        {
        case Operation::add:
            return util::add_uint_mod(a, b, modulus);
        case Operation::sub:
            return util::sub_uint_mod(a, b, modulus);
        case Operation::negate:
            return util::negate_uint_mod(a, modulus);
        case Operation::product:
            return util::multiply_uint_mod(a, b, modulus);
        case Operation::scalar:
            return util::multiply_uint_mod(a, scalar, modulus);
        case Operation::reduce:
            return util::barrett_reduce_64(a, modulus);
        default:
            throw invalid_argument("unexpected operation");
        }
    }

    TEST(CUDAArithmetic, ExactResidues)
    {
        // Arithmetic tests only. No ciphertext or security parameters are involved.
        Stream stream;
        mt19937_64 random(7823);
        vector<Modulus> moduli = CoeffModulus::Create(8192, { 30, 49, 50, 52, 55, 59, 60, 60 });
        moduli.emplace_back(3);
        moduli.emplace_back((Word(1) << 60) - 1);
        auto primes = make_primes(moduli);
        Buffer<Prime> device_primes(stream);
        device_primes.upload(primes.data(), primes.size());
        vector<Multiplier> multipliers;
        for (auto &mod : moduli)
        {
            multipliers.push_back(make_multiplier(random() % mod.value(), mod));
        }
        Buffer<Multiplier> scalars(stream);
        scalars.upload(multipliers.data(), multipliers.size());
        Buffer<Word> x(stream), y(stream);
        for (auto shape : { Shape{ 257, 1, 1 }, Shape{ 4096, 4, 3 }, Shape{ 8192, moduli.size(), 4 } })
        {
            auto count = shape.degree * shape.limbs * shape.batch;
            vector<Word> left(count), right(count), expected(count), actual(count);
            for (auto op : { Operation::add, Operation::sub, Operation::negate, Operation::product, Operation::scalar,
                             Operation::reduce })
            {
                SCOPED_TRACE(static_cast<int>(op));
                for (size_t i = 0; i < count; i++)
                {
                    auto limb = (i / shape.degree) % shape.limbs;
                    auto &mod = moduli[limb];
                    auto q = mod.value();
                    auto j = i % shape.degree;
                    array<Word, 6> edge{ 0, 1, q / 2, q / 2 + 1, q - 2, q - 1 };
                    left[i] = j < 36 ? edge[j / 6] : random() % q;
                    right[i] = j < 36 ? edge[j % 6] : random() % q;
                    if (op == Operation::reduce)
                    {
                        array<Word, 6> wide{ 0, q - 1, q, q + 1, 2 * q, ~Word(0) };
                        left[i] = j < 6 ? wide[j] : random();
                    }
                    expected[i] = reference(op, left[i], right[i], multipliers[limb].operand, mod);
                }
                x.upload(left.data(), count);
                y.upload(right.data(), count);
                arithmetic(op, shape, device_primes.data(), x.data(), y.data(), x.data(), stream.get(), scalars.data());
                x.download(actual.data(), count);
                auto pos = mismatch(expected.begin(), expected.end(), actual.begin()).first;
                ASSERT_EQ(pos, expected.end()) << "coefficient " << distance(expected.begin(), pos);
            }
        }
    }

    TEST(CUDARuntime, AllocationAndLifetime)
    {
        Stream first, second;
        Buffer<Word> a(first, 10), b(second, 10);
        auto original = a.data();
        a.reserve(5);
        EXPECT_EQ(original, a.data());
        EXPECT_GE(first.peak_bytes(), 10 * sizeof(Word));
        EXPECT_THROW(a.swap(b), invalid_argument);
        EXPECT_THROW(a.reserve(numeric_limits<size_t>::max()), length_error);
        EXPECT_EQ(original, a.data());
        Word destination;
        EXPECT_THROW(a.download(&destination, 11), invalid_argument);
        EXPECT_THROW(a.upload(nullptr, 1), invalid_argument);
        EXPECT_THROW(check(cudaErrorInvalidValue, "test"), runtime_error);
        EXPECT_THROW(make_primes({ Modulus(0) }), invalid_argument);
        EXPECT_THROW(
            arithmetic(Operation::add, Shape{}, nullptr, nullptr, nullptr, nullptr, first.get()), invalid_argument);
        for (size_t i = 1; i <= 32; i++)
        {
            Buffer<Word> temporary(first, i * 37);
            check(cudaMemsetAsync(temporary.data(), 0xff, i * 37 * sizeof(Word), first.get()), "test fill");
        }
        first.trim();
        second.synchronize();
    }

    TEST(CUDARuntime, AllocationFailurePreservesContents)
    {
        Stream stream;
        Buffer<Word> a(stream);
        Word value = 42, result = 0;
        a.upload(&value, 1);
        // An impossible request fails without consuming the device's remaining memory.
        EXPECT_THROW(a.reserve(numeric_limits<size_t>::max() / (4 * sizeof(Word))), runtime_error);
        cudaGetLastError();
        a.download(&result, 1);
        EXPECT_EQ(result, value);
    }

    TEST(CUDARuntime, IndependentStreams)
    {
        Stream first, second;
        ASSERT_NE(first.get(), second.get());
        constexpr size_t count = 8192;
        Buffer<Word> a(first, count), b(second, count);
        vector<Word> host_a(count), host_b(count);
        check(cudaMemsetAsync(a.data(), 1, count * sizeof(Word), first.get()), "fill first");
        check(cudaMemsetAsync(b.data(), 2, count * sizeof(Word), second.get()), "fill second");
        b.download(host_b.data(), count);
        a.download(host_a.data(), count);
        EXPECT_TRUE(all_of(host_a.begin(), host_a.end(), [](Word x) { return x == 0x0101010101010101ULL; }));
        EXPECT_TRUE(all_of(host_b.begin(), host_b.end(), [](Word x) { return x == 0x0202020202020202ULL; }));
    }
} // namespace
