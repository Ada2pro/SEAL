// Licensed under the MIT license.

#include "seal/cuda.h"
#include "seal/seal.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <random>
#include <sstream>
#include "gtest/gtest.h"

using namespace std;
using namespace seal;
namespace sc = seal::cuda;

namespace
{
    SEALContext make_context()
    {
        EncryptionParameters parms(scheme_type::ckks);
        parms.set_poly_modulus_degree(8192);
        parms.set_coeff_modulus(CoeffModulus::Create(8192, { 60, 40, 40, 60 }));
        return SEALContext(parms);
    }

    void same(const Ciphertext &native, const Ciphertext &gpu)
    {
        ASSERT_EQ(native.parms_id(), gpu.parms_id());
        ASSERT_EQ(native.size(), gpu.size());
        ASSERT_EQ(native.poly_modulus_degree(), gpu.poly_modulus_degree());
        ASSERT_EQ(native.coeff_modulus_size(), gpu.coeff_modulus_size());
        ASSERT_EQ(native.is_ntt_form(), gpu.is_ntt_form());
        ASSERT_EQ(native.correction_factor(), gpu.correction_factor());
        ASSERT_EQ(native.scale(), gpu.scale());
        auto count = native.size() * native.poly_modulus_degree() * native.coeff_modulus_size();
        auto pair = mismatch(native.data(), native.data() + count, gpu.data());
        EXPECT_EQ(pair.first, native.data() + count) << "coefficient " << pair.first - native.data();
    }

    class CUDAEvaluator : public ::testing::Test
    {
    protected:
        SEALContext host{ make_context() };
        KeyGenerator keys{ host };
        Encryptor encryptor{ host, keys.secret_key() };
        Decryptor decryptor{ host, keys.secret_key() };
        CKKSEncoder encoder{ host };
        Evaluator cpu{ host };
        sc::DeviceContext device{ host };
        sc::Evaluator gpu{ device };
        static constexpr double scale = 0x1p30;
        Ciphertext a, b;
        Plaintext plain;

        void SetUp() override
        {
            mt19937_64 rng(9713);
            uniform_real_distribution<double> uniform(-0.5, 0.5);
            vector<complex<double>> input(encoder.slot_count());
            for (auto *target : { &a, &b })
            {
                for (auto &value : input)
                {
                    value = { uniform(rng), uniform(rng) };
                }
                encoder.encode(input, scale, plain);
                encryptor.encrypt_symmetric(plain, *target);
            }
        }
    };

    TEST_F(CUDAEvaluator, RoundTripAndSerialization)
    {
        auto x = device.upload(a);
        auto p = device.upload(plain);
        EXPECT_EQ(x.size(), 2U);
        EXPECT_EQ(p.size(), 1U);
        EXPECT_EQ(x.chain_index(), host.first_context_data()->chain_index());
        EXPECT_EQ(x.scale(), scale);
        EXPECT_EQ(p.parms_id(), plain.parms_id());
        auto copy = device.download(p);
        EXPECT_EQ(copy, plain);
        EXPECT_EQ(copy.scale(), plain.scale());
        auto moved = std::move(x);
        EXPECT_EQ(x.size(), 0U);
        EXPECT_THROW(x.scale(), invalid_argument);
        same(a, device.download(moved));
        stringstream buffer;
        device.download(moved).save(buffer, compr_mode_type::none);
        Ciphertext restored;
        restored.load(host, buffer);
        same(a, restored);
        device.upload(b, moved);
        same(b, device.download(moved));
    }

    TEST_F(CUDAEvaluator, ExactArithmeticAndAliases)
    {
        auto x = device.upload(a);
        auto y = device.upload(b);
        auto p = device.upload(plain);
        sc::DeviceCiphertext out;
        Ciphertext ref;
        gpu.add(x, y, out);
        cpu.add(a, b, ref);
        same(ref, device.download(out));
        gpu.sub(x, y, y);
        cpu.sub(a, b, ref);
        same(ref, device.download(y));
        gpu.negate(y, y);
        cpu.negate_inplace(ref);
        same(ref, device.download(y));
        gpu.add_plain(y, p, out);
        cpu.add_plain_inplace(ref, plain);
        same(ref, device.download(out));
        gpu.add_plain(out, p, out);
        cpu.add_plain_inplace(ref, plain);
        same(ref, device.download(out));
        gpu.multiply_plain(out, p, out);
        cpu.multiply_plain_inplace(ref, plain);
        same(ref, device.download(out));
        device.upload(b, y);
        gpu.multiply(x, y, y);
        cpu.multiply(a, b, ref);
        same(ref, device.download(y));
        gpu.square(x, x);
        cpu.square(a, ref);
        same(ref, device.download(x));
        gpu.multiply(y, x, out);
        Ciphertext ab;
        cpu.multiply(a, b, ab);
        cpu.multiply_inplace(ab, ref);
        same(ab, device.download(out));
        gpu.square(x, out);
        cpu.square_inplace(ref);
        same(ref, device.download(out));
    }

    TEST_F(CUDAEvaluator, UnequalSizesAndLowerLevels)
    {
        Ciphertext product, ref;
        cpu.multiply(a, b, product);
        a.scale() = product.scale();
        auto x = device.upload(a);
        auto y = device.upload(product);
        gpu.sub(x, y, x);
        cpu.sub(a, product, ref);
        same(ref, device.download(x));
        device.upload(a, x);
        gpu.add(y, x, x);
        cpu.add(product, a, ref);
        same(ref, device.download(x));
        device.upload(a, x);
        gpu.sub(y, x, y);
        cpu.sub(product, a, ref);
        same(ref, device.download(y));
        cpu.mod_switch_to_next_inplace(b);
        device.upload(b, x);
        gpu.square(x, x);
        cpu.square(b, ref);
        same(ref, device.download(x));
    }

    TEST_F(CUDAEvaluator, InvalidInputs)
    {
        sc::DeviceCiphertext empty;
        auto x = device.upload(a);
        auto y = device.upload(b);
        auto p = device.upload(plain);
        EXPECT_THROW(gpu.add(x, empty, x), invalid_argument);
        EXPECT_THROW(device.upload(Ciphertext()), invalid_argument);
        EXPECT_THROW(device.upload(Plaintext()), invalid_argument);
        EXPECT_THROW(x.set_scale(0), invalid_argument);
        EXPECT_THROW(x.set_scale(numeric_limits<double>::infinity()), invalid_argument);
        y.set_scale(2 * scale);
        EXPECT_THROW(gpu.add(x, y, x), invalid_argument);
        EXPECT_THROW(gpu.sub(y, x, x), invalid_argument);
        EXPECT_THROW(gpu.add_plain(y, p, x), invalid_argument);
        y.set_scale(0x1p100);
        EXPECT_THROW(gpu.square(y, x), invalid_argument);
        same(a, device.download(x));
        cpu.mod_switch_to_next_inplace(b);
        device.upload(b, y);
        EXPECT_THROW(gpu.multiply(x, y, x), invalid_argument);
        EXPECT_THROW(gpu.multiply_plain(y, p, y), invalid_argument);
        b.is_ntt_form() = false;
        EXPECT_THROW(device.upload(b), invalid_argument);
        b.parms_id() = parms_id_zero;
        b.is_ntt_form() = true;
        EXPECT_THROW(device.upload(b), invalid_argument);
        a.data()[0] = host.first_context_data()->parms().coeff_modulus()[0].value();
        EXPECT_THROW(device.upload(a), invalid_argument);
        plain.data()[0] = ~uint64_t(0);
        EXPECT_THROW(device.upload(plain), invalid_argument);
        EncryptionParameters invalid(scheme_type::ckks);
        EXPECT_THROW((sc::DeviceContext{ SEALContext(invalid) }), invalid_argument);
        EncryptionParameters bfv(scheme_type::bfv);
        bfv.set_poly_modulus_degree(4096);
        bfv.set_coeff_modulus(CoeffModulus::BFVDefault(4096));
        bfv.set_plain_modulus(257);
        EXPECT_THROW((sc::DeviceContext{ SEALContext(bfv) }), invalid_argument);
    }

    TEST_F(CUDAEvaluator, ContextIsolationAndLifetime)
    {
        sc::DeviceCiphertext x;
        auto y = device.upload(b);
        {
            sc::DeviceContext other(host);
            sc::Evaluator second(other);
            other.upload(a, x);
            EXPECT_THROW(gpu.add(y, x, y), invalid_argument);
            EXPECT_THROW(gpu.negate(y, x), invalid_argument);
            EXPECT_THROW(other.download(y), invalid_argument);
            auto peak = other.peak_memory_bytes();
            for (int i = 0; i < 20; i++)
            {
                second.negate(x, x);
                gpu.negate(y, y);
            }
            same(a, other.download(x));
            EXPECT_EQ(other.peak_memory_bytes(), peak);
        }
        same(b, device.download(y));
        EXPECT_EQ(x.size(), a.size());
        x = sc::DeviceCiphertext{};
        device.trim();
    }

    TEST_F(CUDAEvaluator, DetectIntermediateTransparentResults)
    {
        auto x = device.upload(a);
        auto y = device.upload(b);
        sc::DeviceCiphertext zero;
        gpu.sub(x, x, zero);
        gpu.add(zero, y, zero);
#ifdef SEAL_THROW_ON_TRANSPARENT_CIPHERTEXT
        EXPECT_THROW(device.download(zero), logic_error);
        gpu.sub(y, y, zero);
        EXPECT_THROW(device.synchronize(), logic_error);
#else
        same(b, device.download(zero));
#endif
        device.synchronize();
        same(a, device.download(x));
    }

    TEST_F(CUDAEvaluator, WeightedComplexSlots)
    {
        vector<complex<double>> left(encoder.slot_count()), right(left.size());
        for (size_t i = 0; i < left.size(); i++)
        {
            left[i] = { sin(i * 0.01), cos(i * 0.05) };
            right[i] = { cos(i * 0.12), sin(i * 0.07) };
        }
        encoder.encode(left, scale, plain);
        encryptor.encrypt_symmetric(plain, a);
        encoder.encode(right, scale, plain);
        encryptor.encrypt_symmetric(plain, b);
        complex<double> weight{ -0.25, 0.625 };
        encoder.encode(weight, scale, plain);
        auto x = device.upload(a);
        auto y = device.upload(b);
        auto w = device.upload(plain);
        gpu.multiply_plain(x, w, x);
        gpu.square(y, y);
        gpu.add(x, y, x);
        Ciphertext result = device.download(x);
        cpu.multiply_plain_inplace(a, plain);
        cpu.square_inplace(b);
        cpu.add_inplace(a, b);
        same(a, result);
        decryptor.decrypt(result, plain);
        vector<complex<double>> decoded;
        encoder.decode(plain, decoded);
        for (size_t i = 0; i < left.size(); i++)
        {
            ASSERT_LT(abs(decoded[i] - (weight * left[i] + right[i] * right[i])), 1e-4) << "slot " << i;
        }
    }

    TEST_F(CUDAEvaluator, CiphertextSizeBound)
    {
        auto x = device.upload(a);
        x.set_scale(1.0);
        auto y = device.upload(b);
        y.set_scale(1.0);
        a.scale() = b.scale() = 1.0;
        for (size_t i = 2; i < SEAL_CIPHERTEXT_SIZE_MAX; i++)
        {
            gpu.multiply(x, y, x);
            cpu.multiply_inplace(a, b);
        }
        same(a, device.download(x));
        EXPECT_THROW(gpu.multiply(x, y, x), invalid_argument);
        same(a, device.download(x));
    }
} // namespace
