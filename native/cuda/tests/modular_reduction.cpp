// Licensed under the MIT license.

#include "seal/cuda/bootstrap.h"
#include "seal/seal.h"
#include "seal/util/ntt.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <random>
#include "gtest/gtest.h"

using namespace seal;
using namespace seal::cuda::ckks;
using namespace std;
namespace sc = seal::cuda;

namespace
{
    TEST(CUDABootstrap, CheckLayoutsBeforePreparation)
    {
        EXPECT_THROW(bootstrap_example(0), invalid_argument);
        EXPECT_THROW(bootstrap_example(3), invalid_argument);
        for (size_t levels : { 1U, 2U })
        {
            auto example = bootstrap_example(levels);
            SEALContext context(example.encryption);
            ASSERT_TRUE(context.parameters_set());
            EXPECT_EQ(context.key_context_data()->qualifiers().sec_level, sec_level_type::tc128);
            EXPECT_EQ(context.first_context_data()->chain_index(), 16 + levels);
            sc::DeviceContext device(context);
            auto p = example.circuit;
            p.scale *= 2;
            EXPECT_THROW(BootstrapPlan(device, p), invalid_argument);
            p = example.circuit;
            p.eval_mod.double_angles += levels;
            EXPECT_THROW(BootstrapPlan(device, p), invalid_argument);
            p = example.circuit;
            p.coeff_to_slot.clear();
            EXPECT_THROW(BootstrapPlan(device, p), invalid_argument);
        }
    }

    TEST(CUDABootstrap, CenteredRaise)
    {
        EncryptionParameters parms(scheme_type::ckks);
        constexpr size_t n = 8192;
        parms.set_poly_modulus_degree(n);
        parms.set_coeff_modulus(CoeffModulus::Create(n, { 55, 30, 48, 60 }));
        SEALContext context(parms);
        ASSERT_TRUE(context.parameters_set());
        auto top = context.first_context_data();
        auto last = context.last_context_data();
        auto q = last->parms().coeff_modulus()[0].value();
        KeyGenerator keys(context);
        Encryptor encryptor(context, keys.secret_key());
        CKKSEncoder encoder(context);
        Plaintext plain;
        encoder.encode(0.125, last->parms_id(), 0x1p40, plain);
        Ciphertext host;
        encryptor.encrypt_symmetric(plain, host);
        vector<vector<uint64_t>> centered;
        for (size_t k = 0; k < 2; k++)
        {
            auto limb = host.data(k);
            util::inverse_ntt_negacyclic_harvey(limb, last->small_ntt_tables()[0]);
            limb[0] = 0;
            limb[1] = q >> 1;
            limb[2] = (q >> 1) + 1;
            limb[3] = q - 1;
            centered.emplace_back(limb, limb + n);
            util::ntt_negacyclic_harvey(limb, last->small_ntt_tables()[0]);
        }
        sc::DeviceContext device(context);
        ModulusRaise raise(device);
        auto input = device.upload(host);
        sc::DeviceCiphertext result;
        raise.apply(input, result);
        raise.apply(input, input);
        EXPECT_THROW(raise.apply(input, input), invalid_argument);
        for (auto value : { &input, &result })
        {
            auto lifted = device.download(*value);
            ASSERT_EQ(lifted.parms_id(), top->parms_id());
            ASSERT_EQ(lifted.scale(), static_cast<double>(q));
            for (size_t k = 0; k < 2; k++)
            {
                for (size_t j = 0; j < lifted.coeff_modulus_size(); j++)
                {
                    uint64_t p = top->parms().coeff_modulus()[j].value();
                    auto limb = lifted.data(k) + n * j;
                    util::inverse_ntt_negacyclic_harvey(limb, top->small_ntt_tables()[j]);
                    for (size_t i = 0; i < n; i++)
                    {
                        uint64_t x = centered[k][i];
                        uint64_t expected = x > q / 2 ? (p - (q - x) % p) % p : x % p;
                        ASSERT_EQ(limb[i], expected);
                    }
                }
            }
        }
    }

    void test_periods(EvalModParameters p, int tail)
    {
        EncryptionParameters parms(scheme_type::ckks);
        parms.set_poly_modulus_degree(32768);
        vector<int> bits{ 40, 36, 30, 30 };
        bits.insert(bits.end(), p.double_angles, tail);
        bits.insert(bits.end(), 6, 51);
        bits.push_back(60);
        parms.set_coeff_modulus(CoeffModulus::Create(32768, bits));
        SEALContext context(parms);
        ASSERT_TRUE(context.parameters_set());
        sc::DeviceContext device(context);
        auto id = context.first_parms_id();
        constexpr double scale = 0x1p51;
        EXPECT_THROW(EvalModPlan(device, context.last_parms_id(), scale, p), invalid_argument);
        auto bad = p;
        bad.range = numeric_limits<double>::infinity();
        EXPECT_THROW(EvalModPlan(device, id, scale, bad), invalid_argument);
        bad = p;
        bad.polynomial_depth = 3;
        EXPECT_THROW(EvalModPlan(device, id, scale, bad), invalid_argument);
        EvalModPlan plan(device, id, scale, p);
        EXPECT_EQ(context.get_context_data(plan.output_level())->chain_index(), 3U);
        EXPECT_LT(plan.sampled_error(), 1e-10);
        EXPECT_LE(plan.degree(), 62U);
        EXPECT_GT(plan.plaintext_bytes(), 0U);

        KeyGenerator keys(context);
        RelinKeys relin;
        keys.create_relin_keys(relin);
        auto rk = device.upload(relin);
        Encryptor encryptor(context, keys.secret_key());
        Decryptor decryptor(context, keys.secret_key());
        CKKSEncoder encoder(context);
        vector<double> values(encoder.slot_count()), expected(values.size());
        mt19937 rng(582);
        int bound = static_cast<int>(p.range) - 1;
        uniform_int_distribution<int> period(-bound, bound);
        uniform_real_distribution<double> offset(-0.125, 0.125);
        for (size_t i = 0; i < values.size(); i++)
        {
            double fraction = i < 3 ? 0.0 : offset(rng);
            auto integer = i < 3 ? (static_cast<int>(i) - 1) * bound : period(rng);
            values[i] = (integer + fraction) / p.range;
            expected[i] = sin(2 * acos(-1.0) * fraction);
        }
        Plaintext plain;
        encoder.encode(values, scale, plain);
        Ciphertext host;
        encryptor.encrypt_symmetric(plain, host);
        auto input = device.upload(host);
        EvalModWorkspace work;
        input.set_scale(scale / 2);
        EXPECT_THROW(plan.apply(input, rk, input, work), invalid_argument);
        input.set_scale(scale);
        plan.apply(input, rk, input, work);
        EXPECT_EQ(input.parms_id(), plan.output_level());
        EXPECT_EQ(input.scale(), plan.output_scale());
        decryptor.decrypt(device.download(input), plain);
        vector<complex<double>> actual;
        encoder.decode(plain, actual);
        double maximum = 0, total = 0;
        for (size_t i = 0; i < values.size(); i++)
        {
            double error = abs(actual[i] - expected[i]);
            ASSERT_TRUE(isfinite(error));
            maximum = max(maximum, error);
            total += error * error;
        }
        testing::Test::RecordProperty("max_error_nano", to_string(maximum * 1e9));
        testing::Test::RecordProperty("rmse_nano", to_string(sqrt(total / values.size()) * 1e9));
        EXPECT_LT(maximum, 5e-4);
    }

    TEST(CUDABootstrap, EvalModAcrossPeriods)
    {
        test_periods(EvalModParameters{}, 46);
    }

    TEST(CUDABootstrap, EvalModWiderInterval)
    {
        EvalModParameters p;
        p.range = 448;
        p.double_angles = 7;
        test_periods(p, 51);
    }
} // namespace
