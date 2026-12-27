// Licensed under the MIT license.

#include "seal/cuda/linear_transform.h"
#include "seal/seal.h"
#include "seal/util/ntt.h"
#include <cmath>
#include <complex>
#include <limits>
#include <random>
#include "gtest/gtest.h"

using namespace std;
using namespace seal;
using namespace seal::cuda::ckks;
namespace sc = seal::cuda;

namespace
{
    using Complex = complex<double>;

    SEALContext parameters(size_t degree, const vector<int> &bits)
    {
        EncryptionParameters parms(scheme_type::ckks);
        parms.set_poly_modulus_degree(degree);
        parms.set_coeff_modulus(CoeffModulus::Create(degree, bits));
        return SEALContext(parms);
    }

    sc::DeviceGaloisKeys generate(const sc::DeviceContext &device, KeyGenerator &generator, const RotationPlan &plan)
    {
        sc::DeviceGaloisKeys keys;
        for (auto &[element, level] : plan.entries())
        {
            GaloisKeys batch;
            generator.create_galois_keys(vector<uint32_t>{ element }, batch);
            device.append(batch, level, keys);
        }
        EXPECT_EQ(plan.bytes(), keys.bytes());
        EXPECT_EQ(plan.entries().size(), keys.size());
        return keys;
    }

    void compare(
        const sc::DeviceContext &device, Decryptor &decryptor, const CKKSEncoder &encoder,
        const sc::DeviceCiphertext &value, const vector<Complex> &reference, double tolerance)
    {
        Plaintext plain;
        auto host = device.download(value);
        decryptor.decrypt(host, plain);
        vector<Complex> actual;
        encoder.decode(plain, actual);
        ASSERT_EQ(reference.size(), actual.size());
        for (size_t i = 0; i < reference.size(); i++)
        {
            ASSERT_LT(abs(reference[i] - actual[i]), tolerance)
                << "slot " << i << ", expected " << reference[i] << ", got " << actual[i];
        }
    }

    TEST(CUDALinear, NonuniformComplexDiagonals)
    {
        auto context = parameters(8192, { 60, 40, 40, 60 });
        KeyGenerator generator(context);
        Encryptor encryptor(context, generator.secret_key());
        Decryptor decryptor(context, generator.secret_key());
        CKKSEncoder encoder(context);
        sc::DeviceContext device(context);
        auto s = encoder.slot_count();
        vector<Complex> input(s), reference(s);
        mt19937 random(13);
        uniform_real_distribution<double> uniform(-0.5, 0.5);
        for (auto &value : input)
        {
            value = { uniform(random), uniform(random) };
        }
        LinearTransformPlan::Diagonals diagonals;
        for (size_t j = 0; j < 16; j++)
        {
            size_t shift = (s + j - 8) % s;
            auto &diagonal = diagonals[shift];
            for (size_t i = 0; i < s; i++)
            {
                diagonal.emplace_back(uniform(random), uniform(random));
                reference[i] += diagonal[i] * input[(i + shift) % s];
            }
        }
        Plaintext encoded;
        encoder.encode(input, 0x1p40, encoded);
        Ciphertext host;
        encryptor.encrypt_symmetric(encoded, host);
        LinearTransformWorkspace workspace;
        for (auto strategy : { TransformStrategy::direct, TransformStrategy::baby_step_giant_step })
        {
            LinearTransformPlan plan(device, host.parms_id(), host.scale(), 0x1p38, diagonals, strategy);
            auto info = plan.info();
            EXPECT_EQ(info.diagonals, 16U);
            EXPECT_EQ(info.baby_rotations + info.giant_rotations, strategy == TransformStrategy::direct ? 15U : 6U);
            auto keys = generate(device, generator, plan.rotations());
            auto x = device.upload(host);
            plan.apply(x, keys, x, workspace);
            EXPECT_EQ(x.scale(), 0x1p38);
            EXPECT_EQ(x.chain_index(), 1U);
            compare(device, decryptor, encoder, x, reference, 1e-5);
            EXPECT_THROW(plan.apply(x, keys, x, workspace), invalid_argument);
            if (strategy == TransformStrategy::baby_step_giant_step)
            {
                LinearTransformPlan fused(
                    device, host.parms_id(), host.scale(), 0x1p38, diagonals,
                    TransformStrategy::fused_baby_step_giant_step);
                auto y = device.upload(host);
                fused.apply(y, keys, y, workspace);
                auto a = device.download(x), b = device.download(y);
                ASSERT_EQ(a.parms_id(), b.parms_id());
                ASSERT_EQ(a.scale(), b.scale());
                ASSERT_EQ(a.size(), b.size());
                size_t words = a.size() * a.poly_modulus_degree() * a.coeff_modulus_size();
                EXPECT_TRUE(equal(a.data(), a.data() + words, b.data()));
            }
        }
    }

    TEST(CUDALinear, InvalidPlans)
    {
        auto context = parameters(8192, { 60, 40, 40, 60 });
        sc::DeviceContext device(context);
        auto id = context.first_parms_id();
        RotationPlan plan(context);
        EXPECT_THROW(plan.require(2, id), invalid_argument);
        EXPECT_THROW(plan.require(3, context.key_parms_id()), invalid_argument);
        plan.require(3, context.last_parms_id());
        plan.require(3, id);
        plan.require(3, context.last_parms_id());
        EXPECT_EQ(plan.entries().at(3), id);
        RotationPlan other(parameters(8192, { 60, 35, 35, 60 }));
        EXPECT_THROW(plan.merge(other), invalid_argument);
        LinearTransformPlan::Diagonals diagonals;
        auto prepare = [&] {
            return LinearTransformPlan(device, id, 0x1p40, 0x1p40, diagonals);
        };
        EXPECT_THROW(prepare(), invalid_argument);
        diagonals[0] = vector<Complex>(10, 1);
        EXPECT_THROW(prepare(), invalid_argument);
        diagonals[0] = vector<Complex>(4096);
        EXPECT_THROW(prepare(), invalid_argument);
        diagonals[0][12] = numeric_limits<double>::infinity();
        EXPECT_THROW(prepare(), invalid_argument);
        DFTParameters p{ DFTDirection::coeff_to_slot, id, 0x1p40, { { 5, 0x1p40 }, { 5, 0x1p40 } } };
        EXPECT_THROW(DFTPlan(device, p), invalid_argument);
        p.layers = { { 12, 0x1p40 } };
        EXPECT_THROW(DFTPlan(device, p), invalid_argument);
        p.layers = { { 4, 0x1p40 }, { 4, 0x1p40 }, { 4, 0x1p40 } };
        EXPECT_THROW(DFTPlan(device, p), invalid_argument);
    }

    TEST(CUDALinear, IndependentEmbeddingDirections)
    {
        // Keep the special prime larger than every data prime. A smaller special prime
        // increases key switching noise in the split channels, especially at the first slots.
        auto context = parameters(16384, { 54, 44, 44, 44, 44, 44, 44, 44, 60 });
        ASSERT_TRUE(context.parameters_set());
        KeyGenerator generator(context);
        Encryptor encryptor(context, generator.secret_key());
        Decryptor decryptor(context, generator.secret_key());
        CKKSEncoder encoder(context);
        sc::DeviceContext device(context);
        constexpr double scale = 0x1p44;
        auto slots = encoder.slot_count();
        vector<Complex> source(slots), real(slots), imag(slots);
        mt19937 random(4127);
        uniform_real_distribution<double> uniform(-0.5, 0.5);
        for (auto &value : source)
        {
            value = { uniform(random), uniform(random) };
        }
        auto first = context.first_context_data();
        Plaintext plain;
        encoder.encode(source, scale, plain);
        Ciphertext host;
        encryptor.encrypt_symmetric(plain, host);
        auto input = device.upload(host);

        // Read the native encoder's rounded coefficients independently of either DFT circuit.
        util::inverse_ntt_negacyclic_harvey(plain.data(), first->small_ntt_tables()[0]);
        auto q = first->parms().coeff_modulus()[0].value();
        auto coefficient = [&](size_t i) {
            auto x = plain[i];
            return (x > q / 2 ? -static_cast<double>(q - x) : static_cast<double>(x)) / scale;
        };
        for (uint64_t i = 0; i < slots; i++)
        {
            size_t j = static_cast<size_t>(util::reverse_bits(i, 13));
            real[i] = coefficient(j);
            imag[i] = coefficient(j + slots);
        }
        vector<DFTLayer> layers{ { 4, scale }, { 5, scale }, { 4, scale } };
        DFTPlan c2s(device, { DFTDirection::coeff_to_slot, input.parms_id(), scale, layers });
        DFTPlan s2c(device, { DFTDirection::slot_to_coeff, c2s.output_level(), scale, layers });
        RotationPlan plan = c2s.rotations();
        plan.merge(s2c.rotations());
        auto keys = generate(device, generator, plan);
        DFTWorkspace workspace;
        sc::DeviceCiphertext a, b, out;
        EXPECT_THROW(c2s.coeff_to_slot(input, keys, a, a, workspace), invalid_argument);
        EXPECT_THROW(s2c.coeff_to_slot(input, keys, a, b, workspace), invalid_argument);
        c2s.coeff_to_slot(input, keys, a, b, workspace);
        EXPECT_EQ(a.parms_id(), c2s.output_level());
        EXPECT_EQ(b.scale(), c2s.output_scale());
        compare(device, decryptor, encoder, a, real, 1e-6);
        compare(device, decryptor, encoder, b, imag, 1e-6);

        auto encrypt_channel = [&](const vector<Complex> &values) {
            Plaintext channel;
            encoder.encode(values, c2s.output_level(), scale, channel);
            encryptor.encrypt_symmetric(channel, host);
            return device.upload(host);
        };
        auto x = encrypt_channel(real), y = encrypt_channel(imag);
        s2c.slot_to_coeff(x, y, keys, out, workspace);
        compare(device, decryptor, encoder, out, source, 1e-5);
        s2c.slot_to_coeff(a, b, keys, a, workspace);
        EXPECT_EQ(a.parms_id(), s2c.output_level());
        EXPECT_EQ(a.chain_index(), 1U);
        compare(device, decryptor, encoder, a, source, 1e-5);
    }
} // namespace
