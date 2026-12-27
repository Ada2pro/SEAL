// Licensed under the MIT license.

#include "seal/cuda.h"
#include "seal/seal.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <sstream>
#include "gtest/gtest.h"

using namespace std;
using namespace seal;
namespace sc = seal::cuda;

namespace
{
    SEALContext context_with(const vector<int> &bits)
    {
        EncryptionParameters parms(scheme_type::ckks);
        parms.set_poly_modulus_degree(8192);
        parms.set_coeff_modulus(CoeffModulus::Create(8192, bits));
        return SEALContext(parms);
    }

    void equal_ciphertexts(const Ciphertext &reference, const Ciphertext &actual)
    {
        ASSERT_EQ(actual.parms_id(), reference.parms_id());
        ASSERT_EQ(actual.scale(), reference.scale());
        ASSERT_EQ(actual.size(), reference.size());
        ASSERT_TRUE(actual.is_ntt_form());
        ASSERT_EQ(actual.coeff_modulus_size(), reference.coeff_modulus_size());
        auto count = reference.size() * reference.coeff_modulus_size() * reference.poly_modulus_degree();
        auto pair = mismatch(reference.data(), reference.data() + count, actual.data());
        if (pair.first != reference.data() + count)
        {
            FAIL() << "coefficient " << pair.first - reference.data() << ", expected " << *pair.first << ", got "
                   << *pair.second;
        }
    }

    class CUDAKeys : public ::testing::Test
    {
    protected:
        SEALContext context{ context_with({ 60, 40, 40, 60 }) };
        KeyGenerator generator{ context };
        Encryptor encryptor{ context, generator.secret_key() };
        Decryptor decryptor{ context, generator.secret_key() };
        CKKSEncoder encoder{ context };
        Evaluator cpu{ context };
        sc::DeviceContext device{ context };
        sc::Evaluator gpu{ device };
        Ciphertext input;
        Plaintext plain;
        vector<complex<double>> slots;
        GaloisKeys rotations;
        RelinKeys relin;

        void SetUp() override
        {
            slots.resize(encoder.slot_count());
            for (size_t i = 0; i < slots.size(); i++)
            {
                slots[i] = { cos(i * 0.043), sin(i * 0.06) };
            }
            encoder.encode(slots, 0x1p40, plain);
            encryptor.encrypt_symmetric(plain, input);
            generator.create_galois_keys(vector<int>{ 0, 1, -1, 4, -4 }, rotations);
            generator.create_relin_keys(relin);
        }
    };

    TEST_F(CUDAKeys, LevelsAndPlaintexts)
    {
        auto x = device.upload(input);
        auto p = device.upload(plain);
        sc::DeviceCiphertext reduced;
        sc::DevicePlaintext dropped;
        gpu.mod_switch_to(x, context.last_parms_id(), reduced);
        gpu.mod_switch_to(p, context.last_parms_id(), dropped);
        Ciphertext ref;
        cpu.mod_switch_to(input, context.last_parms_id(), ref);
        equal_ciphertexts(ref, device.download(reduced));
        while (x.chain_index())
        {
            gpu.mod_switch_to_next(x, x);
            gpu.mod_switch_to_next(p, p);
            cpu.mod_switch_to_next_inplace(input);
            cpu.mod_switch_to_next_inplace(plain);
            equal_ciphertexts(input, device.download(x));
            EXPECT_EQ(plain, device.download(p));
        }
        EXPECT_EQ(plain, device.download(dropped));
        EXPECT_THROW(gpu.mod_switch_to_next(x, x), invalid_argument);
        EXPECT_THROW(gpu.rescale_to_next(x, x), invalid_argument);
        EXPECT_THROW(gpu.mod_switch_to(x, context.first_parms_id(), x), invalid_argument);
        EXPECT_THROW(gpu.mod_switch_to(p, parms_id_zero, p), invalid_argument);
        equal_ciphertexts(input, device.download(x));
    }

    TEST(CUDALevels, DivideAndRoundDifferentPrimeSizes)
    {
        for (vector<int> widths : { vector<int>{ 60, 40, 40, 60 }, vector<int>{ 38, 60, 45, 60 } })
        {
            auto context = context_with(widths);
            ASSERT_TRUE(context.parameters_set());
            KeyGenerator keys(context);
            Encryptor encryptor(context, keys.secret_key());
            CKKSEncoder encoder(context);
            Evaluator cpu(context);
            sc::DeviceContext device(context);
            sc::Evaluator gpu(device);
            device.prepare_transforms();
            for (auto level = context.first_context_data(); level->next_context_data();
                 level = level->next_context_data())
            {
                Plaintext p;
                encoder.encode(0.125, level->parms_id(), 0x1p35, p);
                Ciphertext a;
                encryptor.encrypt_symmetric(p, a);
                for (int size : { 2, 3 })
                {
                    if (size == 3)
                    {
                        cpu.square_inplace(a);
                    }
                    auto x = device.upload(a);
                    sc::DeviceCiphertext y;
                    gpu.rescale_to_next(x, y);
                    gpu.rescale_to_next(x, x);
                    Ciphertext ref;
                    cpu.rescale_to_next(a, ref);
                    equal_ciphertexts(ref, device.download(x));
                    equal_ciphertexts(ref, device.download(y));
                }
            }
        }
    }

    TEST_F(CUDAKeys, AllLevelsAndComposedRotations)
    {
        auto gk = device.upload(rotations);
        auto rk = device.upload(relin);
        EXPECT_EQ(gk.size(), rotations.size());
        EXPECT_EQ(rk.size(), 1U);
        EXPECT_EQ(gk.bytes(), rotations.size() * rk.bytes());
        encoder.encode(slots, 0x1p24, plain);
        encryptor.encrypt_symmetric(plain, input);
        for (;;)
        {
            auto x = device.upload(input);
            sc::DeviceCiphertext out;
            Ciphertext reference;
            for (int step : { 0, 1, -1, 3, -3, 4095 })
            {
                SCOPED_TRACE(step);
                gpu.rotate_vector(x, step, gk, out);
                cpu.rotate_vector(input, step, rotations, reference);
                equal_ciphertexts(reference, device.download(out));
            }
            gpu.complex_conjugate(x, gk, out);
            cpu.complex_conjugate(input, rotations, reference);
            equal_ciphertexts(reference, device.download(out));
            auto element = context.key_context_data()->galois_tool()->get_elt_from_step(4);
            gpu.apply_galois(x, element, gk, out);
            cpu.apply_galois(input, element, rotations, reference);
            equal_ciphertexts(reference, device.download(out));
            gpu.square(x, x);
            gpu.relinearize(x, rk, out);
            gpu.relinearize(x, rk, x);
            cpu.square(input, reference);
            cpu.relinearize_inplace(reference, relin);
            equal_ciphertexts(reference, device.download(x));
            equal_ciphertexts(reference, device.download(out));
            if (input.parms_id() == context.last_parms_id())
            {
                break;
            }
            cpu.mod_switch_to_next_inplace(input);
        }
    }

    TEST_F(CUDAKeys, ResidentSequence)
    {
        auto gk = device.upload(rotations);
        auto rk = device.upload(relin);
        auto x = device.upload(input);
        gpu.square(x, x);
        gpu.relinearize(x, rk, x);
        gpu.rescale_to_next(x, x);
        gpu.rotate_vector(x, 3, gk, x);
        gpu.complex_conjugate(x, gk, x);
        auto result = device.download(x);
        cpu.square_inplace(input);
        cpu.relinearize_inplace(input, relin);
        cpu.rescale_to_next_inplace(input);
        cpu.rotate_vector_inplace(input, 3, rotations);
        cpu.complex_conjugate_inplace(input, rotations);
        equal_ciphertexts(input, result);
        decryptor.decrypt(result, plain);
        vector<complex<double>> decoded;
        encoder.decode(plain, decoded);
        for (size_t i = 0; i < slots.size(); i++)
        {
            auto v = slots[(i + 3) % slots.size()];
            ASSERT_LT(abs(decoded[i] - conj(v * v)), 1e-5);
        }
    }

    TEST_F(CUDAKeys, LevelLimitedAndSerializedKeys)
    {
        stringstream buffer;
        rotations.save(buffer, compr_mode_type::none);
        GaloisKeys loaded;
        loaded.load(context, buffer);
        auto next = context.first_context_data()->next_context_data();
        sc::DeviceGaloisKeys gk;
        device.append(loaded, next->parms_id(), gk);
        EXPECT_EQ(gk.bytes(), 5U * 2 * 2 * 3 * 8192 * sizeof(uint64_t));
        auto x = device.upload(input);
        EXPECT_THROW(gpu.rotate_vector(x, 1, gk, x), invalid_argument);
        EXPECT_THROW(device.append(loaded, next->parms_id(), gk), invalid_argument);
        gpu.mod_switch_to_next(x, x);
        gpu.rotate_vector(x, 1, gk, x);
        cpu.mod_switch_to_next_inplace(input);
        cpu.rotate_vector_inplace(input, 1, rotations);
        equal_ciphertexts(input, device.download(x));
    }

    TEST_F(CUDAKeys, RejectInvalidKeys)
    {
        auto x = device.upload(input);
        auto gk = device.upload(rotations);
        sc::DeviceContext other(context);
        auto rk = other.upload(relin);
        EXPECT_THROW(gpu.relinearize(x, rk, x), invalid_argument);
        EXPECT_THROW(gpu.apply_galois(x, 2, gk, x), invalid_argument);
        EXPECT_THROW(gpu.apply_galois(x, 16385, gk, x), invalid_argument);
        EXPECT_THROW(gpu.rotate_vector(x, 2, gk, x), invalid_argument);
        EXPECT_THROW(gpu.rotate_vector(x, numeric_limits<int>::min(), gk, x), invalid_argument);
        EXPECT_THROW(gpu.rotate_vector(x, 4096, gk, x), invalid_argument);
        equal_ciphertexts(input, device.download(x));
        relin.data()[0].pop_back();
        EXPECT_THROW(device.upload(relin), invalid_argument);
        rotations.parms_id() = parms_id_zero;
        EXPECT_THROW(device.upload(rotations), invalid_argument);
        gpu.square(x, x);
        EXPECT_THROW(gpu.rotate_vector(x, 1, gk, x), invalid_argument);
    }
} // namespace
