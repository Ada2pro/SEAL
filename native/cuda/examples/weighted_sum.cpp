// Licensed under the MIT license.

#include "seal/cuda.h"
#include "seal/seal.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <vector>

using namespace std;
using namespace seal;
namespace sc = seal::cuda;

int main()
{
    EncryptionParameters parms(scheme_type::ckks);
    parms.set_poly_modulus_degree(8192);
    parms.set_coeff_modulus(CoeffModulus::Create(8192, { 60, 40, 40, 60 }));
    SEALContext context(parms);
    if (!context.parameters_set())
    {
        throw invalid_argument(context.parameter_error_message());
    }

    KeyGenerator keys(context);
    PublicKey public_key;
    keys.create_public_key(public_key);
    Encryptor encryptor(context, public_key);
    Decryptor decryptor(context, keys.secret_key());
    CKKSEncoder encoder(context);
    Evaluator cpu(context);
    sc::DeviceContext device(context);
    sc::Evaluator gpu(device);

    // Each slot holds one observation. Each ciphertext holds one feature across all observations.
    constexpr array<double, 3> weights{ 0.75, -0.25, 0.5 };
    constexpr double bias = 0.125;
    constexpr double scale = 0x1p40;
    vector<double> expected(encoder.slot_count(), bias), values(expected.size());
    array<Ciphertext, weights.size()> features;
    array<Plaintext, weights.size()> coefficients;
    array<sc::DeviceCiphertext, weights.size()> x;
    array<sc::DevicePlaintext, weights.size()> w;
    for (size_t j = 0; j < weights.size(); j++)
    {
        for (size_t i = 0; i < values.size(); i++)
        {
            values[i] = sin(static_cast<double>((j + 1) * i) / 127);
            expected[i] += weights[j] * values[i];
        }
        Plaintext encoded;
        encoder.encode(values, scale, encoded);
        encryptor.encrypt(encoded, features[j]);
        encoder.encode(weights[j], scale, coefficients[j]);
        x[j] = device.upload(features[j]);
        w[j] = device.upload(coefficients[j]);
    }
    Plaintext intercept;
    encoder.encode(bias, scale * scale, intercept);
    auto offset = device.upload(intercept);

    // All six operations use the same device stream. Each product has scale 2^80.
    sc::DeviceCiphertext score, term;
    gpu.multiply_plain(x[0], w[0], score);
    for (size_t j = 1; j < weights.size(); j++)
    {
        gpu.multiply_plain(x[j], w[j], term);
        gpu.add(score, term, score);
    }
    gpu.add_plain(score, offset, score);
    Ciphertext result = device.download(score);

    Ciphertext reference, temporary;
    cpu.multiply_plain(features[0], coefficients[0], reference);
    for (size_t j = 1; j < weights.size(); j++)
    {
        cpu.multiply_plain(features[j], coefficients[j], temporary);
        cpu.add_inplace(reference, temporary);
    }
    cpu.add_plain_inplace(reference, intercept);
    size_t words = reference.size() * reference.poly_modulus_degree() * reference.coeff_modulus_size();
    if (result.parms_id() != reference.parms_id() || result.scale() != reference.scale() ||
        result.size() != reference.size() || !equal(reference.data(), reference.data() + words, result.data()))
    {
        throw logic_error("CPU and CUDA results differ");
    }

    Plaintext decrypted;
    decryptor.decrypt(result, decrypted);
    vector<double> decoded;
    encoder.decode(decrypted, decoded);
    double maximum = 0;
    for (size_t i = 0; i < decoded.size(); i++)
    {
        if (!isfinite(decoded[i]))
        {
            throw logic_error("non-finite CKKS output");
        }
        maximum = max(maximum, abs(expected[i] - decoded[i]));
    }
    cout << "Verified " << decoded.size() << " scores against SEAL and plaintext inputs." << endl;
    cout << "Maximum absolute error = " << maximum << endl;
    return maximum < 1e-5 ? 0 : 1;
}
