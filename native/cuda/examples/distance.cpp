// Licensed under the MIT license.

#include "seal/cuda.h"
#include "seal/seal.h"
#include <algorithm>
#include <cmath>
#include <complex>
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
    KeyGenerator generator(context);
    PublicKey public_key;
    RelinKeys relin;
    GaloisKeys rotations;
    generator.create_public_key(public_key);
    generator.create_relin_keys(relin);
    generator.create_galois_keys(vector<int>{ 1, 2 }, rotations);
    Encryptor encryptor(context, public_key);
    Decryptor decryptor(context, generator.secret_key());
    CKKSEncoder encoder(context);
    vector<double> left(encoder.slot_count()), right(left.size());
    for (size_t i = 0; i < left.size(); i++)
    {
        left[i] = sin(static_cast<double>(i) / 23);
        right[i] = cos(static_cast<double>(i) / 17);
    }
    auto encrypt = [&](const vector<double> &values) {
        Plaintext encoded;
        encoder.encode(values, 0x1p40, encoded);
        Ciphertext encrypted;
        encryptor.encrypt(encoded, encrypted);
        return encrypted;
    };
    Ciphertext a = encrypt(left), b = encrypt(right);

    sc::DeviceContext device(context);
    sc::Evaluator gpu(device);
    device.prepare_transforms();
    auto rk = device.upload(relin);
    sc::DeviceGaloisKeys gk;
    // The rotations are used only after rescaling. Omit unused rows and columns on the device.
    auto next = context.first_context_data()->next_context_data();
    device.append(rotations, next->parms_id(), gk);
    auto x = device.upload(a), y = device.upload(b);

    // Sliding squared Euclidean distance over four consecutive real entries.
    // For non-overlapping four-dimensional vectors, read slots 0, 4, 8, ...
    sc::DeviceCiphertext rotated;
    gpu.sub(x, y, x);
    gpu.square(x, x);
    gpu.relinearize(x, rk, x);
    gpu.rescale_to_next(x, x);
    for (int step : { 1, 2 })
    {
        gpu.rotate_vector(x, step, gk, rotated);
        gpu.add(x, rotated, x);
    }
    auto result = device.download(x);

    Evaluator cpu(context);
    Ciphertext term;
    cpu.sub_inplace(a, b);
    cpu.square_inplace(a);
    cpu.relinearize_inplace(a, relin);
    cpu.rescale_to_next_inplace(a);
    for (int step : { 1, 2 })
    {
        cpu.rotate_vector(a, step, rotations, term);
        cpu.add_inplace(a, term);
    }
    auto words = a.size() * a.coeff_modulus_size() * a.poly_modulus_degree();
    if (result.parms_id() != a.parms_id() || result.size() != a.size() || result.scale() != a.scale() ||
        !equal(a.data(), a.data() + words, result.data()))
    {
        throw logic_error("CPU and CUDA results differ");
    }
    Plaintext plain;
    decryptor.decrypt(result, plain);
    vector<complex<double>> decoded;
    encoder.decode(plain, decoded);
    double maximum = 0;
    for (size_t i = 0; i < decoded.size(); i++)
    {
        double expected = 0;
        for (size_t k = 0; k < 4; k++)
        {
            auto j = (i + k) % left.size();
            auto delta = left[j] - right[j];
            expected += delta * delta;
        }
        auto error = abs(decoded[i] - expected);
        if (!isfinite(error))
        {
            throw logic_error("non-finite CKKS output");
        }
        maximum = max(maximum, error);
    }
    cout << "Maximum absolute error over " << decoded.size() << " windows = " << maximum << endl;
    cout << "Device evaluation key bytes = " << rk.bytes() + gk.bytes() << endl;
    return maximum < 1e-5 ? 0 : 1;
}
