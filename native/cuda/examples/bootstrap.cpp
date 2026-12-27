// Licensed under the MIT license.

#include "seal/cuda/bootstrap.h"
#include "seal/seal.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <iostream>
#include <random>
#include <string>

using namespace seal;
using namespace seal::cuda::ckks;
using namespace std;
namespace sc = seal::cuda;

int main(int argc, char **argv)
{
    // A full-slot research example. Keep SEAL's default parameter checks enabled.
    if (argc > 2 || (argc == 2 && string(argv[1]) != "1" && string(argv[1]) != "2"))
    {
        cerr << "Usage: seal_cuda_bootstrap [1|2]" << endl;
        return 2;
    }
    size_t levels = argc == 2 && string(argv[1]) == "2" ? 2 : 1;
    auto example = bootstrap_example(levels);
    SEALContext context(example.encryption);
    if (!context.parameters_set())
    {
        throw invalid_argument(context.parameter_error_message());
    }
    sc::DeviceContext device(context);
    sc::Evaluator evaluator(device);
    BootstrapPlan plan(device, example.circuit);
    BootstrapWorkspace workspace;
    cout << "Prepared plaintext bytes = " << plan.plaintext_bytes() << endl;
    cout << "Planned Galois key bytes = " << plan.rotations().bytes() << endl;

    KeyGenerator owner(context);
    PublicKey public_key;
    owner.create_public_key(public_key);
    RelinKeys relin;
    owner.create_relin_keys(relin);
    auto rk = device.upload(relin);
    sc::DeviceGaloisKeys gk;
    // A key owner can serialize and send these batches separately to the evaluator.
    for (auto &[element, level] : plan.rotations().entries())
    {
        GaloisKeys batch;
        owner.create_galois_keys(vector<uint32_t>{ element }, batch);
        device.append(batch, level, gk);
    }
    if (gk.bytes() != plan.rotations().bytes())
    {
        throw logic_error("unexpected key storage");
    }

    Encryptor encryptor(context, public_key);
    Decryptor decryptor(context, owner.secret_key());
    CKKSEncoder encoder(context);
    vector<complex<double>> values(encoder.slot_count());
    mt19937 random(521);
    uniform_real_distribution<double> distribution(-0.25, 0.25);
    for (auto &value : values)
    {
        value = { distribution(random), distribution(random) };
    }
    Plaintext plain;
    encoder.encode(values, context.last_parms_id(), plan.scale(), plain);
    Ciphertext source;
    encryptor.encrypt(plain, source);
    auto x = device.upload(source);

    // Check an actual multiplication after each refresh. The two rounds refresh the same
    // message, using modulus switching to return the refreshed value to the bottom prime.
    auto verify = [&](const sc::DeviceCiphertext &result, size_t squarings) {
        decryptor.decrypt(device.download(result), plain);
        vector<complex<double>> actual;
        encoder.decode(plain, actual);
        double maximum = 0, total = 0;
        for (size_t i = 0; i < values.size(); i++)
        {
            auto expected = values[i];
            for (size_t j = 0; j < squarings; j++)
            {
                expected *= expected;
            }
            auto error = abs(actual[i] - expected);
            if (!isfinite(error))
            {
                throw logic_error("non-finite CKKS output");
            }
            maximum = max(maximum, error);
            total += error * error;
        }
        cout << "Squarings = " << squarings << ", max error = " << maximum
             << ", RMSE = " << sqrt(total / static_cast<double>(values.size())) << endl;
        return maximum;
    };
    sc::DeviceCiphertext squared;
    double worst = 0;
    for (int iteration = 1; iteration <= 2; iteration++)
    {
        if (iteration > 1)
        {
            evaluator.mod_switch_to(x, context.last_parms_id(), x);
        }
        plan.apply(x, rk, gk, x, workspace);
        if (x.parms_id() != plan.output_level() || x.chain_index() != levels || x.scale() != plan.scale())
        {
            throw logic_error("unexpected bootstrap output metadata");
        }
        cout << "Refresh " << iteration << " at chain index " << x.chain_index() << endl;
        worst = max(worst, verify(x, 0));
        for (size_t j = 1; j <= levels; j++)
        {
            evaluator.square(j == 1 ? x : squared, squared);
            evaluator.relinearize(squared, rk, squared);
            evaluator.rescale_to_next(squared, squared);
            worst = max(worst, verify(squared, j));
        }
    }
    // Refresh the result of the arithmetic itself, preserving the actual post-rescale scale.
    auto scale = squared.scale();
    plan.apply(squared, rk, gk, squared, workspace);
    if (squared.scale() != scale || squared.chain_index() != levels)
    {
        throw logic_error("scale or level was lost after rescaling");
    }
    worst = max(worst, verify(squared, levels));
    cout << "Peak device pool usage = " << device.peak_memory_bytes() << " bytes" << endl;
    return worst < 0.005 ? 0 : 1;
}
