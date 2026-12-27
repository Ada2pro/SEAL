// Licensed under the MIT license.

#include "seal/cuda/bootstrap.h"
#include "seal/seal.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <iostream>
#include <numeric>
#include <random>
#include <string>

using namespace std;
using namespace seal;
using namespace seal::cuda::ckks;
namespace sc = seal::cuda;

namespace
{
    using Clock = chrono::steady_clock;

    template <typename Function>
    double measure(Function f)
    {
        auto start = Clock::now();
        f();
        return chrono::duration<double, milli>(Clock::now() - start).count();
    }

    template <typename Function>
    void report(const string &name, size_t count, Function f)
    {
        f();
        f();
        vector<double> samples(count);
        for (auto &entry : samples)
        {
            entry = measure(f);
        }
        sort(samples.begin(), samples.end());
        auto mean = accumulate(samples.begin(), samples.end(), 0.0) / static_cast<double>(count);
        double variance = 0;
        for (auto entry : samples)
        {
            variance += (entry - mean) * (entry - mean);
        }
        auto median = (samples[count / 2] + samples[(count - 1) / 2]) / 2;
        cout << name << ',' << count << ',' << mean << ',' << median << ','
             << sqrt(variance / static_cast<double>(count - 1)) << ',' << samples[count - 1 - count / 20] << ','
             << samples.front() << endl;
    }
} // namespace

int main(int argc, char **argv)
{
    if (argc > 3 || (argc >= 2 && string(argv[1]) != "1" && string(argv[1]) != "2"))
    {
        cerr << "Usage: seal_cuda_bootstrap_bench [1|2] [samples]" << endl;
        return 2;
    }
    size_t levels = argc >= 2 && string(argv[1]) == "2" ? 2 : 1;
    size_t count = argc == 3 ? stoul(argv[2]) : 11;
    if (count < 2 || count > 10000)
    {
        throw invalid_argument("expected between 2 and 10000 samples");
    }
    auto start = Clock::now();
    auto example = bootstrap_example(levels);
    SEALContext context(example.encryption);
    if (!context.parameters_set())
    {
        throw invalid_argument(context.parameter_error_message());
    }
    sc::DeviceContext device(context);
    device.prepare_transforms();
    auto prepared = Clock::now();
    BootstrapPlan plan(device, example.circuit);
    auto compiled = Clock::now();
    KeyGenerator keys(context);
    PublicKey pk;
    keys.create_public_key(pk);
    RelinKeys rk;
    sc::DeviceRelinKeys relin;
    sc::DeviceGaloisKeys rotations;
    auto generation = measure([&] { keys.create_relin_keys(rk); });
    auto uploads = measure([&] { relin = device.upload(rk); });
    for (auto &[element, level] : plan.rotations().entries())
    {
        GaloisKeys batch;
        generation += measure([&] { keys.create_galois_keys(vector<uint32_t>{ element }, batch); });
        uploads += measure([&] { device.append(batch, level, rotations); });
    }

    CKKSEncoder encoder(context);
    Encryptor encryptor(context, pk);
    Decryptor decryptor(context, keys.secret_key());
    vector<complex<double>> values(encoder.slot_count());
    mt19937 rng(32);
    uniform_real_distribution<double> uniform(-0.25, 0.25);
    for (auto &value : values)
    {
        value = { uniform(rng), uniform(rng) };
    }
    Plaintext plain;
    Ciphertext host, result;
    auto encode = [&] {
        encoder.encode(values, context.last_parms_id(), plan.scale(), plain);
        encryptor.encrypt(plain, host);
    };
    vector<complex<double>> decoded;
    auto decode = [&] {
        decryptor.decrypt(result, plain);
        encoder.decode(plain, decoded);
    };
    sc::DeviceCiphertext input, output;
    BootstrapWorkspace work;
    auto evaluate = [&] {
        plan.apply(input, relin, rotations, output, work);
    };
    auto transfers = [&] {
        device.upload(host, input);
        evaluate();
        result = device.download(output);
    };
    auto application = [&] {
        encode();
        transfers();
        decode();
    };
    application();
    auto first = Clock::now();
    auto verify = [&] {
        double maximum = 0, total = 0;
        for (size_t i = 0; i < values.size(); i++)
        {
            auto error = abs(values[i] - decoded[i]);
            if (!isfinite(error))
            {
                throw logic_error("non-finite CKKS output");
            }
            maximum = max(maximum, error);
            total += error * error;
        }
        if (maximum > 0.005 || output.chain_index() != levels || output.scale() != plan.scale())
        {
            throw logic_error("incorrect refresh");
        }
        cout << "max_error=" << maximum << ",rmse=" << sqrt(total / static_cast<double>(values.size())) << endl;
    };
    verify();
    cout << "slots=" << values.size() << ",levels=" << levels
         << ",init_ms=" << chrono::duration<double, milli>(prepared - start).count()
         << ",plan_ms=" << chrono::duration<double, milli>(compiled - prepared).count()
         << ",eval_key_gen_ms=" << generation << ",key_import_ms=" << uploads
         << ",first_application_including_setup_ms=" << chrono::duration<double, milli>(first - start).count() << endl;
    cout << "key_bytes=" << rotations.bytes() + relin.bytes() << ",plaintext_bytes=" << plan.plaintext_bytes() << endl;
    cout << "scope,samples,mean_ms,median_ms,sd_ms,p95_ms,min_ms" << endl;
    report("resident", count, [&] {
        evaluate();
        device.synchronize();
    });
    report("transfers", count, transfers);
    report("application", count, application);
    verify();
    cout << "peak_pool_bytes=" << device.peak_memory_bytes() << endl;
    return 0;
}
