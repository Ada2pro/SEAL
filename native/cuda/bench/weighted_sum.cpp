// Licensed under the MIT license.

#include "seal/cuda.h"
#include "seal/seal.h"
#include <algorithm>
#include <benchmark/benchmark.h>
#include <cmath>
#include <vector>

using namespace std;
using namespace seal;
namespace sc = seal::cuda;

namespace
{
    enum class Mode
    {
        cpu,
        resident,
        transfers
    };

    void weighted_sum(benchmark::State &state, Mode mode)
    {
        auto degree = static_cast<size_t>(state.range(0));
        auto count = static_cast<size_t>(state.range(1));
        EncryptionParameters parms(scheme_type::ckks);
        parms.set_poly_modulus_degree(degree);
        parms.set_coeff_modulus(CoeffModulus::Create(degree, vector<int>(degree / 2048, 50)));
        SEALContext context(parms);
        KeyGenerator keys(context);
        Encryptor encryptor(context, keys.secret_key());
        CKKSEncoder encoder(context);
        Evaluator cpu(context);
        sc::DeviceContext device(context);
        sc::Evaluator gpu(device);
        double scale = degree == 4096 ? 0x1p22 : 0x1p40;
        vector<Ciphertext> inputs(count);
        vector<Plaintext> weights(count);
        vector<sc::DeviceCiphertext> x(count);
        vector<sc::DevicePlaintext> w(count);
        vector<double> values(encoder.slot_count());
        for (size_t j = 0; j < count; j++)
        {
            for (size_t i = 0; i < values.size(); i++)
            {
                values[i] = sin(static_cast<double>(i + j) / 127);
            }
            Plaintext plain;
            encoder.encode(values, scale, plain);
            encryptor.encrypt_symmetric(plain, inputs[j]);
            encoder.encode(1.0 / static_cast<double>(j + 1), scale, weights[j]);
            device.upload(inputs[j], x[j]);
            device.upload(weights[j], w[j]);
        }
        Ciphertext reference, temporary;
        sc::DeviceCiphertext result, term;
        auto native = [&] {
            cpu.multiply_plain(inputs[0], weights[0], reference);
            for (size_t j = 1; j < count; j++)
            {
                cpu.multiply_plain(inputs[j], weights[j], temporary);
                cpu.add_inplace(reference, temporary);
            }
        };
        auto evaluate = [&] {
            gpu.multiply_plain(x[0], w[0], result);
            for (size_t j = 1; j < count; j++)
            {
                gpu.multiply_plain(x[j], w[j], term);
                gpu.add(result, term, result);
            }
        };

        // Preallocate both outputs and verify the whole result before timing.
        native();
        evaluate();
        auto check = device.download(result);
        size_t words = reference.size() * reference.poly_modulus_degree() * reference.coeff_modulus_size();
        if (reference.parms_id() != check.parms_id() || reference.size() != check.size() ||
            reference.scale() != check.scale() || !equal(reference.data(), reference.data() + words, check.data()))
        {
            state.SkipWithError("CPU and CUDA results differ");
            return;
        }
        for (auto _ : state)
        {
            if (mode == Mode::cpu)
            {
                native();
                benchmark::DoNotOptimize(reference);
            }
            else if (mode == Mode::resident)
            {
                evaluate();
                device.synchronize();
            }
            else
            {
                for (size_t j = 0; j < count; j++)
                {
                    device.upload(inputs[j], x[j]);
                    device.upload(weights[j], w[j]);
                }
                evaluate();
                auto host = device.download(result);
                benchmark::DoNotOptimize(host);
            }
        }
        state.SetItemsProcessed(state.iterations() * static_cast<int64_t>(encoder.slot_count()));
    }

    const auto shapes = [](auto *benchmark) {
        for (int degree : { 4096, 8192, 16384, 32768 })
        {
            for (int count : { 4, 16 })
            {
                benchmark->Args({ degree, count });
            }
        }
        benchmark->UseRealTime()->Unit(benchmark::kMicrosecond);
    };

    BENCHMARK_CAPTURE(weighted_sum, cpu, Mode::cpu)->Apply(shapes);
    BENCHMARK_CAPTURE(weighted_sum, resident, Mode::resident)->Apply(shapes);
    BENCHMARK_CAPTURE(weighted_sum, transfers, Mode::transfers)->Apply(shapes);
} // namespace

BENCHMARK_MAIN();
