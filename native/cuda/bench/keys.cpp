// Licensed under the MIT license.

#include "seal/cuda.h"
#include "seal/seal.h"
#include <algorithm>
#include <benchmark/benchmark.h>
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

    void square_rotate(benchmark::State &state, Mode mode)
    {
        size_t degree = static_cast<size_t>(state.range(0));
        EncryptionParameters parms(scheme_type::ckks);
        parms.set_poly_modulus_degree(degree);
        parms.set_coeff_modulus(CoeffModulus::Create(degree, vector<int>(degree / 2048, 50)));
        SEALContext context(parms);
        KeyGenerator keys(context);
        RelinKeys rk;
        GaloisKeys gk;
        keys.create_relin_keys(rk);
        keys.create_galois_keys(vector<int>{ 0, 1 }, gk);
        CKKSEncoder encoder(context);
        Encryptor encryptor(context, keys.secret_key());
        vector<double> values(encoder.slot_count());
        for (size_t i = 0; i < values.size(); i++)
        {
            values[i] = static_cast<double>(i) / static_cast<double>(values.size());
        }
        Plaintext encoded;
        encoder.encode(values, 0x1p45, encoded);
        Ciphertext input, reference;
        encryptor.encrypt_symmetric(encoded, input);

        Evaluator cpu(context);
        sc::DeviceContext device(context);
        sc::Evaluator gpu(device);
        auto relin = device.upload(rk);
        auto rotations = device.upload(gk);
        auto x = device.upload(input);
        sc::DeviceCiphertext out;
        auto native = [&] {
            cpu.square(input, reference);
            cpu.relinearize_inplace(reference, rk);
            cpu.rescale_to_next_inplace(reference);
            cpu.rotate_vector_inplace(reference, 1, gk);
            cpu.complex_conjugate_inplace(reference, gk);
        };
        auto evaluate = [&] {
            gpu.square(x, out);
            gpu.relinearize(out, relin, out);
            gpu.rescale_to_next(out, out);
            gpu.rotate_vector(out, 1, rotations, out);
            gpu.complex_conjugate(out, rotations, out);
        };
        native();
        evaluate();
        auto check = device.download(out);
        auto words = reference.size() * degree * reference.coeff_modulus_size();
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
                device.upload(input, x);
                evaluate();
                auto host = device.download(out);
                benchmark::DoNotOptimize(host);
            }
        }
        state.SetItemsProcessed(state.iterations() * static_cast<int64_t>(encoder.slot_count()));
        state.counters["key_bytes"] = static_cast<double>(relin.bytes() + rotations.bytes());
        state.counters["pool_peak_bytes"] = static_cast<double>(device.peak_memory_bytes());
    }

    const auto degrees = [](auto *benchmark) {
        benchmark->Arg(8192)->Arg(16384)->Arg(32768)->UseRealTime()->Unit(benchmark::kMicrosecond);
    };

    BENCHMARK_CAPTURE(square_rotate, cpu, Mode::cpu)->Apply(degrees);
    BENCHMARK_CAPTURE(square_rotate, resident, Mode::resident)->Apply(degrees);
    BENCHMARK_CAPTURE(square_rotate, transfers, Mode::transfers)->Apply(degrees);
} // namespace
