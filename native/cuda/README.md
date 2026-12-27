# CUDA extension for CKKS

The optional `SEAL::seal_cuda` target evaluates NTT-form CKKS ciphertexts on one CUDA device.
It uses the existing SEAL context, parameter identifiers, 64-bit residues, plaintexts, and ciphertexts.
Applications choose where to transfer data and can run a sequence of operations before returning to the host.
The CPU library and its serialization format are unchanged.

## Building

Leave `SEAL_USE_CUDA` off for a CPU-only build.
The extension requires a C++17 host compiler, CUDA Toolkit 11.3 or later, and a device and driver supporting stream-ordered memory pools.
Use a toolkit that supports the selected GPU architecture.
The following example uses CMake 3.24 or later to detect the local architecture.
For cross-compilation or earlier CMake versions, set `CMAKE_CUDA_ARCHITECTURES` to the target's numeric architecture.

```sh
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release \
    -DSEAL_USE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native \
    -DSEAL_BUILD_TESTS=ON -DSEAL_BUILD_EXAMPLES=ON -DSEAL_BUILD_BENCH=ON
cmake --build build-cuda --config Release --parallel
build-cuda/bin/sealtest
build-cuda/bin/seal_cuda_test
build-cuda/bin/seal_cuda_example
build-cuda/bin/seal_cuda_bench --benchmark_repetitions=11
```

For multi-configuration generators, use the corresponding configuration subdirectory for executables.
To use an installed build, install to a prefix on the CMake search path and link the extension from a C++ project.

```cmake
find_package(SEALCuda CONFIG REQUIRED)
target_link_libraries(my_application PRIVATE SEAL::seal_cuda)
```

The separate `SEALCuda` package locates SEAL and the CUDA runtime.
CPU consumers continue to use `find_package(SEAL CONFIG REQUIRED)`.

## Evaluating on the device

The [weighted sum example](examples/weighted_sum.cpp) includes parameter selection, public-key encryption, verification against native SEAL, decryption, and a plaintext accuracy check.
Given a validated CKKS context, a ciphertext, and an encoded weight at the same level, the central operation is as follows.

```cpp
#include "seal/cuda.h"

seal::Ciphertext weighted_square(
    const seal::SEALContext &context, const seal::Ciphertext &input, const seal::Plaintext &weight)
{
    seal::cuda::DeviceContext device(context);
    seal::cuda::Evaluator evaluator(device);
    auto x = device.upload(input);
    auto w = device.upload(weight);
    evaluator.square(x, x);
    evaluator.multiply_plain(x, w, x);
    return device.download(x);
}
```

Allow enough scale headroom for the product of the input scales.
For repeated work, retain the device context, pre-upload fixed inputs, and reuse destinations.
A default-constructed device object can be used as a destination.
Device objects are move-only and retain their execution state.
The two-argument `upload(source, destination)` overload reuses device capacity.
Changing scale metadata with `set_scale` does not rescale coefficients.

| Operation | Requirements | Result |
|---|---|---|
| `negate` | CKKS ciphertext | Same size and scale |
| `add`, `sub` | Same level and matching scales | Larger input size, left scale |
| `add_plain` | Same level and matching scales | Same ciphertext size and scale |
| `multiply_plain` | Same level | Same ciphertext size, product scale |
| `multiply`, `square` | Same level, valid output size and scale | Sum of component counts minus one, product scale |

All operations preserve the parameter identifier and NTT form.
Destinations may alias either ciphertext operand.
Keep inputs under the same encryption key.
A parameter identifier alone cannot establish key identity.
This extension does not need access to a secret key.
Encoding, encryption, decryption, serialization, and operations outside this table remain explicit host operations.
For example, download before using the CPU evaluator to relinearize or rescale.

## Execution and errors

A device context creates a non-blocking stream and a private memory pool on the current device.
Keep that device current when submitting work.
Copies of a context share its stream and scratch space.
Serialize host access to the same execution state and use separate device contexts for independent streams.
Objects from distinct execution states cannot be combined, even if their encryption parameters match.
The memory pool retains allocations for reuse.
Call `trim()` to synchronize and release unused blocks.
`peak_memory_bytes()` reports the high-water mark of used pool memory, excluding driver allocations and unused reserved blocks.
Buffers are cleared on the stream before release when the CUDA runtime is operational.
No additional side-channel protection or guaranteed erasure after device failure is claimed.

Uploads validate metadata and coefficient bounds and complete the copy before returning.
Evaluation enqueues kernels and checks launch errors.
Call `synchronize()` or `download()` to check completion.
When `SEAL_THROW_ON_TRANSPARENT_CIPHERTEXT` is enabled, the stream records transparent results, including intermediates.
The next synchronization or download reports a `std::logic_error` even if a later result is nontransparent.
Discard the outputs of a failed sequence.
Destructors do not report errors.
Invalid inputs raise `std::invalid_argument`, and CUDA runtime failures raise `std::runtime_error`.
There is no automatic CPU fallback.

## Measuring a workload

The [benchmark](bench/weighted_sum.cpp) checks the output against native SEAL before timing.
It compares identical weighted sums of 4 or 16 ciphertexts with one encoded coefficient per input.

- `cpu` runs native SEAL with preallocated outputs.
- `resident` uses pre-uploaded ciphertexts and plaintexts, including a synchronization after each sum.
- `transfers` validates and uploads every argument, evaluates, and downloads a native ciphertext.

All three use wall-clock time and exclude initial context construction, key generation, encoding, encryption, and decryption.
Repeat the build with `SEAL_USE_INTEL_HEXL=ON` for an accelerated CPU comparison where supported.
Small inputs and frequent transfers can favor CPU execution.
Report the parameter set, device, toolkit, CPU configuration, and timing boundary when comparing results.
