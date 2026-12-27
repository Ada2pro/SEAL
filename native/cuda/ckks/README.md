# Experimental CKKS circuits

Build with both `SEAL_USE_CUDA=ON` and `SEAL_BUILD_CUDA_BOOTSTRAP=ON`.
Link `SEAL::seal_cuda_ckks` from the same `SEALCuda` CMake package as the base extension.
The extra target depends on the [resident evaluator](../README.md).
Building or using the evaluator alone does not require these circuits.

## Preparing linear maps

[LinearTransformPlan](../include/seal/cuda/linear_transform.h) takes a sparse set of cyclic diagonals
in native SEAL slot order. Entry `r` holds the coefficients multiplying a left rotation by `r`.
A map consumes one data prime. Its plaintext scale includes that prime and the ratio of
the desired output scale to the expected input scale. Preparation encodes and uploads each
diagonal once. Empty, non-finite, and unrepresentable zero diagonals are rejected.

The default baby-step giant-step planner enumerates power-of-two block sizes and counts the
distinct nonzero inner and outer shifts. For equal counts it chooses the smaller block.
It rotates the diagonal by the negative outer shift before encoding. This leaves a common
outer rotation for each group of products. The direct strategy uses one group per diagonal.
The output can alias the input. Keep one workspace per execution stream and reuse it across calls.

## Preparing the CKKS embedding

`DFTPlan` composes adjacent FFT stages into sparse diagonal maps. Supply between one and eight
stages per layer, summing to log2 of the slot count, and an output scale at each rescale.
Each layer consumes a single data prime. Merging more stages reduces depth and can increase both
the number of diagonals and storage. Use `layers()`, `plaintext_bytes()`, and `rotations().bytes()`
to inspect costs. Initialize at the highest input level actually needed.

SEAL evaluates at powers of 3. Conjugating odd logical coordinates changes the generator to
−3, so all logical exponents equal 1 modulo 4. The circuit incorporates the change of coordinates
into the encoded diagonals and Galois elements. For degree N = 2s and a polynomial with real
coefficients c, the two outputs in slot j are c[rev(j)] and c[s + rev(j)], where rev reverses
log2(s) bits. The inverse circuit takes two real channels in that order. An exact monomial
at scale one implements multiplication by the logical imaginary unit. The split and merge
consume no extra levels. A multiplier other than one scales the whole transform.

The following function shows how a key owner can prepare keys in small batches. A service can
receive the corresponding serialized native Galois keys instead. Keep the same encryption key
throughout. The requested Galois **elements** include conjugated rotations and must use
the unsigned element overload of `create_galois_keys`.

```cpp
#include "seal/cuda/linear_transform.h"
#include "seal/seal.h"

seal::cuda::DeviceGaloisKeys prepare(
    const seal::cuda::DeviceContext &device, seal::KeyGenerator &owner,
    const seal::cuda::ckks::RotationPlan &plan)
{
    seal::cuda::DeviceGaloisKeys result;
    for (const auto &[element, level] : plan.entries())
    {
        seal::GaloisKeys batch;
        owner.create_galois_keys(std::vector<std::uint32_t>{ element }, batch);
        device.append(batch, level, result);
    }
    return result;
}
```

Merge requirements before generating keys to reuse elements common to several layers or circuits.
The following pair expects 8192 slots, at least six available rescalings, and data primes
near 44 bits in the part of the chain used by the transforms.

```cpp
using namespace seal::cuda::ckks;
std::vector<DFTLayer> layers{ { 4, 0x1p44 }, { 5, 0x1p44 }, { 4, 0x1p44 } };
DFTPlan inverse(device, { DFTDirection::coeff_to_slot, input.parms_id(), input.scale(), layers });
DFTPlan forward(device, { DFTDirection::slot_to_coeff, inverse.output_level(), inverse.output_scale(), layers });
RotationPlan rotations = inverse.rotations();
rotations.merge(forward.rotations());
auto keys = prepare(device, owner, rotations);
DFTWorkspace work;
seal::cuda::DeviceCiphertext real, imag, output;
inverse.coeff_to_slot(input, keys, real, imag, work);
forward.slot_to_coeff(real, imag, keys, output, work);
auto result = device.download(output);
```

The [tests](../tests/linear_transform.cpp) check arbitrary complex diagonals against plaintext
evaluation. They also verify each embedding direction using coefficients extracted independently
from a native `CKKSEncoder` plaintext. Run `seal_cuda_test --gtest_filter='CUDALinear.*'`.
The tests require a CUDA device. Key generation, encoding and import are offline operations.
The online evaluation path enqueues device work and performs no host encoding or input downloads.
