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

## Refreshing a CKKS ciphertext

The [full example](../examples/bootstrap.cpp) prepares a refresh plan, encrypts 16,384 complex values
with a native public key, refreshes twice and checks every decoded slot. It also consumes all restored
levels by squaring, relinearizing and rescaling, then refreshes the arithmetic result.
Run on a device with sufficient free memory. The example plans use roughly 11 to 13 GiB of active
pool memory including the evaluation keys, plus allocator reservations and CUDA runtime overhead.
Generation and import can take several seconds per key set. Reuse the plan, workspace and keys.

```sh
cmake -S . -B build-circuits -DCMAKE_BUILD_TYPE=Release \
    -DSEAL_USE_CUDA=ON -DSEAL_BUILD_CUDA_BOOTSTRAP=ON -DCMAKE_CUDA_ARCHITECTURES=native \
    -DSEAL_BUILD_TESTS=ON -DSEAL_BUILD_EXAMPLES=ON -DSEAL_BUILD_BENCH=ON
cmake --build build-circuits --config Release --parallel
build-circuits/bin/sealtest
build-circuits/bin/seal_cuda_test
build-circuits/bin/seal_cuda_bootstrap 1
build-circuits/bin/seal_cuda_bootstrap 2
build-circuits/bin/seal_cuda_bootstrap_bench 1 11
```

The [benchmark](../bench/bootstrap.cpp) takes a residual level count and a sample count.
It reports the time to the first verified application result including setup, then two warmups
and repeated synchronized measurements for each scope. The resident measurement excludes all
input and output copies. Transfers include both copies. The application also performs encoding,
public-key encryption, decryption and decoding. All three reuse the prepared keys and plan.

### Parameter and accuracy limits

Both [example layouts](bootstrap.cpp) use SEAL's default context checks, native key generation,
degree 32,768 and a 60-bit special prime. Each has 881 bits in the key modulus. The circuit consumes
16 levels. Two layers implement each embedding direction. Six levels evaluate the cosine polynomial
and six more apply the double-angle identity. Each of the two real channels uses the same reduction plan.

| Residual levels | Bottom prime bits | Nominal scale | C2S output scale | EvalMod output scale |
|---:|---:|---:|---:|---:|
| 1 | 40 | 2^36 | 2^49 | 2^40 |
| 2 | 36 | 2^32 | 2^46.5 | 2^40 |

Use `bootstrap_example(levels)` to get matching encryption and circuit parameters.
`BootstrapPlan` accepts an existing device context and the circuit parameters. Call
`plan.apply(input, relin, rotations, output, workspace)` with native keys imported into that context.
The two-component input must be at the last data prime. Use explicit modulus switching to discard
unused levels when appropriate. The input scale may differ from the nominal value by at most half a bit.
The final linear map cancels its nominal scale factor, so the output retains the actual input scale.
The evaluator receives no secret key. No intermediate data needs to leave the device.

[Modulus raising](modulus_raise.cpp) inverse-transforms each component at the bottom prime q0,
extends its centered coefficients and transforms back to the full data basis.
Decryption of this intermediate includes an integer polynomial I in addition to the scaled
message coefficients a divided by q0. The inverse embedding produces two channels of t/K,
where t = I + a/q0 and K = 352 for these examples.
[Approximate reduction](eval_mod.cpp) shifts by −1/(4K) and evaluates a degree-62 Chebyshev
approximation to cos(2πKx/64). Six double angles give an approximation to sin(2πt).
The forward embedding absorbs q0 divided by 2π times the reciprocal of the nominal scale.
The circuit uses the first-order approximation of sine near zero.

These are experimental settings. Accuracy depends on the scaled message coefficients and on
the integer terms produced by modulus raising. Keep |t − 1/4| within K and |a/q0| small.
The evaluator cannot check the approximation domain of encrypted inputs. In particular, a constant
slot vector can concentrate the signal in a single coefficient, giving larger approximation error
than independent inputs of the same magnitude. The examples use real and imaginary parts in
[−0.25, 0.25]. A sampled approximation error describes only the polynomial on the preparation grid.
It gives no bound on the encrypted error or the probability of a failed refresh.
The examples make no claim of a production reliability bound. Repeated refreshes accumulate error.
Periodic or zero-padded inputs use the full circuit and the same number of rotations.

The [modular reduction tests](../tests/modular_reduction.cpp) check the centered lift at each residue
and both sides of the rounding threshold, reject invalid layouts, and evaluate encrypted periods
and fractional offsets on two intervals. The construction follows the standard
[approximate bootstrapping flow](https://eprint.iacr.org/2018/153) with a factored embedding
and independent scale planning for powers, polynomial products and double angles.
