// Licensed under the MIT license.

#include "seal/cuda/modular_reduction.h"
#include "rns.h"
#include "state.h"

using namespace std;

namespace seal::cuda::ckks
{
    ModulusRaise::ModulusRaise(const DeviceContext &device) : state_(device.state_)
    {
        auto last = device.context().last_context_data();
        if (last->parms().coeff_modulus().size() != 1 || !device.context().first_context_data()->chain_index())
        {
            throw invalid_argument("modulus raising requires a full CKKS data chain");
        }
        device.prepare_transforms();
    }

    void ModulusRaise::apply(const DeviceCiphertext &input, DeviceCiphertext &output) const
    {
        auto &source = detail::read(input.storage_, state_);
        if (source.size != 2 || source.limbs() != 1)
        {
            throw invalid_argument("modulus raising expects two components at the last prime");
        }
        auto top = state_->context.first_context_data();
        const auto &moduli = top->parms().coeff_modulus();
        auto n = source.degree();
        auto &destination = detail::write(output.storage_, state_);
        auto &work = state_->workspace;
        work.reserve(2 * n);
        auto stream = state_->stream.get();
        auto primes = state_->primes.data();
        auto tables = state_->transforms->view(primes);
        // Copy both components before resizing an aliased destination.
        detail::check(
            cudaMemcpyAsync(
                work.data(), source.words.data(), 2 * n * sizeof(detail::Word), cudaMemcpyDeviceToDevice, stream),
            "copy bottom residues");
        detail::Output result(destination, top, 2, static_cast<double>(moduli[0].value()), false);
        detail::transform(work.data(), { n, 1, 2 }, tables, true, stream);
        detail::Shape shape{ n, moduli.size(), 2 };
        detail::lift_centered(work.data(), result.data(), shape, primes, 0, stream);
        detail::transform(result.data(), shape, tables, false, stream);
        result.commit();
    }
} // namespace seal::cuda::ckks
