// Licensed under the MIT license.

#include <algorithm>
#include "evaluate.h"
#include "state.h"

using namespace std;

namespace seal::cuda
{
    namespace
    {
        using namespace detail;

        void compatible(const Storage &a, const Storage &b, bool same_scale)
        {
            if (a.level != b.level)
            {
                throw invalid_argument("parameter mismatch");
            }
            if (same_scale && !util::are_close(a.scale, b.scale))
            {
                throw invalid_argument("scale mismatch");
            }
        }

        // Addition and subtraction operate on the common components. A plaintext has just c0.
        void combine(const Storage &a, const Storage &b, Storage &destination, Operation operation)
        {
            compatible(a, b, true);
            auto &state = *a.state;
            auto stream = state.stream.get();
            auto common = min(a.size, b.size);
            auto size = max(a.size, b.size);
            Output output(
                destination, a.level, size, a.scale,
                (a.size < size && &a == &destination) || (b.size < size && &b == &destination));
            arithmetic(
                operation, { a.degree(), a.limbs(), common }, state.primes.data(), a.words.data(), b.words.data(),
                output.data(), stream);
            if (size != common)
            {
                auto &larger = a.size > b.size ? a : b;
                auto offset = common * a.stride();
                auto source = larger.words.data() + offset;
                auto target = output.data() + offset;
                if (operation == Operation::sub && b.size > a.size)
                {
                    arithmetic(
                        Operation::negate, { a.degree(), a.limbs(), size - common }, state.primes.data(), source,
                        nullptr, target, stream);
                }
                else if (source != target)
                {
                    check(
                        cudaMemcpyAsync(
                            target, source, (size - common) * a.stride() * sizeof(Word), cudaMemcpyDeviceToDevice,
                            stream),
                        "copy ciphertext components");
                }
            }
            output.commit();
        }
    } // namespace

    Evaluator::Evaluator(const DeviceContext &context) : state_(context.state_)
    {}

    void Evaluator::add(const DeviceCiphertext &a, const DeviceCiphertext &b, DeviceCiphertext &destination) const
    {
        auto &left = detail::read(a.storage_, state_);
        auto &right = detail::read(b.storage_, state_);
        combine(left, right, detail::write(destination.storage_, state_), detail::Operation::add);
    }

    void Evaluator::sub(const DeviceCiphertext &a, const DeviceCiphertext &b, DeviceCiphertext &destination) const
    {
        auto &left = detail::read(a.storage_, state_);
        auto &right = detail::read(b.storage_, state_);
        combine(left, right, detail::write(destination.storage_, state_), detail::Operation::sub);
    }

    void Evaluator::add_plain(const DeviceCiphertext &a, const DevicePlaintext &b, DeviceCiphertext &destination) const
    {
        auto &left = detail::read(a.storage_, state_);
        auto &right = detail::read(b.storage_, state_);
        combine(left, right, detail::write(destination.storage_, state_), detail::Operation::add);
    }

    void Evaluator::negate(const DeviceCiphertext &a, DeviceCiphertext &destination) const
    {
        auto &input = detail::read(a.storage_, state_);
        detail::Output output(detail::write(destination.storage_, state_), input.level, input.size, input.scale, false);
        detail::arithmetic(
            detail::Operation::negate, { input.degree(), input.limbs(), input.size }, state_->primes.data(),
            input.words.data(), nullptr, output.data(), state_->stream.get());
        output.commit();
    }

    void Evaluator::multiply_plain(
        const DeviceCiphertext &a, const DevicePlaintext &b, DeviceCiphertext &destination) const
    {
        auto &left = detail::read(a.storage_, state_);
        auto &right = detail::read(b.storage_, state_);
        compatible(left, right, false);
        detail::Output output(
            detail::write(destination.storage_, state_), left.level, left.size, left.scale * right.scale, false);
        detail::arithmetic(
            detail::Operation::product_plain, { left.degree(), left.limbs(), left.size }, state_->primes.data(),
            left.words.data(), right.words.data(), output.data(), state_->stream.get());
        output.commit();
    }

    void Evaluator::multiply(const DeviceCiphertext &a, const DeviceCiphertext &b, DeviceCiphertext &destination) const
    {
        auto &left = detail::read(a.storage_, state_);
        auto &right = detail::read(b.storage_, state_);
        compatible(left, right, false);
        auto size = left.size + right.size - 1;
        detail::Output output(
            detail::write(destination.storage_, state_), left.level, size, left.scale * right.scale,
            &a == &destination || &b == &destination);
        detail::multiply_polynomials(
            { left.degree(), left.limbs(), size }, state_->primes.data(), left.words.data(), left.size,
            right.words.data(), right.size, output.data(), state_->stream.get());
        output.commit();
    }

    void Evaluator::square(const DeviceCiphertext &a, DeviceCiphertext &destination) const
    {
        multiply(a, a, destination);
    }
} // namespace seal::cuda
