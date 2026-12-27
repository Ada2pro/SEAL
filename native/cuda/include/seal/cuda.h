// Licensed under the MIT license.

#pragma once

#include "seal/ciphertext.h"
#include "seal/plaintext.h"
#include <memory>
#include <type_traits>

namespace seal::cuda
{
    namespace detail
    {
        struct State;
        struct Storage;
    } // namespace detail

    /**
    Move-only storage for an NTT-form CKKS object. An empty object is a valid output destination.
    Objects retain the execution state of their originating DeviceContext.
    */
    template <typename Host>
    class DeviceObject
    {
        static_assert(std::is_same_v<Host, Ciphertext> || std::is_same_v<Host, Plaintext>);

    public:
        DeviceObject() noexcept;

        ~DeviceObject();

        DeviceObject(DeviceObject &&) noexcept;

        DeviceObject &operator=(DeviceObject &&) noexcept;

        DeviceObject(const DeviceObject &) = delete;

        DeviceObject &operator=(const DeviceObject &) = delete;

        /** Returns the number of RNS polynomials, or zero for an empty object. */
        std::size_t size() const noexcept;

        parms_id_type parms_id() const;

        std::size_t chain_index() const;

        double scale() const;

        /** Changes only the scale metadata, just as assigning to Ciphertext::scale() does. */
        void set_scale(double scale);

    private:
        friend class DeviceContext;
        friend class Evaluator;

        std::unique_ptr<detail::Storage> storage_;
    };

    using DeviceCiphertext = DeviceObject<Ciphertext>;
    using DevicePlaintext = DeviceObject<Plaintext>;

    /**
    A CKKS context, private device memory pool, and non-blocking stream on the current CUDA device.
    Copies share the stream. Serialize access to one context, including its objects and evaluators.
    Use distinct contexts for concurrent work. An object cannot be used with an unrelated context.
    */
    class DeviceContext
    {
    public:
        explicit DeviceContext(const SEALContext &context);

        DeviceContext(const DeviceContext &) = default;

        DeviceContext &operator=(const DeviceContext &) = default;

        /** Validate and copy an object. The source can be released on return. */
        DeviceCiphertext upload(const Ciphertext &source) const;

        DevicePlaintext upload(const Plaintext &source) const;

        void upload(const Ciphertext &source, DeviceCiphertext &destination) const;

        void upload(const Plaintext &source, DevicePlaintext &destination) const;

        /** Wait for earlier operations and return a native SEAL object. */
        Ciphertext download(const DeviceCiphertext &source) const;

        Plaintext download(const DevicePlaintext &source) const;

        /** Wait for earlier operations and report execution or transparent-result errors. */
        void synchronize() const;

        /** Synchronize and release unused pool memory back to the driver. */
        void trim() const;

        /** Peak bytes in use by this context's pool, excluding CUDA driver allocations. */
        std::size_t peak_memory_bytes() const;

    private:
        friend class Evaluator;

        std::shared_ptr<detail::State> state_;
    };

    /**
    Asynchronous CKKS operations on device-resident inputs. Each destination may alias a ciphertext input.
    Parameter errors are reported immediately. Call DeviceContext::synchronize or download to check execution.
    */
    class Evaluator
    {
    public:
        explicit Evaluator(const DeviceContext &context);

        void add(const DeviceCiphertext &a, const DeviceCiphertext &b, DeviceCiphertext &destination) const;

        void sub(const DeviceCiphertext &a, const DeviceCiphertext &b, DeviceCiphertext &destination) const;

        void negate(const DeviceCiphertext &a, DeviceCiphertext &destination) const;

        void add_plain(const DeviceCiphertext &a, const DevicePlaintext &b, DeviceCiphertext &destination) const;

        void multiply_plain(const DeviceCiphertext &a, const DevicePlaintext &b, DeviceCiphertext &destination) const;

        void multiply(const DeviceCiphertext &a, const DeviceCiphertext &b, DeviceCiphertext &destination) const;

        void square(const DeviceCiphertext &a, DeviceCiphertext &destination) const;

    private:
        std::shared_ptr<detail::State> state_;
    };
} // namespace seal::cuda
