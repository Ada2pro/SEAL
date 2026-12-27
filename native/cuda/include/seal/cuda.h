// Licensed under the MIT license.

#pragma once

#include "seal/ciphertext.h"
#include "seal/galoiskeys.h"
#include "seal/plaintext.h"
#include "seal/relinkeys.h"
#include <memory>
#include <type_traits>

namespace seal::cuda
{
    namespace ckks
    {
        class ModulusRaise;
        class LinearTransformPlan;
    } // namespace ckks

    namespace detail
    {
        struct State;
        struct Storage;
        struct KeyStorage;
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
        friend class ckks::ModulusRaise;
        friend class ckks::LinearTransformPlan;

        std::unique_ptr<detail::Storage> storage_;
    };

    using DeviceCiphertext = DeviceObject<Ciphertext>;
    using DevicePlaintext = DeviceObject<Plaintext>;

    /** Evaluation keys imported from their native SEAL representations. */
    template <typename Host>
    class DeviceKeys
    {
        static_assert(std::is_same_v<Host, RelinKeys> || std::is_same_v<Host, GaloisKeys>);

    public:
        DeviceKeys() noexcept;

        ~DeviceKeys();

        DeviceKeys(DeviceKeys &&) noexcept;

        DeviceKeys &operator=(DeviceKeys &&) noexcept;

        DeviceKeys(const DeviceKeys &) = delete;

        DeviceKeys &operator=(const DeviceKeys &) = delete;

        std::size_t size() const noexcept;

        std::size_t bytes() const noexcept;

    private:
        friend class DeviceContext;
        friend class Evaluator;

        std::unique_ptr<detail::KeyStorage> storage_;
    };

    using DeviceRelinKeys = DeviceKeys<RelinKeys>;
    using DeviceGaloisKeys = DeviceKeys<GaloisKeys>;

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

        /** Access the host parameters used for planning and preparing plaintexts. */
        const SEALContext &context() const noexcept;

        /** Validate and copy an object. The source can be released on return. */
        DeviceCiphertext upload(const Ciphertext &source) const;

        DevicePlaintext upload(const Plaintext &source) const;

        DeviceRelinKeys upload(const RelinKeys &source) const;

        DeviceGaloisKeys upload(const GaloisKeys &source) const;

        /** Append disjoint rotations, retaining the active moduli at max_level and the special prime. */
        void append(const GaloisKeys &source, parms_id_type max_level, DeviceGaloisKeys &destination) const;

        /** Prepare the per-prime NTT and modulus switching tables before timed evaluation. */
        void prepare_transforms() const;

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
        friend class ckks::ModulusRaise;
        friend class ckks::LinearTransformPlan;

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

        void rescale_to_next(const DeviceCiphertext &a, DeviceCiphertext &destination) const;

        void mod_switch_to_next(const DeviceCiphertext &a, DeviceCiphertext &destination) const;

        void mod_switch_to_next(const DevicePlaintext &a, DevicePlaintext &destination) const;

        void mod_switch_to(const DeviceCiphertext &a, parms_id_type level, DeviceCiphertext &destination) const;

        void mod_switch_to(const DevicePlaintext &a, parms_id_type level, DevicePlaintext &destination) const;

        void relinearize(const DeviceCiphertext &a, const DeviceRelinKeys &keys, DeviceCiphertext &destination) const;

        void apply_galois(
            const DeviceCiphertext &a, std::uint32_t element, const DeviceGaloisKeys &keys,
            DeviceCiphertext &destination) const;

        void rotate_vector(
            const DeviceCiphertext &a, int steps, const DeviceGaloisKeys &keys, DeviceCiphertext &destination) const;

        void complex_conjugate(
            const DeviceCiphertext &a, const DeviceGaloisKeys &keys, DeviceCiphertext &destination) const;

    private:
        std::shared_ptr<detail::State> state_;
    };
} // namespace seal::cuda
