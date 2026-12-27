// Licensed under the MIT license.

#pragma once

#include "seal/cuda.h"
#include "ntttables.h"
#include "runtime.h"
#include "tables.h"

namespace seal::cuda::detail
{
    using Level = std::shared_ptr<const SEALContext::ContextData>;

    struct State
    {
        explicit State(const SEALContext &context);

        void synchronize();

        void prepare_transforms();

        SEALContext context;
        Stream stream;
        Buffer<Prime> primes{ stream };
        Buffer<Word> scratch{ stream };
        Buffer<Word> workspace{ stream };
        Buffer<Multiplier> inverses{ stream };
        std::unique_ptr<NTTTables> transforms;
#ifdef SEAL_THROW_ON_TRANSPARENT_CIPHERTEXT
        Buffer<unsigned> transparent{ stream };
#endif
    };

    struct Storage
    {
        explicit Storage(std::shared_ptr<State> owner) : state(std::move(owner)), words(state->stream)
        {}

        std::size_t degree() const noexcept
        {
            return level->parms().poly_modulus_degree();
        }

        std::size_t limbs() const noexcept
        {
            return level->parms().coeff_modulus().size();
        }

        std::size_t stride() const noexcept
        {
            return degree() * limbs();
        }

        std::shared_ptr<State> state;
        Buffer<Word> words;
        Level level;
        std::size_t size = 0;
        double scale = 1.0;
    };

    void validate_scale(const Level &level, double scale);

    const Storage &read(const std::unique_ptr<Storage> &object, const std::shared_ptr<State> &state);

    Storage &write(std::unique_ptr<Storage> &object, const std::shared_ptr<State> &state);

    // Reuse one scratch allocation for operations that cannot overwrite their inputs.
    class Output
    {
    public:
        Output(Storage &destination, Level level, std::size_t size, double scale, bool use_scratch);

        Word *data() const noexcept
        {
            return buffer_.data();
        }

        void commit();

    private:
        Storage &destination_;
        Level level_;
        std::size_t size_;
        double scale_;
        Buffer<Word> &buffer_;
    };
} // namespace seal::cuda::detail
