// Licensed under the MIT license.

#pragma once

#include <map>
#include "state.h"

namespace seal::cuda::detail
{
    struct SwitchKey
    {
        SwitchKey(Stream &stream, std::size_t count) : limbs(count), data(stream)
        {}

        // [digit][component][active prime or special prime][coefficient]
        std::size_t limbs;
        Buffer<Word> data;
    };

    struct KeyStorage
    {
        explicit KeyStorage(std::shared_ptr<State> context) : state(std::move(context))
        {}

        std::shared_ptr<State> state;
        std::map<std::size_t, std::unique_ptr<SwitchKey>> keys;

        const SwitchKey &at(std::size_t index, std::size_t limbs) const;
    };
} // namespace seal::cuda::detail
