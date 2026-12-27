// Licensed under the MIT license.

#include <type_traits>
#include "modular.cuh"
#include "runtime.h"

namespace seal::cuda::detail
{
    namespace
    {
        constexpr unsigned threads = 256;

        template <Operation op>
        __global__ void arithmetic_kernel(
            std::size_t degree, const Prime *primes, const Word *left, const Word *right, Word *result,
            const Multiplier *scalars)
        {
            auto offset = blockIdx.x * blockDim.x + threadIdx.x;
            if (offset >= degree)
            {
                return;
            }
            auto limb = blockIdx.y;
            auto index = (blockIdx.z * gridDim.y + limb) * degree + offset;
            const auto &p = primes[limb];
            auto a = left[index];
            if constexpr (op == Operation::add)
            {
                result[index] = add_mod(a, right[index], p.value);
            }
            else if constexpr (op == Operation::sub)
            {
                result[index] = sub_mod(a, right[index], p.value);
            }
            else if constexpr (op == Operation::negate)
            {
                result[index] = negate_mod(a, p.value);
            }
            else if constexpr (op == Operation::product)
            {
                result[index] = multiply_mod(a, right[index], p);
            }
            else if constexpr (op == Operation::product_plain)
            {
                result[index] = multiply_mod(a, right[limb * degree + offset], p);
            }
            else if constexpr (op == Operation::scalar)
            {
                result[index] = multiply_mod(a, scalars[limb], p.value);
            }
            else if constexpr (op == Operation::reduce)
            {
                result[index] = reduce_word(a, p);
            }
        }
    } // namespace

    void arithmetic(
        Operation operation, Shape shape, const Prime *primes, const Word *left, const Word *right, Word *result,
        cudaStream_t stream, const Multiplier *scalars)
    {
        if (!shape.degree || shape.degree > (1U << 17) || !shape.limbs || shape.limbs > 256 || !shape.batch ||
            shape.batch > 65535 || !left || !result || !primes || (operation == Operation::scalar && !scalars) ||
            ((operation == Operation::add || operation == Operation::sub || operation == Operation::product ||
              operation == Operation::product_plain) &&
             !right))
        {
            throw std::invalid_argument("invalid CUDA arithmetic operands");
        }
        dim3 grid(
            static_cast<unsigned>((shape.degree + threads - 1) / threads), static_cast<unsigned>(shape.limbs),
            static_cast<unsigned>(shape.batch));
        auto launch = [&](auto op) {
            arithmetic_kernel<decltype(op)::value>
                <<<grid, threads, 0, stream>>>(shape.degree, primes, left, right, result, scalars);
        };
        switch (operation)
        {
        case Operation::add:
            launch(std::integral_constant<Operation, Operation::add>{});
            break;
        case Operation::sub:
            launch(std::integral_constant<Operation, Operation::sub>{});
            break;
        case Operation::negate:
            launch(std::integral_constant<Operation, Operation::negate>{});
            break;
        case Operation::product:
            launch(std::integral_constant<Operation, Operation::product>{});
            break;
        case Operation::product_plain:
            launch(std::integral_constant<Operation, Operation::product_plain>{});
            break;
        case Operation::scalar:
            launch(std::integral_constant<Operation, Operation::scalar>{});
            break;
        case Operation::reduce:
            launch(std::integral_constant<Operation, Operation::reduce>{});
            break;
        default:
            throw std::invalid_argument("invalid CUDA arithmetic operation");
        }
        check(cudaGetLastError(), "launch arithmetic kernel");
    }
} // namespace seal::cuda::detail
