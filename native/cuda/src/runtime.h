// Licensed under the MIT license.

#pragma once

#include <cstddef>
#include <cuda_runtime_api.h>
#include <limits>
#include <stdexcept>
#include <utility>

namespace seal::cuda::detail
{
    void check(cudaError_t result, const char *operation);

    // A single submission queue. Allocations and their erasure are ordered on the same stream.
    class Stream
    {
    public:
        Stream();

        ~Stream() noexcept;

        Stream(const Stream &) = delete;

        Stream &operator=(const Stream &) = delete;

        cudaStream_t get() const noexcept
        {
            return stream_;
        }

        int device() const noexcept
        {
            return device_;
        }

        void check_device() const;

        void synchronize() const;

        void *allocate(std::size_t bytes) const;

        void release(void *data, std::size_t bytes) noexcept;

        std::size_t peak_bytes() const;

        void trim() const;

    private:
        int device_ = 0;
        cudaStream_t stream_ = nullptr;
        cudaMemPool_t pool_ = nullptr;
        cudaError_t release_error_ = cudaSuccess;
    };

    // The owner must outlive its buffers. Growth discards contents only after allocation succeeds.
    template <typename T>
    class Buffer
    {
    public:
        explicit Buffer(Stream &stream, std::size_t count = 0) : stream_(stream)
        {
            reserve(count);
        }

        ~Buffer() noexcept
        {
            stream_.release(data_, capacity_ * sizeof(T));
        }

        Buffer(const Buffer &) = delete;

        Buffer &operator=(const Buffer &) = delete;

        T *data() noexcept
        {
            return data_;
        }

        const T *data() const noexcept
        {
            return data_;
        }

        std::size_t capacity() const noexcept
        {
            return capacity_;
        }

        void reserve(std::size_t count)
        {
            if (count <= capacity_)
            {
                return;
            }
            if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
            {
                throw std::length_error("CUDA buffer size overflow");
            }
            auto next = static_cast<T *>(stream_.allocate(count * sizeof(T)));
            stream_.release(data_, capacity_ * sizeof(T));
            data_ = next;
            capacity_ = count;
        }

        void swap(Buffer &other)
        {
            if (&stream_ != &other.stream_)
            {
                throw std::invalid_argument("buffers belong to different streams");
            }
            std::swap(data_, other.data_);
            std::swap(capacity_, other.capacity_);
        }

        // Explicit host boundaries. Never retain a reference to caller-owned host storage.
        void upload(const T *source, std::size_t count)
        {
            if (!source || !count)
            {
                throw std::invalid_argument("empty CUDA upload");
            }
            reserve(count);
            stream_.check_device();
            check(cudaMemcpyAsync(data_, source, count * sizeof(T), cudaMemcpyHostToDevice, stream_.get()), "upload");
            stream_.synchronize();
        }

        void download(T *destination, std::size_t count) const
        {
            if (!destination || !count || count > capacity_)
            {
                throw std::invalid_argument("invalid CUDA download");
            }
            stream_.check_device();
            check(
                cudaMemcpyAsync(destination, data_, count * sizeof(T), cudaMemcpyDeviceToHost, stream_.get()),
                "download");
            stream_.synchronize();
        }

    private:
        Stream &stream_;
        T *data_ = nullptr;
        std::size_t capacity_ = 0;
    };
} // namespace seal::cuda::detail
