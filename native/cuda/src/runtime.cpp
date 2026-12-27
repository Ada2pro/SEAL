// Licensed under the MIT license.

#include "runtime.h"
#include <cstdint>
#include <string>

using namespace std;

namespace seal::cuda::detail
{
    namespace
    {
        // Allow a caller to destroy objects after switching the current device.
        class ScopedDevice
        {
        public:
            explicit ScopedDevice(int device) noexcept
            {
                if (cudaGetDevice(&previous_) == cudaSuccess && previous_ != device)
                {
                    restore_ = cudaSetDevice(device) == cudaSuccess;
                }
            }

            ~ScopedDevice() noexcept
            {
                if (restore_)
                {
                    cudaSetDevice(previous_);
                }
            }

        private:
            int previous_ = 0;
            bool restore_ = false;
        };
    } // namespace

    void check(cudaError_t result, const char *operation)
    {
        if (result != cudaSuccess)
        {
            throw runtime_error(string("CUDA ") + operation + " failed: " + cudaGetErrorString(result));
        }
    }

    Stream::Stream()
    {
        check(cudaGetDevice(&device_), "get device");
        int supported = 0;
        check(cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, device_), "query memory pools");
        if (!supported)
        {
            throw runtime_error("CUDA device does not support stream-ordered memory pools");
        }
        cudaMemPoolProps properties{};
        properties.allocType = cudaMemAllocationTypePinned;
        properties.location.type = cudaMemLocationTypeDevice;
        properties.location.id = device_;
        check(cudaMemPoolCreate(&pool_, &properties), "create memory pool");
        try
        {
            // Keep the high-water mark across synchronization. The caller can trim unused blocks.
            uint64_t threshold = numeric_limits<uint64_t>::max();
            check(cudaMemPoolSetAttribute(pool_, cudaMemPoolAttrReleaseThreshold, &threshold), "set release threshold");
            check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "create stream");
        }
        catch (...)
        {
            cudaMemPoolDestroy(pool_);
            throw;
        }
    }

    Stream::~Stream() noexcept
    {
        ScopedDevice guard(device_);
        cudaStreamSynchronize(stream_);
        cudaStreamDestroy(stream_);
        cudaMemPoolDestroy(pool_);
    }

    void Stream::check_device() const
    {
        int device;
        check(cudaGetDevice(&device), "get current device");
        if (device != device_)
        {
            throw logic_error("current CUDA device does not match the context");
        }
    }

    void Stream::synchronize() const
    {
        check_device();
        check(cudaStreamSynchronize(stream_), "synchronize");
        check(release_error_, "release buffer");
    }

    void *Stream::allocate(size_t bytes) const
    {
        check_device();
        void *data = nullptr;
        check(cudaMallocFromPoolAsync(&data, bytes, pool_, stream_), "allocate");
        return data;
    }

    void Stream::release(void *data, size_t bytes) noexcept
    {
        if (data)
        {
            ScopedDevice guard(device_);
            auto clear = cudaMemsetAsync(data, 0, bytes, stream_);
            auto release = cudaFreeAsync(data, stream_);
            if (release_error_ == cudaSuccess)
            {
                release_error_ = clear == cudaSuccess ? release : clear;
            }
        }
    }

    size_t Stream::peak_bytes() const
    {
        uint64_t bytes = 0;
        check(cudaMemPoolGetAttribute(pool_, cudaMemPoolAttrUsedMemHigh, &bytes), "query peak pool usage");
        return static_cast<size_t>(bytes);
    }

    void Stream::trim() const
    {
        synchronize();
        check(cudaMemPoolTrimTo(pool_, 0), "trim memory pool");
    }
} // namespace seal::cuda::detail
