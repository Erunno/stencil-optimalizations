#pragma once

#include "stencil/implementation.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// What the GPU implementations share: the buffers and the timing of the iterations on the device, the shape of a
// launch, and the functions with which the files of this directory add their implementations to the list.

namespace stencil {

inline constexpr unsigned int warp_size = 32;

inline void check_cuda(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

template <typename Value>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(Value)) {
            throw std::overflow_error("CUDA buffer is too large");
        }
        check_cuda(cudaMalloc(&data_, count * sizeof(Value)), "cudaMalloc");
    }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    ~DeviceBuffer() { cudaFree(data_); }
    Value *get() const { return static_cast<Value *>(data_); }

private:
    void *data_ = nullptr;
};

class Event {
public:
    Event() { check_cuda(cudaEventCreate(&event_), "cudaEventCreate"); }
    Event(const Event &) = delete;
    Event &operator=(const Event &) = delete;
    ~Event() { cudaEventDestroy(event_); }
    cudaEvent_t get() const { return event_; }

private:
    cudaEvent_t event_ = nullptr;
};

// Uploads `host`, runs `step(input, output, remaining)` until it has done all the iterations, with the buffers
// swapped in between, and downloads the result back into `host`. A step returns how many of the remaining
// iterations it does. Returns the time of the steps in milliseconds.
template <typename Value, typename Step>
double iterate_on_device(std::vector<Value> &host, std::size_t iterations, Step step) {
    DeviceBuffer<Value> first(host.size());
    DeviceBuffer<Value> second(host.size());
    Value *input = first.get();
    Value *output = second.get();
    check_cuda(cudaMemcpy(input, host.data(), host.size() * sizeof(Value), cudaMemcpyHostToDevice),
               "cudaMemcpy(input)");
    Event start;
    Event end;
    check_cuda(cudaEventRecord(start.get()), "cudaEventRecord(start)");
    for (std::size_t remaining = iterations; remaining > 0;) {
        remaining -= step(static_cast<const Value *>(input), output, remaining);
        check_cuda(cudaGetLastError(), "CUDA kernel launch");
        std::swap(input, output);
    }
    check_cuda(cudaEventRecord(end.get()), "cudaEventRecord(end)");
    check_cuda(cudaEventSynchronize(end.get()), "cudaEventSynchronize");
    float milliseconds = 0;
    check_cuda(cudaEventElapsedTime(&milliseconds, start.get(), end.get()), "cudaEventElapsedTime");
    check_cuda(cudaMemcpy(host.data(), input, host.size() * sizeof(Value), cudaMemcpyDeviceToHost),
               "cudaMemcpy(output)");
    return milliseconds;
}

// A launch with one thread per item of a `columns` x `rows` area, in blocks of `block_columns` x `block.y` items.
// Thread x of a block handles column `blockIdx.x * block_columns + threadIdx.x`, see launch_row() for the row.
// The grid of blocks continues on its z axis when the rows do not fit the y axis.
struct Launch {
    dim3 grid;
    dim3 block;

    Launch(std::size_t columns, std::size_t rows, dim3 block_size, unsigned int block_columns) : block(block_size) {
        constexpr std::size_t axis_limit = 65535;
        constexpr std::size_t index_limit = std::numeric_limits<std::uint32_t>::max();
        const std::size_t blocks_x = (columns - 1) / block_columns + 1;
        const std::size_t blocks_y = (rows - 1) / block.y + 1;
        const std::size_t blocks_z = (blocks_y - 1) / axis_limit + 1;
        // The threads compute their column and row in 32 bits, including those beyond the area.
        if (columns > index_limit - block.x - block_columns || rows > index_limit - axis_limit * block.y ||
            blocks_x > std::numeric_limits<int>::max() || blocks_z > axis_limit) {
            throw std::overflow_error("The grid is too large for a CUDA launch");
        }
        grid = dim3(static_cast<unsigned int>(blocks_x), static_cast<unsigned int>(std::min(blocks_y, axis_limit)),
                    static_cast<unsigned int>(blocks_z));
    }
};

__device__ __forceinline__ std::uint32_t launch_row() {
    return (blockIdx.z * gridDim.y + blockIdx.y) * blockDim.y + threadIdx.y;
}

// The entry of the kernel of a variant in the list, named by the prefix of its layout and the name of the variant.
template <typename Variant>
Implementation variant_implementation(const char *prefix, decltype(Implementation::run) run) {
    return {prefix + std::string(Variant::name), "cuda-events", Variant::rule, run};
}

void add_naive(std::vector<Implementation> &implementations);     // naive.cu
void add_packed(std::vector<Implementation> &implementations);    // packed.cu
void add_warp(std::vector<Implementation> &implementations);      // warp.cu
void add_temporal(std::vector<Implementation> &implementations);  // temporal.cu
void add_tile(std::vector<Implementation> &implementations);      // tile.cu
void add_fujita(std::vector<Implementation> &implementations);    // fujita.cu

}  // namespace stencil
