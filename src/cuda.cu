#include "stencil/implementation.hpp"
#include "stencil/variants.hpp"
#include "stencil/warp.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace stencil {
namespace {

void check_cuda(cudaError_t status, const char *operation) {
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

// Uploads `host`, runs `step(input, output)` for every iteration with the buffers swapped in between, and
// downloads the result back into `host`. Returns the time of the steps in milliseconds.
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
    for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
        step(static_cast<const Value *>(input), output);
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

__global__ void naive_kernel(const std::uint32_t *input, std::uint32_t *output, std::uint32_t width,
                             std::uint32_t height, Rule rule, bool wrap) {
    const std::uint32_t column = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t row = launch_row();
    if (column >= width || row >= height) return;
    constexpr int offsets_x[9]{0, -1, 0, 1, -1, 1, -1, 0, 1};
    constexpr int offsets_y[9]{0, -1, -1, -1, 0, 0, 1, 1, 1};
    std::uint32_t neighbors[9]{};
    for (int position = 0; position < 9; ++position) {
        // Unsigned arithmetic turns the positions before the first row or column into ones behind the last.
        std::uint32_t neighbor_x = column + static_cast<std::uint32_t>(offsets_x[position]);
        std::uint32_t neighbor_y = row + static_cast<std::uint32_t>(offsets_y[position]);
        if (wrap) {
            if (neighbor_x >= width) neighbor_x = offsets_x[position] < 0 ? width - 1 : 0;
            if (neighbor_y >= height) neighbor_y = offsets_y[position] < 0 ? height - 1 : 0;
        }
        if (neighbor_x < width && neighbor_y < height) {
            neighbors[position] = input[static_cast<std::size_t>(neighbor_y) * width + neighbor_x];
        }
    }
    output[static_cast<std::size_t>(row) * width + column] = next_cell(rule, neighbors);
}

RunResult run_naive(const Grid &input, Rule rule, Border border, std::size_t iterations) {
    validate_grid(input, rule);
    Grid grid = input;
    const Launch launch(grid.width, grid.height, dim3(32, 8), 32);
    const double milliseconds = iterate_on_device(grid.cells, iterations, [&](const auto *from, auto *to) {
        naive_kernel<<<launch.grid, launch.block>>>(from, to, static_cast<std::uint32_t>(grid.width),
                                                    static_cast<std::uint32_t>(grid.height), rule,
                                                    border == Border::wrap);
    });
    return {std::move(grid), milliseconds};
}

template <typename Variant, typename Word>
__global__ void packed_kernel(PackedView<Word> view) {
    const std::uint32_t word = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t row = launch_row();
    if (word >= view.words_per_row || row >= view.height) return;
    packed_step_word<Variant>(view, word_stencil(view, word, row));
}

// The warp layout, see warp.hpp. A row of a block is one warp; its first and last thread only supply the counts of
// the words next to the 30 words that the warp computes.
constexpr unsigned int warp_size = 32;
constexpr unsigned int warp_words = warp_size - 2;

template <typename Variant, typename Word>
__global__ void warp_kernel(PackedView<Word> view) {
    constexpr int bits = variant_bits<Variant>;
    constexpr unsigned int all_lanes = 0xffffffffU;
    const std::uint32_t row = launch_row();
    if (row >= view.height) return;
    // The first thread of a row is at the word before the row, which the unsigned index wraps around to.
    const std::uint32_t word = blockIdx.x * warp_words + threadIdx.x - 1;
    Word cells[3][bits];
    load_column<Variant>(view, word, row, cells);
    const ColumnCounts<Word> own = column_counts<Variant>(cells);
    const Count<Word> left{__shfl_up_sync(all_lanes, own.all.low, 1), __shfl_up_sync(all_lanes, own.all.high, 1)};
    const Count<Word> right{__shfl_down_sync(all_lanes, own.all.low, 1),
                            __shfl_down_sync(all_lanes, own.all.high, 1)};
    if (threadIdx.x == 0 || threadIdx.x == warp_size - 1 || word >= view.words_per_row) return;
    Word inputs[6 + bits];
    Word outputs[bits];
    exchanged_inputs<Variant>(view, word, own, left, right, cells[1], inputs);
    Variant::Program::template evaluate<Word>(inputs, outputs);
    const Word mask = word + 1 == view.words_per_row ? view.tail_mask : static_cast<Word>(~Word{0});
    Word *output = view.output + static_cast<std::size_t>(row) * view.words_per_row + word;
    for (int plane = 0; plane < bits; ++plane) output[plane * view.plane_words] = outputs[plane] & mask;
}

enum class Layout { packed, warp };

template <typename Variant, typename Word, Layout layout>
RunResult run_variant(const Grid &input, Rule, Border border, std::size_t iterations) {
    PackedGrid<Word> grid = pack_grid<Word>(input, Variant::rule);
    const Launch launch = layout == Layout::warp
                              ? Launch(grid.words_per_row(), grid.height, dim3(warp_size, 8), warp_words)
                              : Launch(grid.words_per_row(), grid.height, dim3(64, 4), 64);
    const double milliseconds = iterate_on_device(grid.words, iterations, [&](const Word *from, Word *to) {
        const PackedView<Word> view = packed_view(grid, from, to, border);
        if constexpr (layout == Layout::warp) {
            warp_kernel<Variant, Word><<<launch.grid, launch.block>>>(view);
        } else {
            packed_kernel<Variant, Word><<<launch.grid, launch.block>>>(view);
        }
    });
    return {unpack_grid(grid), milliseconds};
}

template <typename Variant>
void add_variant(std::vector<Implementation> &implementations) {
    const auto add = [&](const char *prefix, auto run) {
        implementations.push_back({prefix + std::string(Variant::name), "cuda-events", Variant::rule, run});
    };
    add("cuda-packed32:", run_variant<Variant, std::uint32_t, Layout::packed>);
    add("cuda-packed64:", run_variant<Variant, std::uint64_t, Layout::packed>);
    if constexpr (supports_warp_layout<Variant>) {
        add("cuda-warp32:", run_variant<Variant, std::uint32_t, Layout::warp>);
        add("cuda-warp64:", run_variant<Variant, std::uint64_t, Layout::warp>);
    }
}

template <typename... Variants>
void add_variants(VariantList<Variants...>, std::vector<Implementation> &implementations) {
    (..., add_variant<Variants>(implementations));
}

}  // namespace

std::vector<Implementation> cuda_implementations() {
    std::vector<Implementation> implementations{{"cuda-naive", "cuda-events", std::nullopt, run_naive}};
    add_variants(AllVariants{}, implementations);
    return implementations;
}

std::string cuda_device_name() {
    int device = 0;
    check_cuda(cudaGetDevice(&device), "cudaGetDevice");
    cudaDeviceProp properties{};
    check_cuda(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
    int runtime_version = 0;
    check_cuda(cudaRuntimeGetVersion(&runtime_version), "cudaRuntimeGetVersion");
    return std::string(properties.name) + " (sm_" + std::to_string(properties.major) +
           std::to_string(properties.minor) + ", CUDA runtime " + std::to_string(runtime_version) + ", toolkit " +
           std::to_string(CUDART_VERSION) + ")";
}

}  // namespace stencil
