#include "stencil/implementation.hpp"
#include "stencil/temporal.hpp"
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
    const double milliseconds =
        iterate_on_device(grid.cells, iterations, [&](const auto *from, auto *to, std::size_t) {
            naive_kernel<<<launch.grid, launch.block>>>(from, to, static_cast<std::uint32_t>(grid.width),
                                                        static_cast<std::uint32_t>(grid.height), rule,
                                                        border == Border::wrap);
            return 1;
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
    const double milliseconds =
        iterate_on_device(grid.words, iterations, [&](const Word *from, Word *to, std::size_t) {
            const PackedView<Word> view = packed_view(grid, from, to, border);
            if constexpr (layout == Layout::warp) {
                warp_kernel<Variant, Word><<<launch.grid, launch.block>>>(view);
            } else {
                packed_kernel<Variant, Word><<<launch.grid, launch.block>>>(view);
            }
            return 1;
        });
    return {unpack_grid(grid), milliseconds};
}

// The temporal layout, see temporal.hpp. A row of a block is one warp and computes one tile.

// Passes the rows of a tile with the top row `top` and `rows` rows through the stages. `full` promises that the
// launch does as many steps as there are stages, and `plain` that all the cells of the tile are cells of the grid
// and all its words are full, which leaves nothing to check in the stages.
template <typename Variant, typename Word, bool full, bool plain>
__device__ __forceinline__ void temporal_tile(const TemporalView<Word> &view, TileThread<Word> thread,
                                              std::uint32_t top, std::uint32_t rows) {
    constexpr std::uint32_t stage_count = temporal_stages<Variant, Word>;
    constexpr int bits = variant_bits<Variant>;
    constexpr int exchanged = exchanged_planes<Variant>;
    constexpr unsigned int all_lanes = 0xffffffffU;
    const std::uint32_t steps = full ? stage_count : view.steps;
    if constexpr (plain) thread.last_lane = word_bits<Word> - 1;

    TileStage<Variant, Word> stages[stage_count]{};
    std::uint32_t row = first_tile_row(view, top);
    Word ahead[bits];
    load_tile_row<Variant>(view, thread, row, ahead);
    const std::uint32_t loaded = rows + 2 * steps;
#pragma unroll 1
    for (std::uint32_t index = 0; index < loaded; ++index) {
        // The next row is loaded while this one goes through the stages.
        Word cells[bits];
        for (int plane = 0; plane < bits; ++plane) cells[plane] = ahead[plane];
        row = next_tile_row(view, row);
        if (index + 1 < loaded) load_tile_row<Variant>(view, thread, row, ahead);
#pragma unroll
        for (std::uint32_t step = 0; step < stage_count; ++step) {
            if (step >= steps) break;
            Word planes[exchanged];
            exchanged_tile_planes<Variant>(cells, planes);
            std::uint32_t left[exchanged];
            std::uint32_t right[exchanged];
            // The first and the last thread of the warp get their own values. These are the right ones in a grid
            // of one word per row, which all the threads hold then, and what the shared words are for otherwise.
            for (int plane = 0; plane < exchanged; ++plane) {
                left[plane] = __shfl_up_sync(all_lanes, last_cells(planes[plane], thread), 1);
                right[plane] = __shfl_down_sync(all_lanes, first_cells(planes[plane]), 1);
            }
            const TileRow<Variant, Word> below = tile_row<Variant>(cells, planes, left, right, thread);
            // The stage has got row `top - steps + index - step` and computes the one before it.
            step_tile_row<Variant>(stages[step].above, stages[step].at, below, cells);
            if constexpr (!plain) {
                const bool inside = view.grid.wrap || top - steps + index - step - 1 < view.grid.height;
                for (int plane = 0; plane < bits; ++plane) cells[plane] &= inside ? thread.mask : Word{0};
            }
            stages[step].above = stages[step].at;
            stages[step].at = below;
        }
        if (index >= 2 * steps && thread.stores) {
            store_tile_row<Variant>(view, thread, top + index - 2 * steps, cells);
        }
    }
}

template <typename Variant, typename Word>
__global__ void temporal_kernel(TemporalView<Word> view) {
    const std::uint32_t height = view.grid.height;
    const std::uint32_t top = launch_row() * temporal_tile_rows;
    if (top >= height) return;
    const std::uint32_t rows = min(temporal_tile_rows, height - top);
    const TileThread<Word> thread = tile_thread(view, blockIdx.x, threadIdx.x);
    const bool plain = !__any_sync(0xffffffffU, thread.mask != static_cast<Word>(~Word{0})) &&
                       (view.grid.wrap || (top >= view.steps && height - top - rows >= view.steps));
    if (view.steps == temporal_stages<Variant, Word>) {
        if (plain) {
            temporal_tile<Variant, Word, true, true>(view, thread, top, rows);
        } else {
            temporal_tile<Variant, Word, true, false>(view, thread, top, rows);
        }
    } else {
        temporal_tile<Variant, Word, false, false>(view, thread, top, rows);
    }
}

template <typename Variant, typename Word>
RunResult run_temporal(const Grid &input, Rule, Border border, std::size_t iterations) {
    static_assert(tile_threads == warp_size);
    PackedGrid<Word> grid = pack_grid<Word>(input, Variant::rule);
    const double milliseconds =
        iterate_on_device(grid.words, iterations, [&](const Word *from, Word *to, std::size_t remaining) {
            const TemporalView<Word> view = temporal_view<Variant>(grid, from, to, border, remaining);
            const Launch launch(grid.words_per_row(), (grid.height - 1) / temporal_tile_rows + 1,
                                dim3(warp_size, 4), tile_words(view));
            temporal_kernel<Variant, Word><<<launch.grid, launch.block>>>(view);
            return view.steps;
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
    add("cuda-temporal32:", run_temporal<Variant, std::uint32_t>);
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
