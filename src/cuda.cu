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

// The multi-step Life kernel of Fujita, Nakano and Ito ("Fast Simulation of Conway's Game of Life Using Bitwise
// Parallel Bulk Computation on a GPU"), as a reference: their Algorithm DOUBLE-WORD on registers with warp shuffles,
// in the configuration that their paper reports as the fastest one. A warp computes a tile of 64 x 64 cells, of
// which a thread holds two rows as two 64-bit words. In every step, a thread gets the rows above and below its own
// from the adjacent threads and computes both its rows at once. The cells next to the edges of a tile are wrong
// after the first step, and after 8 steps, the 48 x 48 cells in its middle are still right, so that is how far
// apart the tiles are.
//
// The paper does not say how tiles write cells that are parts of words. Here a block is four tiles next to each
// other, whose 192 cells of a row are three words that its threads put together in shared memory.
constexpr std::uint32_t fujita_steps = 8;
constexpr std::uint32_t fujita_cells = 64 - 2 * fujita_steps;  // the rows and columns that a tile computes
constexpr std::uint32_t fujita_tiles = 4;                      // of a block
constexpr std::uint32_t fujita_words = fujita_tiles * fujita_cells / 64;

struct FujitaView {
    PackedView<std::uint64_t> grid;
    std::int64_t width;
    std::uint32_t steps;
};

// The 64 cells of row `row` from cell `first` on, which may be before the row or reach behind it.
__device__ std::uint64_t fujita_load(const FujitaView &view, std::int64_t row, std::int64_t first) {
    const PackedView<std::uint64_t> &grid = view.grid;
    if (row < 0 || row >= grid.height) {
        if (!grid.wrap) return 0;
        row %= grid.height;
        if (row < 0) row += grid.height;
    }
    const std::uint64_t *words = grid.input + static_cast<std::size_t>(row) * grid.words_per_row;
    if (first >= 0 && first + 64 <= view.width) {
        const std::uint64_t *word = words + first / 64;
        const unsigned int offset = first % 64;
        return offset == 0 ? word[0] : (word[0] >> offset) | (word[1] << (64 - offset));
    }
    std::uint64_t cells = 0;
    for (unsigned int loaded = 0; loaded < 64;) {
        std::int64_t cell = first + loaded;
        if (grid.wrap) {
            cell %= view.width;
            if (cell < 0) cell += view.width;
        } else if (cell >= view.width) {
            break;
        } else if (cell < 0) {
            loaded += static_cast<unsigned int>(min(-cell, std::int64_t{64} - loaded));
            continue;
        }
        const unsigned int offset = cell % 64;
        const auto count =
            static_cast<unsigned int>(min(std::int64_t{64} - max(offset, loaded), view.width - cell));
        const std::uint64_t mask = count == 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << count) - 1;
        cells |= ((words[cell / 64] >> offset) & mask) << loaded;
        loaded += count;
    }
    return cells;
}

// A number per lane, as bit planes: the sum of two cells has two bits, and the sum of two such sums has three.
struct FujitaSum {
    std::uint64_t bit0;
    std::uint64_t bit1;
    std::uint64_t bit2;
};

__device__ __forceinline__ FujitaSum fujita_add(std::uint64_t first, std::uint64_t second) {
    return {first ^ second, first & second, 0};
}

__device__ __forceinline__ FujitaSum fujita_add(FujitaSum first, FujitaSum second) {
    return {first.bit0 ^ second.bit0, first.bit1 ^ second.bit1 ^ (first.bit0 & second.bit0), first.bit1 & second.bit1};
}

// The next state of the cells `center`, of whose neighbors `first` and `second` count four each.
__device__ __forceinline__ std::uint64_t fujita_next(std::uint64_t center, FujitaSum first, FujitaSum second) {
    const std::uint64_t ones = first.bit0 ^ second.bit0;
    const std::uint64_t carry = first.bit0 & second.bit0;
    const std::uint64_t twos = first.bit1 ^ second.bit1;
    const std::uint64_t four_or_more = first.bit2 | second.bit2 | (first.bit1 & second.bit1) | (carry & twos);
    const std::uint64_t two_or_three = ~four_or_more & (carry ^ twos);
    return (center & ~ones & two_or_three) | (ones & two_or_three);
}

__global__ void fujita_kernel(FujitaView view) {
    constexpr unsigned int all_lanes = 0xffffffffU;
    const PackedView<std::uint64_t> &grid = view.grid;
    const std::uint32_t tile = threadIdx.x / warp_size;
    const std::uint32_t lane = threadIdx.x % warp_size;
    // The cells of the two rows of the thread, from the left column and the top row of its tile on.
    const std::int64_t first = (std::int64_t{blockIdx.x} * fujita_tiles + tile) * fujita_cells - fujita_steps;
    const std::int64_t row = std::int64_t{launch_row()} * fujita_cells - fujita_steps + 2 * lane;
    std::uint64_t upper = fujita_load(view, row, first);
    std::uint64_t lower = fujita_load(view, row + 1, first);
    // The cells beyond a zero border stay dead.
    std::uint64_t upper_mask = ~std::uint64_t{0};
    std::uint64_t lower_mask = ~std::uint64_t{0};
    if (!grid.wrap) {
        const std::int64_t begin = max(-first, std::int64_t{0});
        const std::int64_t end = min(view.width - first, std::int64_t{64});
        const std::uint64_t columns =
            begin >= end ? 0 : (~std::uint64_t{0} << begin) & (~std::uint64_t{0} >> (64 - end));
        upper_mask = row >= 0 && row < grid.height ? columns : 0;
        lower_mask = row + 1 >= 0 && row + 1 < grid.height ? columns : 0;
    }

    for (std::uint32_t step = 0; step < view.steps; ++step) {
        // The names of the paper: K and L are the rows of the thread, and A to J the neighbors of their cells.
        const std::uint64_t above = __shfl_up_sync(all_lanes, lower, 1);
        const std::uint64_t below = __shfl_down_sync(all_lanes, upper, 1);
        const std::uint64_t A = above << 1, B = above, C = above >> 1;
        const std::uint64_t J = upper << 1, K = upper, D = upper >> 1;
        const std::uint64_t I = lower << 1, L = lower, E = lower >> 1;
        const std::uint64_t H = below << 1, G = below, F = below >> 1;
        // The cells on the sides of both rows are neighbors of both.
        const FujitaSum sides = fujita_add(fujita_add(D, E), fujita_add(I, J));
        upper = fujita_next(K, fujita_add(fujita_add(A, B), fujita_add(C, L)), sides) & upper_mask;
        lower = fujita_next(L, fujita_add(fujita_add(F, G), fujita_add(H, K)), sides) & lower_mask;
    }

    // The cells that the tiles of the block have computed, by row and tile.
    __shared__ std::uint64_t computed[fujita_cells][fujita_tiles];
    const std::uint32_t local = 2 * lane - fujita_steps;
    const bool computes = lane >= fujita_steps / 2 && lane < warp_size - fujita_steps / 2;
    if (computes) {
        const std::uint64_t cells = (std::uint64_t{1} << fujita_cells) - 1;
        computed[local][tile] = (upper >> fujita_steps) & cells;
        computed[local + 1][tile] = (lower >> fujita_steps) & cells;
    }
    __syncthreads();
    // The threads of the first tiles store a word each: the rest of the cells of a tile after the previous
    // word, and as many of the next tile as fit.
    const std::uint32_t word = blockIdx.x * fujita_words + tile;
    if (!computes || tile >= fujita_words || word >= grid.words_per_row) return;
    const unsigned int stored = tile * (64 - fujita_cells);
    for (std::uint32_t index = local; index < local + 2; ++index) {
        const std::uint32_t output_row = launch_row() * fujita_cells + index;
        if (output_row >= grid.height) return;
        const std::uint64_t cells =
            (computed[index][tile] >> stored) | (computed[index][tile + 1] << (fujita_cells - stored));
        grid.output[static_cast<std::size_t>(output_row) * grid.words_per_row + word] =
            word + 1 == grid.words_per_row ? cells & grid.tail_mask : cells;
    }
}

RunResult run_fujita(const Grid &input, Rule rule, Border border, std::size_t iterations) {
    PackedGrid<std::uint64_t> grid = pack_grid<std::uint64_t>(input, rule);
    if (grid.height > (std::uint32_t{1} << 31) || grid.words_per_row() > (std::uint32_t{1} << 26)) {
        throw std::overflow_error("The grid is too large for the kernel of Fujita et al.");
    }
    const Launch launch(grid.words_per_row(), (grid.height - 1) / fujita_cells + 1,
                        dim3(fujita_tiles * warp_size, 1), fujita_words);
    const double milliseconds = iterate_on_device(
        grid.words, iterations, [&](const std::uint64_t *from, std::uint64_t *to, std::size_t remaining) {
            const FujitaView view{packed_view(grid, from, to, border), static_cast<std::int64_t>(grid.width),
                                  static_cast<std::uint32_t>(std::min<std::size_t>(remaining, fujita_steps))};
            fujita_kernel<<<launch.grid, launch.block>>>(view);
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
    implementations.push_back({"cuda-fujita64", "cuda-events", Rule{Automaton::life, 2}, run_fujita});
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
