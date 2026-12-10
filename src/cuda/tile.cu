#include "device.cuh"

#include "stencil/temporal.hpp"
#include "stencil/variants.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

// The tile layout of the bit-plane kernels: several steps per launch, like the temporal layout, with the tile kept
// the other way. It is the kernel cuda_temporal_shuffle of the gol-revisited project (github.com/Erunno/gol-revisited)
// on the grids, borders and programs of this project, to tell what the two kernels differ by from what their
// surroundings do.
//
// A block computes a tile of one word per thread of a warp and `tile_rows` rows. Its warps share the rows: a thread
// keeps `thread_rows` vertically adjacent words in registers and passes over them once per step, where a thread of
// the temporal layout keeps two rows per step and passes over the rows of the tile once. The rows above and below
// those of a thread are its own registers, except above its first and below its last one, which the warps pass to
// each other through shared memory, a store, a load and a barrier per step.
//
// The counts are those of the columns here: a thread counts the cells above and below each cell (`outer`) and these
// with the cell (`all`), and gets the cells of `all` next to its word from the adjacent threads of its warp, both
// bits of the count in one value. The program takes the counts of the left column, the middle one without the cell
// and the right one, which is what the datasets describe. The temporal layout counts along the rows instead and gives
// the program the rows in place of the columns.
//
// cuda-rowtile is the same tile with the counts of the temporal layout, to tell the two differences of the kernels
// apart: it counts along the rows, so the adjacent threads exchange the cells of the row itself and not counts, a
// bit and not two, and a count of a row serves the rows above and below it as well. What the warps pass to each
// other are then the counts of their first and last rows.
//
// As in the temporal layout, the cells at the edges of a tile are wrong after the first step and the wrong ones
// spread by one cell per step, so a tile starts as many rows above the ones that it stores as the launch has steps,
// ends as many rows below, and shares whole words with the tiles on its sides. The words and the rows of the threads
// are those of the temporal layout, see tile_thread() and first_tile_row().

namespace stencil {
namespace {

// The rows of a tile with the ones that it shares, its warps, and the rows of a thread. gol-revisited measured 128
// rows in 8 warps as the best of its configurations on an RTX PRO 6000 Blackwell, with 64-bit words.
constexpr std::uint32_t tile_warps = 8;
constexpr std::uint32_t thread_rows = 16;
constexpr std::uint32_t tile_block_rows = tile_warps * thread_rows;

// The variants with one bit plane and counts that the cells share: Life and Maze with the counts as inputs.
template <typename Variant>
inline constexpr bool supports_tile_layout = shared_counts<Variant> && variant_bits<Variant> == 1;

// The rows that a tile stores in a launch of `steps` steps.
STENCIL_HOST_DEVICE constexpr std::uint32_t stored_tile_rows(std::uint32_t steps) { return tile_block_rows - 2 * steps; }

// What the warps of a block pass to each other, as passed[set][value][warp][thread]: of the first and of the last
// row of every warp, the row (values 0 and 2) or the two bits of its count (values 0, 1 and 2, 3). The two sets take
// turns, so that a step needs one barrier.
template <typename Word>
using PassedRows = Word[4][tile_warps][warp_size];

// The steps of a launch on the words of a thread. `plain` promises that all the cells of the tile are cells of the
// grid and all its words are full, which leaves nothing to check after a step.

template <typename Variant, typename Word, bool plain>
__device__ __forceinline__ void tile_steps(const TemporalView<Word> &view, TileThread<Word> thread,
                                           const bool *inside, Word *words, PassedRows<Word> *passed) {
    constexpr unsigned int all_lanes = 0xffffffffU;
    const std::uint32_t warp = threadIdx.y;
    const std::uint32_t lane = threadIdx.x;
    if constexpr (plain) thread.last_lane = word_bits<Word> - 1;
#pragma unroll 1
    for (std::uint32_t step = 0; step < view.steps; ++step) {
        // The first warp has no row above its rows and the last one none below: these rows are shared ones.
        PassedRows<Word> &rows = passed[step & 1U];
        rows[0][warp][lane] = words[0];
        rows[2][warp][lane] = words[thread_rows - 1];
        __syncthreads();
        const Word above = warp > 0 ? rows[2][warp - 1][lane] : Word{0};
        const Word below = warp + 1 < tile_warps ? rows[0][warp + 1][lane] : Word{0};

        Word computed[thread_rows];
#pragma unroll
        for (std::uint32_t row = 0; row < thread_rows; ++row) {
            const Word top = row == 0 ? above : words[row - 1];
            const Word bottom = row + 1 == thread_rows ? below : words[row + 1];
            const Count<Word> outer = count_lanes(top, bottom);
            const Count<Word> all = count_lanes(top, bottom, words[row]);
            // The last cells of both bits of the count go to the next thread, at the top of a value, and the first
            // cells to the previous one, at its bottom. The first and the last thread of the warp get their own
            // values, see temporal.cu.
            const std::uint32_t last = (last_cells(all.low, thread) & 0x80000000U) |
                                       ((last_cells(all.high, thread) >> 1) & 0x40000000U);
            const std::uint32_t first = (first_cells(all.low) & 1U) | ((first_cells(all.high) & 1U) << 1);
            const std::uint32_t left = __shfl_up_sync(all_lanes, last, 1);
            const std::uint32_t right = __shfl_down_sync(all_lanes, first, 1);
            Word inputs[7];
            inputs[0] = static_cast<Word>(all.low << 1) | static_cast<Word>(left >> 31);
            inputs[1] = static_cast<Word>(all.high << 1) | static_cast<Word>((left >> 30) & 1U);
            inputs[2] = outer.low;
            inputs[3] = outer.high;
            inputs[4] = static_cast<Word>(all.low >> 1) | static_cast<Word>(static_cast<Word>(right & 1U) << thread.last_lane);
            inputs[5] = static_cast<Word>(all.high >> 1) |
                        static_cast<Word>(static_cast<Word>((right >> 1) & 1U) << thread.last_lane);
            inputs[6] = words[row];
            Variant::Program::template evaluate<Word>(inputs, &computed[row]);
            if constexpr (!plain) computed[row] &= inside[row] ? thread.mask : Word{0};
        }
#pragma unroll
        for (std::uint32_t row = 0; row < thread_rows; ++row) words[row] = computed[row];
    }
}

// The same with the counts of the rows, see above. A thread counts its first and its last row before the barrier, for
// the other warps, and the rows in between as it gets to them, so that it holds the counts of three rows at a time.
template <typename Variant, typename Word, bool plain>
__device__ __forceinline__ void row_tile_steps(const TemporalView<Word> &view, TileThread<Word> thread,
                                               const bool *inside, Word *words, PassedRows<Word> *passed) {
    constexpr unsigned int all_lanes = 0xffffffffU;
    const std::uint32_t warp = threadIdx.y;
    const std::uint32_t lane = threadIdx.x;
    if constexpr (plain) thread.last_lane = word_bits<Word> - 1;
    const auto counted = [&](Word cells) {
        Word plane;
        exchanged_tile_planes<Variant>(&cells, &plane);
        const std::uint32_t left = __shfl_up_sync(all_lanes, last_cells(plane, thread), 1);
        const std::uint32_t right = __shfl_down_sync(all_lanes, first_cells(plane), 1);
        return tile_row<Variant>(&cells, &plane, &left, &right, thread);
    };
#pragma unroll 1
    for (std::uint32_t step = 0; step < view.steps; ++step) {
        const TileRow<Variant, Word> first = counted(words[0]);
        const TileRow<Variant, Word> last = counted(words[thread_rows - 1]);
        PassedRows<Word> &rows = passed[step & 1U];
        rows[0][warp][lane] = first.all.low;
        rows[1][warp][lane] = first.all.high;
        rows[2][warp][lane] = last.all.low;
        rows[3][warp][lane] = last.all.high;
        __syncthreads();
        // Of the rows of the other warps, only the counts are there, which is what a row takes of its neighbors.
        TileRow<Variant, Word> above{};
        TileRow<Variant, Word> below{};
        if (warp > 0) above.all = {rows[2][warp - 1][lane], rows[3][warp - 1][lane]};
        if (warp + 1 < tile_warps) below.all = {rows[0][warp + 1][lane], rows[1][warp + 1][lane]};

        Word computed[thread_rows];
        TileRow<Variant, Word> at = first;
#pragma unroll
        for (std::uint32_t row = 0; row < thread_rows; ++row) {
            const TileRow<Variant, Word> next =
                row + 1 == thread_rows ? below : row + 2 == thread_rows ? last : counted(words[row + 1]);
            step_tile_row<Variant>(above, at, next, &computed[row]);
            if constexpr (!plain) computed[row] &= inside[row] ? thread.mask : Word{0};
            above = at;
            at = next;
        }
#pragma unroll
        for (std::uint32_t row = 0; row < thread_rows; ++row) words[row] = computed[row];
    }
}

// The threads of a block of either kernel: `by_rows` selects the counts.
template <typename Variant, typename Word, bool by_rows>
__device__ __forceinline__ void tile_block(const TemporalView<Word> &view, PassedRows<Word> *passed) {
    static_assert(variant_bits<Variant> == 1);

    const std::uint32_t height = view.grid.height;
    const std::uint32_t stored = stored_tile_rows(view.steps);
    const std::uint32_t top = (launch_row() / tile_warps) * stored;
    if (top >= height) return;
    const TileThread<Word> thread = tile_thread(view, blockIdx.x, threadIdx.x);
    // The rows of the thread: row `threadIdx.y * thread_rows` of the tile and the ones below it.
    const std::uint32_t offset = threadIdx.y * thread_rows;
    std::uint32_t row = view.grid.wrap
                            ? static_cast<std::uint32_t>((std::uint64_t{first_tile_row(view, top)} + offset) % height)
                            : first_tile_row(view, top) + offset;
    Word words[thread_rows];
    bool inside[thread_rows];
#pragma unroll
    for (std::uint32_t index = 0; index < thread_rows; ++index) {
        inside[index] = view.grid.wrap || row < height;
        load_tile_row<Variant>(view, thread, row, &words[index]);
        row = next_tile_row(view, row);
    }

    // The same for all the threads of the block, which have to meet at the barriers of one of the two loops.
    const bool plain = !__any_sync(0xffffffffU, thread.mask != static_cast<Word>(~Word{0})) &&
                       (view.grid.wrap || (top >= view.steps && height - top >= tile_block_rows - view.steps));
    if constexpr (by_rows) {
        if (plain) {
            row_tile_steps<Variant, Word, true>(view, thread, inside, words, passed);
        } else {
            row_tile_steps<Variant, Word, false>(view, thread, inside, words, passed);
        }
    } else {
        if (plain) {
            tile_steps<Variant, Word, true>(view, thread, inside, words, passed);
        } else {
            tile_steps<Variant, Word, false>(view, thread, inside, words, passed);
        }
    }

    if (!thread.stores) return;
    const std::uint32_t rows = min(stored, height - top);
#pragma unroll
    for (std::uint32_t index = 0; index < thread_rows; ++index) {
        const std::uint32_t tile_row = offset + index;
        if (tile_row >= view.steps && tile_row - view.steps < rows) {
            store_tile_row<Variant>(view, thread, top + tile_row - view.steps, &words[index]);
        }
    }
}

template <typename Variant, typename Word>
__global__ void __launch_bounds__(warp_size * tile_warps) tile_kernel(TemporalView<Word> view) {
    __shared__ PassedRows<Word> passed[2];
    tile_block<Variant, Word, false>(view, passed);
}

template <typename Variant, typename Word>
__global__ void __launch_bounds__(warp_size * tile_warps) rowtile_kernel(TemporalView<Word> view) {
    __shared__ PassedRows<Word> passed[2];
    tile_block<Variant, Word, true>(view, passed);
}

template <typename Variant, typename Word, bool by_rows>
RunResult run_tile(const Grid &input, Rule, Border border, std::size_t iterations) {
    static_assert(tile_threads == warp_size);
    static_assert(temporal_stages<Variant, Word> * 2 < tile_block_rows);
    PackedGrid<Word> grid = pack_grid<Word>(input, Variant::rule);
    const double milliseconds =
        iterate_on_device(grid.words, iterations, [&](const Word *from, Word *to, std::size_t remaining) {
            const TemporalView<Word> view = temporal_view<Variant>(grid, from, to, border, remaining, tile_block_rows,
                                                                   iterations - remaining);
            // A block per tile: its row of blocks is the tile, and its row of threads the warp.
            const std::size_t tiles = (grid.height - 1) / stored_tile_rows(view.steps) + 1;
            const Launch launch(grid.words_per_row(), tiles * tile_warps, dim3(warp_size, tile_warps),
                                tile_words(view));
            if constexpr (by_rows) {
                rowtile_kernel<Variant, Word><<<launch.grid, launch.block>>>(view);
            } else {
                tile_kernel<Variant, Word><<<launch.grid, launch.block>>>(view);
            }
            return view.steps;
        });
    return {unpack_grid(grid), milliseconds};
}

template <typename Variant>
void add_variant(std::vector<Implementation> &implementations) {
    if constexpr (supports_tile_layout<Variant>) {
        implementations.push_back(
            variant_implementation<Variant>("cuda-tile32:", run_tile<Variant, std::uint32_t, false>));
        implementations.push_back(
            variant_implementation<Variant>("cuda-tile64:", run_tile<Variant, std::uint64_t, false>));
        implementations.push_back(
            variant_implementation<Variant>("cuda-rowtile32:", run_tile<Variant, std::uint32_t, true>));
        implementations.push_back(
            variant_implementation<Variant>("cuda-rowtile64:", run_tile<Variant, std::uint64_t, true>));
    }
}

template <typename... Variants>
void add_variants(VariantList<Variants...>, std::vector<Implementation> &implementations) {
    (..., add_variant<Variants>(implementations));
}

}  // namespace

void add_tile(std::vector<Implementation> &implementations) { add_variants(AllVariants{}, implementations); }

}  // namespace stencil
