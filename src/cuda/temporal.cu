#include "device.cuh"

#include "stencil/temporal.hpp"
#include "stencil/variants.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

// The temporal layout of the bit-plane kernels, see temporal.hpp: several steps per launch. A row of a block is one
// warp and computes one tile.

namespace stencil {
namespace {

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

// 64-bit words measured slower: the stages of their pipeline take twice the registers.
template <typename... Variants>
void add_variants(VariantList<Variants...>, std::vector<Implementation> &implementations) {
    (..., implementations.push_back(
              variant_implementation<Variants>("cuda-temporal32:", run_temporal<Variants, std::uint32_t>)));
}

}  // namespace

void add_temporal(std::vector<Implementation> &implementations) { add_variants(AllVariants{}, implementations); }

}  // namespace stencil
