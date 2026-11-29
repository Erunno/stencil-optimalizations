#include "device.cuh"

#include "stencil/packed.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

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

namespace stencil {
namespace {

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

}  // namespace

void add_fujita(std::vector<Implementation> &implementations) {
    implementations.push_back({"cuda-fujita64", "cuda-events", Rule{Automaton::life, 2}, run_fujita});
}

}  // namespace stencil
