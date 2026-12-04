#pragma once

#include "stencil/packed.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

// The temporal layout of the bit-plane kernels: a launch advances the grid by several steps. The grid is cut into
// tiles of one word per thread of a warp and many rows. A thread goes through the rows of its word from the top
// to the bottom and passes each one through a pipeline with a stage per step. A stage keeps the two rows that it
// has got last, and when it gets the next one, it computes the middle one of the three and passes it on. So a
// thread holds two rows per step in registers, whatever the height of the tile is, and loads and stores every row
// once. All that a stage needs from the adjacent threads are the cells next to its word, a bit per plane, which the
// threads exchange for every row.
//
// The rows above the tile and the words on its sides are not there, which makes the cells at the edges of the
// tile wrong after the first step, and the wrong ones spread by one cell per step. So a tile starts as many rows
// above itself as there are steps, ends as many rows below, and shares whole words with the tiles on its sides.
// The pieces are host code as well, so that the tests can follow a tile without a GPU.

namespace stencil {

inline constexpr std::uint32_t tile_threads = 32;

// The planes of which the adjacent threads need the cells at the ends of the word. With shared counts, the cells
// in the counted state are all that the neighbors of a row need of it.
template <typename Variant>
inline constexpr int exchanged_planes = shared_counts<Variant> ? 1 : variant_bits<Variant>;

// Whether the launches of all the stages have to start with an even step of the run, so that the compiler knows
// which steps of a launch are odd ones. That takes the choice of the cells by the step out of the stages of
// Traffic. Critters, which selects lanes by the step, measured the same either way (on an RTX 3060 Ti).
template <typename Variant>
inline constexpr bool even_launches = Variant::rule.automaton == Automaton::traffic;

// The stages of the pipeline, which are the most steps of a launch. More of them make fewer launches go over the
// grid, until they take more registers than a thread has: 8 stages are as good as more of them for the rules that
// were measured (on an RTX 3060 Ti), and 160 registers are what the stages of the Cyclic rule with 32 states do
// best with.
template <typename Variant, typename Word>
inline constexpr std::uint32_t temporal_stages = [] {
    // What a stage keeps, see TileRow: two counts of two rows or three copies of the planes of two rows. The
    // cells at the sides of a cell are in two copies of its row and in one of the row above it.
    const int words = shared_counts<Variant> ? 6 + variant_bits<Variant>
                      : (Variant::encoding == InputEncoding::sides ? 4 : 6) * variant_bits<Variant>;
    const int stages = 160 / (words * static_cast<int>(sizeof(Word) / 4));
    return static_cast<std::uint32_t>(stages < 1 ? 1 : stages > 8 ? 8 : stages);
}();

// The rows of a tile, unless there are too few tiles of that height for a device, see fitted_tile_rows().
inline constexpr std::uint32_t temporal_tile_rows = 128;

template <typename Word>
struct TemporalView {
    PackedView<Word> grid;
    std::uint32_t steps;       // the steps that the launch advances the grid by
    std::uint32_t tile_rows;   // the rows of a tile
    std::uint32_t halo_words;  // the words that a tile shares with the next one on either side
    std::uint32_t first_row;   // the row that the first tile of a wrapped grid starts at
};

// A view for a launch of at most `steps` steps, of which the first one is step `first_step` of the run.
template <typename Variant, typename Word>
TemporalView<Word> temporal_view(const PackedGrid<Word> &grid, const Word *input, Word *output, Border border,
                                 std::size_t steps, std::uint32_t tile_rows = temporal_tile_rows,
                                 std::size_t first_step = 0) {
    if (grid.height > (std::uint32_t{1} << 31) || grid.words_per_row() > (std::uint32_t{1} << 30)) {
        throw std::overflow_error("The grid is too large for the temporal layout");
    }
    static_assert(temporal_stages<Variant, Word> <= word_bits<Word>);
    const PackedView<Word> view = packed_view(grid, input, output, border, first_step);
    steps = std::min<std::size_t>(steps, temporal_stages<Variant, Word>);
    // The shared words must hold as many cells as there are steps. The last word of a row may hold fewer, so that
    // a tile takes the word next to it as well.
    return {view, static_cast<std::uint32_t>(steps), tile_rows, view.last_bit + 1 == word_bits<Word> ? 1U : 2U,
            static_cast<std::uint32_t>((grid.height - steps % grid.height) % grid.height)};
}

template <typename Word>
STENCIL_HOST_DEVICE std::uint32_t tile_words(const TemporalView<Word> &view) {
    return tile_threads - 2 * view.halo_words;
}

template <typename Word>
std::uint32_t fitted_tile_rows(const TemporalView<Word> &view, std::uint32_t multiprocessors) {
    const std::size_t columns = (view.grid.words_per_row - 1) / tile_words(view) + 1;
    std::uint32_t rows = temporal_tile_rows;
    while (rows > 16 && columns * ((view.grid.height - 1) / rows + 1) < std::size_t{8} * multiprocessors) rows /= 2;
    return rows;
}

// The word of every row that thread `thread` of the tiles of column `column` holds.
template <typename Word>
struct TileThread {
    std::uint32_t word;
    std::uint32_t last_lane;  // the last used bit of the word
    Word mask;                // the used bits of the word, none for a word beyond a zero border
    bool stores;              // whether the tile computes the word, or another tile does
};

template <typename Word>
STENCIL_HOST_DEVICE TileThread<Word> tile_thread(const TemporalView<Word> &view, std::uint32_t column,
                                                 std::uint32_t thread) {
    const PackedView<Word> &grid = view.grid;
    // Unsigned arithmetic turns the words before the row into ones behind it.
    const std::uint32_t word = column * tile_words(view) + thread - view.halo_words;
    TileThread<Word> result;
    result.word = grid.wrap ? (word + view.halo_words * grid.words_per_row) % grid.words_per_row : word;
    const bool inside = result.word < grid.words_per_row;
    const bool last = result.word + 1 == grid.words_per_row;
    result.last_lane = last ? grid.last_bit : word_bits<Word> - 1;
    result.mask = !inside ? Word{0} : last ? grid.tail_mask : static_cast<Word>(~Word{0});
    result.stores = thread >= view.halo_words && thread < tile_threads - view.halo_words && word < grid.words_per_row;
    return result;
}

// The first row that a tile with the top row `top` loads, and the one after `row`. Beyond a zero border, the rows
// continue with numbers that are not rows of the grid.
template <typename Word>
STENCIL_HOST_DEVICE std::uint32_t first_tile_row(const TemporalView<Word> &view, std::uint32_t top) {
    if (!view.grid.wrap) return top - view.steps;
    const std::uint32_t row = top + view.first_row;
    return row >= view.grid.height ? row - view.grid.height : row;
}

template <typename Word>
STENCIL_HOST_DEVICE std::uint32_t next_tile_row(const TemporalView<Word> &view, std::uint32_t row) {
    return view.grid.wrap && row + 1 == view.grid.height ? 0 : row + 1;
}

template <typename Variant, typename Word>
STENCIL_HOST_DEVICE void load_tile_row(const TemporalView<Word> &view, const TileThread<Word> &thread,
                                       std::uint32_t row, Word *cells) {
    const PackedView<Word> &grid = view.grid;
    const bool inside = row < grid.height && thread.mask != 0;
    const std::size_t offset = static_cast<std::size_t>(row) * grid.words_per_row + thread.word;
    for (int plane = 0; plane < variant_bits<Variant>; ++plane) {
        cells[plane] = inside ? grid.input[static_cast<std::size_t>(plane) * grid.plane_words + offset] : Word{0};
    }
}

template <typename Variant, typename Word>
STENCIL_HOST_DEVICE void store_tile_row(const TemporalView<Word> &view, const TileThread<Word> &thread,
                                        std::uint32_t row, const Word *cells) {
    const PackedView<Word> &grid = view.grid;
    const std::size_t offset = static_cast<std::size_t>(row) * grid.words_per_row + thread.word;
    for (int plane = 0; plane < variant_bits<Variant>; ++plane) {
        grid.output[static_cast<std::size_t>(plane) * grid.plane_words + offset] = cells[plane];
    }
}

template <typename Variant, typename Word>
STENCIL_HOST_DEVICE void exchanged_tile_planes(const Word *cells, Word *planes) {
    constexpr int bits = variant_bits<Variant>;
    if constexpr (shared_counts<Variant>) {
        Word target[bits];
        target_planes<Variant>(cells, target);
        planes[0] = matching_lanes(cells, target, bits);
    } else {
        for (int plane = 0; plane < bits; ++plane) planes[plane] = cells[plane];
    }
}

// What a thread passes to the next and to the previous one: the half of a plane with the last cell at its top,
// and the half with the first cell.
template <typename Word>
STENCIL_HOST_DEVICE std::uint32_t last_cells(Word plane, const TileThread<Word> &thread) {
    return static_cast<std::uint32_t>(static_cast<Word>(plane << (word_bits<Word> - 1 - thread.last_lane)) >>
                                      (word_bits<Word> - 32));
}

template <typename Word>
STENCIL_HOST_DEVICE std::uint32_t first_cells(Word plane) {
    return static_cast<std::uint32_t>(plane);
}

// A row as the stages keep it. With shared counts, these are the counts of the cells on the sides of every cell
// of the row and of these with the cell itself: a row is a neighbor of the rows above and below it, which take the
// latter count, where a kernel that computes one row would count the same cells once for each of the two.
template <typename Variant, typename Word>
struct TileRow {
    Word middle[variant_bits<Variant>];
    Word left[exchanged_planes<Variant>];
    Word right[exchanged_planes<Variant>];
    Count<Word> sides;
    Count<Word> all;
};

// `left` holds the last_cells() of the planes of the previous thread, and `right` the first_cells() of the next.
template <typename Variant, typename Word>
STENCIL_HOST_DEVICE TileRow<Variant, Word> tile_row(const Word *cells, const Word *planes, const std::uint32_t *left,
                                                   const std::uint32_t *right, const TileThread<Word> &thread) {
    TileRow<Variant, Word> row{};
    for (int plane = 0; plane < variant_bits<Variant>; ++plane) row.middle[plane] = cells[plane];
    for (int plane = 0; plane < exchanged_planes<Variant>; ++plane) {
        row.left[plane] = static_cast<Word>(planes[plane] << 1) | static_cast<Word>(left[plane] >> 31);
        row.right[plane] = static_cast<Word>(planes[plane] >> 1) |
                           static_cast<Word>(static_cast<Word>(right[plane] & 1U) << thread.last_lane);
    }
    if constexpr (shared_counts<Variant>) {
        row.sides = count_lanes(row.left[0], row.right[0]);
        row.all = count_lanes(row.left[0], row.right[0], planes[0]);
    }
    return row;
}

// What a tile knows of the rows that it has loaded, for the rules that depend on the parity of a row: whether each
// was an odd one, the last one in the lowest bit. loaded_tile_row() adds a row, and stage_parity() is the parity for
// stage `step`, which does step `step` of the launch and computes the row that was loaded `step + 1` rows before the
// last one. `odd_launch` is whether the first step of the launch is an odd step of the run.
STENCIL_HOST_DEVICE constexpr std::uint32_t loaded_tile_row(std::uint32_t loaded, std::uint32_t row) {
    return (loaded << 1) | (row & 1U);
}

STENCIL_HOST_DEVICE constexpr Parity stage_parity(bool odd_launch, std::uint32_t step, std::uint32_t loaded) {
    return {odd_launch != (step % 2 != 0), false, ((loaded >> (step + 1)) & 1U) != 0};
}

// The next state of the cells of row `at`.
template <typename Variant, typename Word>
STENCIL_HOST_DEVICE void step_tile_row(const TileRow<Variant, Word> &above, const TileRow<Variant, Word> &at,
                                       const TileRow<Variant, Word> &below, Word *outputs, Parity parity = {}) {
    constexpr int bits = variant_bits<Variant>;
    if constexpr (shared_counts<Variant>) {
        // The program takes the counts of three columns of the neighborhood, and gets those of its rows. Both add
        // up to the count that the rule is about.
        Word inputs[6 + bits];
        inputs[0] = above.all.low;
        inputs[1] = above.all.high;
        inputs[2] = at.sides.low;
        inputs[3] = at.sides.high;
        inputs[4] = below.all.low;
        inputs[5] = below.all.high;
        for (int plane = 0; plane < bits; ++plane) inputs[6 + plane] = at.middle[plane];
        Variant::Program::template evaluate<Word>(inputs, outputs);
    } else {
        Word cells[9][bits];
        for (int plane = 0; plane < bits; ++plane) {
            cells[0][plane] = at.middle[plane];
            cells[1][plane] = above.left[plane];
            cells[2][plane] = above.middle[plane];
            cells[3][plane] = above.right[plane];
            cells[4][plane] = at.left[plane];
            cells[5][plane] = at.right[plane];
            cells[6][plane] = below.left[plane];
            cells[7][plane] = below.middle[plane];
            cells[8][plane] = below.right[plane];
        }
        evaluate_cells<Variant>(cells, outputs, parity);
    }
}

// The two rows that a stage has got last.
template <typename Variant, typename Word>
struct TileStage {
    TileRow<Variant, Word> above;
    TileRow<Variant, Word> at;
};

}  // namespace stencil
