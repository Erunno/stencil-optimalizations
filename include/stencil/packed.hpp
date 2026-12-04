#pragma once

#include "stencil/automata.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

// Bit-plane kernels: every word holds one bit of the state of `word_bits` horizontally adjacent cells ("lanes"), and
// a straight-line boolean program computes the next state of all the lanes of a word at once.
//
// A kernel is described by a variant type with these members:
//   Program   the boolean program: input_count, output_count and evaluate<Word>(const Word *inputs, Word *outputs)
//   name      the name of the variant
//   encoding  how the inputs of the program are derived from the neighborhood of a cell
//   rule      the automaton that the program implements

namespace stencil {

// The encodings mirror the dataset families of the solver. A state takes state_bits() inputs, lowest bit first.
// The compressed encodings count the neighbors in the target state of the rule, see target_planes().
enum class InputEncoding {
    moore,             // the nine cells, in the order of next_cell()
    von_neumann,       // the center and the cells above, left, right and below it
    compressed_moore,  // 2-bit counts for the left, the middle and the right column, then the center
    compressed_fire,   // 1-bit left, 2-bit vertical and 1-bit right count, then the center
    sides,             // Fluid: the cells below, above, right and left of the cell
    block,             // Critters: the four cells of the block of the cell, see evaluate_cells()
    line,              // Traffic: whether the step is odd, then the cell that the cars of the step come from, the
                       // cell itself and the cell that they go to
};

STENCIL_HOST_DEVICE constexpr int state_bits(std::uint32_t states) {
    int bits = 0;
    for (auto value = states - 1; value != 0; value >>= 1) ++bits;
    return bits == 0 ? 1 : bits;
}

STENCIL_HOST_DEVICE constexpr int input_count(InputEncoding encoding, int bits) {
    switch (encoding) {
    case InputEncoding::moore: return 9 * bits;
    case InputEncoding::von_neumann: return 5 * bits;
    case InputEncoding::compressed_moore: return 6 + bits;
    case InputEncoding::compressed_fire: return 4 + bits;
    case InputEncoding::sides:
    case InputEncoding::block: return 4 * bits;
    case InputEncoding::line: return 1 + 3 * bits;
    }
    return 0;
}

// A program computes the next state of the cell, or of the four cells of a block, in the order of its inputs.
STENCIL_HOST_DEVICE constexpr int output_count(InputEncoding encoding, int bits) {
    return encoding == InputEncoding::block ? 4 * bits : bits;
}

constexpr Automaton dataset_automaton(std::string_view dataset) {
    if (dataset == "gol" || dataset.starts_with("life")) return Automaton::life;
    if (dataset.starts_with("maze")) return Automaton::maze;
    if (dataset.starts_with("brian")) return Automaton::brian;
    if (dataset.starts_with("fire")) return Automaton::fire;
    if (dataset.starts_with("wire")) return Automaton::wire;
    if (dataset.starts_with("excitable")) return Automaton::excitable;
    if (dataset.starts_with("cyclic")) return Automaton::cyclic;
    if (dataset == "fluid") return Automaton::fluid;
    if (dataset == "critters") return Automaton::critters;
    if (dataset == "traffic") return Automaton::traffic;
    throw std::invalid_argument("Unsupported dataset");
}

constexpr InputEncoding dataset_encoding(std::string_view dataset) {
    if (dataset == "gol") return InputEncoding::compressed_moore;
    if (dataset == "fire") return InputEncoding::von_neumann;
    if (dataset == "fire-compressed") return InputEncoding::compressed_fire;
    if (dataset == "fluid") return InputEncoding::sides;
    if (dataset == "critters") return InputEncoding::block;
    if (dataset == "traffic") return InputEncoding::line;
    return dataset.ends_with("-compressed") ? InputEncoding::compressed_moore : InputEncoding::moore;
}

template <typename Variant>
inline constexpr int variant_bits = state_bits(Variant::rule.states);

template <typename Word>
inline constexpr unsigned word_bits = sizeof(Word) * 8;

// Whether the counts of a compressed encoding are the same for every cell that asks for them, so that kernels can
// share them between the cells. Cyclic counts the neighbors in the state that follows the one of the asking cell.
template <typename Variant>
inline constexpr bool shared_counts =
    Variant::encoding == InputEncoding::compressed_moore && Variant::rule.automaton != Automaton::cyclic;

// The bit planes of a grid: bit `x % word_bits` of word `(plane * height + y) * words_per_row + x / word_bits` is
// bit `plane` of the cell (x, y). The unused bits of the last word of every row are zero, and kernels keep them so.
template <typename Word>
struct PackedGrid {
    std::size_t width;
    std::size_t height;
    Rule rule;
    std::vector<Word> words;

    std::size_t words_per_row() const { return (width - 1) / word_bits<Word> + 1; }
};

template <typename Word>
PackedGrid<Word> pack_grid(const Grid &grid, Rule rule) {
    validate_grid(grid, rule);
    PackedGrid<Word> packed{grid.width, grid.height, rule, {}};
    const std::size_t words_per_row = packed.words_per_row();
    const auto bits = static_cast<std::size_t>(state_bits(rule.states));
    if (words_per_row > std::numeric_limits<std::uint32_t>::max() ||
        grid.height > std::numeric_limits<std::uint32_t>::max() ||
        words_per_row > std::numeric_limits<std::size_t>::max() / grid.height / bits) {
        throw std::overflow_error("Packed grid is too large");
    }
    const std::size_t plane_words = words_per_row * grid.height;
    packed.words.assign(plane_words * bits, 0);
    for (std::size_t plane = 0; plane < bits; ++plane) {
        for (std::size_t row = 0; row < grid.height; ++row) {
            Word *words = packed.words.data() + plane * plane_words + row * words_per_row;
            const std::uint32_t *cells = grid.cells.data() + row * grid.width;
            for (std::size_t column = 0; column < grid.width; ++column) {
                words[column / word_bits<Word>] |= static_cast<Word>((cells[column] >> plane) & 1U)
                                                   << (column % word_bits<Word>);
            }
        }
    }
    return packed;
}

template <typename Word>
Grid unpack_grid(const PackedGrid<Word> &packed) {
    const std::size_t words_per_row = packed.words_per_row();
    const std::size_t plane_words = words_per_row * packed.height;
    const auto bits = static_cast<std::size_t>(state_bits(packed.rule.states));
    Grid grid{packed.width, packed.height, std::vector<std::uint32_t>(packed.width * packed.height, 0)};
    for (std::size_t plane = 0; plane < bits; ++plane) {
        for (std::size_t row = 0; row < packed.height; ++row) {
            const Word *words = packed.words.data() + plane * plane_words + row * words_per_row;
            std::uint32_t *cells = grid.cells.data() + row * packed.width;
            for (std::size_t column = 0; column < packed.width; ++column) {
                cells[column] |= static_cast<std::uint32_t>((words[column / word_bits<Word>] >>
                                                             (column % word_bits<Word>)) & 1U) << plane;
            }
        }
    }
    return grid;
}

// What a kernel needs to know to compute one step from `input` to `output`. Indices of words and rows are 32-bit:
// they are plentiful, and 64-bit arithmetic is what GPUs spend most of a simple kernel on otherwise.
template <typename Word>
struct PackedView {
    const Word *input;
    Word *output;
    std::size_t plane_words;
    std::uint32_t words_per_row;
    std::uint32_t height;
    Word tail_mask;          // the used bits of the last word of a row
    std::uint32_t last_bit;  // the position of the last cell of a row within its word
    bool wrap;
    bool odd_step;           // whether the step is an odd one, see Parity
};

// A view for step `step` of a run.
template <typename Word>
PackedView<Word> packed_view(const PackedGrid<Word> &grid, const Word *input, Word *output, Border border,
                             std::size_t step = 0) {
    const std::uint32_t last_bit = (grid.width - 1) % word_bits<Word>;
    const std::size_t words_per_row = grid.words_per_row();
    return {input, output, words_per_row * grid.height, static_cast<std::uint32_t>(words_per_row),
            static_cast<std::uint32_t>(grid.height),
            static_cast<Word>(static_cast<Word>(~Word{0}) >> (word_bits<Word> - 1 - last_bit)), last_bit,
            border == Border::wrap, step % 2 != 0};
}

// Where the neighbors of the cells of one word are. Rows and words beyond the border are replaced by in-range ones;
// beyond a zero border their mask is zero, so the kernels need neither branches nor out-of-range loads.
template <typename Word>
struct WordStencil {
    std::size_t rows[3];        // the offsets of the rows above, at and below the word within a plane
    Word row_masks[3];          // all ones for a row with cells
    std::uint32_t word;         // the index of the word within its row
    std::uint32_t left;         // the word with the left neighbor of the first lane, at bit `left_shift`
    std::uint32_t right;        // the word with the right neighbor of the last used lane, which is `right_shift`
    std::uint32_t left_shift;
    std::uint32_t right_shift;
    Word left_mask;             // one if there is such a neighbor
    Word right_mask;
    Word output_mask;           // the used bits of the word
    bool odd_row;               // whether the word is in an odd row
};

// `inner` promises that the word is neither the first nor the last one of its row, which makes the stencil of
// consecutive words differ in nothing but the indices.
template <typename Word>
STENCIL_HOST_DEVICE WordStencil<Word> word_stencil(const PackedView<Word> &view, std::uint32_t word,
                                                   std::uint32_t row, bool inner = false) {
    const bool first = !inner && word == 0;
    const bool last = !inner && word + 1 == view.words_per_row;
    const bool top = row == 0;
    const bool bottom = row + 1 == view.height;
    const std::size_t offset = static_cast<std::size_t>(row) * view.words_per_row;
    const Word ones = static_cast<Word>(~Word{0});
    WordStencil<Word> stencil;
    stencil.rows[0] = top ? view.plane_words - view.words_per_row : offset - view.words_per_row;
    stencil.rows[1] = offset;
    stencil.rows[2] = bottom ? 0 : offset + view.words_per_row;
    stencil.row_masks[0] = top && !view.wrap ? Word{0} : ones;
    stencil.row_masks[1] = ones;
    stencil.row_masks[2] = bottom && !view.wrap ? Word{0} : ones;
    stencil.word = word;
    stencil.left = first ? view.words_per_row - 1 : word - 1;
    stencil.right = last ? 0 : word + 1;
    stencil.left_shift = first ? view.last_bit : word_bits<Word> - 1;
    stencil.right_shift = last ? view.last_bit : word_bits<Word> - 1;
    stencil.left_mask = first && !view.wrap ? 0 : 1;
    stencil.right_mask = last && !view.wrap ? 0 : 1;
    stencil.output_mask = last ? view.tail_mask : ones;
    stencil.odd_row = row % 2 != 0;
    return stencil;
}

// A number per lane, as bit planes.
template <typename Word>
struct Count {
    Word low;
    Word high;
};

template <typename Word>
STENCIL_HOST_DEVICE Count<Word> count_lanes(Word first, Word second) {
    return {static_cast<Word>(first ^ second), static_cast<Word>(first & second)};
}

template <typename Word>
STENCIL_HOST_DEVICE Count<Word> count_lanes(Word first, Word second, Word third) {
    const Word pair = first ^ second;
    return {static_cast<Word>(pair ^ third), static_cast<Word>((first & second) | (pair & third))};
}

// The state that a compressed encoding counts among the neighbors: the successor of the center for Cyclic, the
// burning or electron head state for Fire and Wire, and the live or excited state for the other rules.
template <typename Variant, typename Word>
STENCIL_HOST_DEVICE void target_planes(const Word *center, Word *target) {
    constexpr int bits = variant_bits<Variant>;
    const Word ones = static_cast<Word>(~Word{0});
    if constexpr (Variant::rule.automaton == Automaton::cyclic) {
        constexpr std::uint32_t last_state = Variant::rule.states - 1;
        Word at_last = ones;
        for (int plane = 0; plane < bits; ++plane) {
            at_last &= (last_state >> plane) & 1U ? center[plane] : static_cast<Word>(~center[plane]);
        }
        Word carry = ones;
        for (int plane = 0; plane < bits; ++plane) {
            target[plane] = (center[plane] ^ carry) & ~at_last;
            carry &= center[plane];
        }
    } else {
        constexpr std::uint32_t state =
            Variant::rule.automaton == Automaton::fire || Variant::rule.automaton == Automaton::wire ? 2 : 1;
        for (int plane = 0; plane < bits; ++plane) target[plane] = (state >> plane) & 1U ? ones : Word{0};
    }
}

// The lanes in which `cell` is in the `target` state.
template <typename Word>
STENCIL_HOST_DEVICE Word matching_lanes(const Word *cell, const Word *target, int bits) {
    Word match = static_cast<Word>(~Word{0});
    for (int plane = 0; plane < bits; ++plane) match &= ~(cell[plane] ^ target[plane]);
    return match;
}

// The lanes of `first` where `lanes` is set, and those of `second` elsewhere.
template <typename Word>
STENCIL_HOST_DEVICE Word select_lanes(Word lanes, Word first, Word second) {
    return static_cast<Word>((lanes & first) | (~lanes & second));
}

// Runs the program of a variant on the cells of every lane, given in the order of next_cell() as their bit planes.
// `parity` is that of the step, of the row of the cells and of the column of the first lane. A word has an even
// number of lanes, so the first lanes of all words are in even columns.
template <typename Variant, typename Word>
STENCIL_HOST_DEVICE void evaluate_cells(const Word (*cells)[variant_bits<Variant>], Word *outputs,
                                        Parity parity = {}) {
    using Program = typename Variant::Program;
    constexpr int bits = variant_bits<Variant>;
    constexpr InputEncoding encoding = Variant::encoding;
    static_assert(Program::input_count == input_count(encoding, bits));
    static_assert(Program::output_count == output_count(encoding, bits));

    Word inputs[Program::input_count];
    if constexpr (encoding == InputEncoding::block) {
        // The program takes the cells of a block, the top two and then the bottom two, and computes all four.
        // Critters is the same rule for a mirrored block, so every lane passes its block mirrored with its own cell
        // first, then the other cell of its row, the other one of its column and the opposite one, and takes the
        // first output. The compiler drops what only the other outputs need. The choices are made of values and
        // not of positions in `cells`, which would take the cells out of the registers of a GPU.
        static_assert(bits == 1);
        const Word left_lanes = static_cast<Word>(parity.column != parity.step ? 0xaaaaaaaaaaaaaaaaULL
                                                                               : 0x5555555555555555ULL);
        const bool bottom = parity.row != parity.step;
        inputs[0] = cells[0][0];
        inputs[1] = select_lanes(left_lanes, cells[5][0], cells[4][0]);
        inputs[2] = bottom ? cells[2][0] : cells[7][0];
        inputs[3] = select_lanes(left_lanes, bottom ? cells[3][0] : cells[8][0], bottom ? cells[1][0] : cells[6][0]);
        Word next[4];
        Program::template evaluate<Word>(inputs, next);
        outputs[0] = next[0];
        return;
    }
    if constexpr (encoding == InputEncoding::moore) {
        for (int cell = 0; cell < 9; ++cell) {
            for (int plane = 0; plane < bits; ++plane) inputs[cell * bits + plane] = cells[cell][plane];
        }
    } else if constexpr (encoding == InputEncoding::von_neumann) {
        constexpr int positions[5]{0, 2, 4, 5, 7};
        for (int cell = 0; cell < 5; ++cell) {
            for (int plane = 0; plane < bits; ++plane) inputs[cell * bits + plane] = cells[positions[cell]][plane];
        }
    } else if constexpr (encoding == InputEncoding::sides) {
        constexpr int positions[4]{7, 2, 5, 4};
        for (int cell = 0; cell < 4; ++cell) {
            for (int plane = 0; plane < bits; ++plane) inputs[cell * bits + plane] = cells[positions[cell]][plane];
        }
    } else if constexpr (encoding == InputEncoding::line) {
        // The cars of an even step go from the left to the right, and those of an odd step from above to below.
        inputs[0] = parity.step ? static_cast<Word>(~Word{0}) : Word{0};
        for (int plane = 0; plane < bits; ++plane) {
            inputs[1 + plane] = parity.step ? cells[2][plane] : cells[4][plane];
            inputs[1 + bits + plane] = cells[0][plane];
            inputs[1 + 2 * bits + plane] = parity.step ? cells[7][plane] : cells[5][plane];
        }
    } else {
        Word target[bits];
        target_planes<Variant>(cells[0], target);
        Word match[9];
        for (int cell = 1; cell < 9; ++cell) match[cell] = matching_lanes(cells[cell], target, bits);
        const Count<Word> vertical = count_lanes(match[2], match[7]);
        int center_input;
        if constexpr (encoding == InputEncoding::compressed_fire) {
            inputs[0] = match[4];
            inputs[1] = vertical.low;
            inputs[2] = vertical.high;
            inputs[3] = match[5];
            center_input = 4;
        } else {
            const Count<Word> left = count_lanes(match[1], match[4], match[6]);
            const Count<Word> right = count_lanes(match[3], match[5], match[8]);
            inputs[0] = left.low;
            inputs[1] = left.high;
            inputs[2] = vertical.low;
            inputs[3] = vertical.high;
            inputs[4] = right.low;
            inputs[5] = right.high;
            center_input = 6;
        }
        for (int plane = 0; plane < bits; ++plane) inputs[center_input + plane] = cells[0][plane];
    }
    Program::template evaluate<Word>(inputs, outputs);
}

// Computes the next state of the cells of one word.
template <typename Variant, typename Word>
STENCIL_HOST_DEVICE void packed_step_word(const PackedView<Word> &view, const WordStencil<Word> &stencil) {
    constexpr int bits = variant_bits<Variant>;
    Word cells[9][bits];
    constexpr int left_cells[3]{1, 4, 6};
    constexpr int middle_cells[3]{2, 0, 7};
    constexpr int right_cells[3]{3, 5, 8};
    // A loop over many planes left in place would keep the CPU loop over the words from being vectorized.
#if defined(__GNUC__) && !defined(__CUDACC__)
#pragma GCC unroll 16
#endif
    for (int plane = 0; plane < bits; ++plane) {
        const Word *words = view.input + static_cast<std::size_t>(plane) * view.plane_words;
        for (int row = 0; row < 3; ++row) {
            const Word *row_words = words + stencil.rows[row];
            const Word middle = row_words[stencil.word] & stencil.row_masks[row];
            const Word left = (row_words[stencil.left] >> stencil.left_shift) & stencil.left_mask &
                              stencil.row_masks[row];
            const Word right = row_words[stencil.right] & stencil.right_mask & stencil.row_masks[row];
            cells[left_cells[row]][plane] = (middle << 1) | left;
            cells[middle_cells[row]][plane] = middle;
            cells[right_cells[row]][plane] = (middle >> 1) | (right << stencil.right_shift);
        }
    }
    Word outputs[bits];
    evaluate_cells<Variant>(cells, outputs, {view.odd_step, false, stencil.odd_row});
    for (int plane = 0; plane < bits; ++plane) {
        view.output[static_cast<std::size_t>(plane) * view.plane_words + stencil.rows[1] + stencil.word] =
            outputs[plane] & stencil.output_mask;
    }
}

// Advances a packed grid on the CPU. The loop over the inner words of a row is what the compiler has to vectorize,
// which takes the whole kernel inlined into it, however long its program is.
template <typename Variant, typename Word>
[[gnu::flatten]] void evolve_packed(PackedGrid<Word> &grid, Border border, std::size_t iterations) {
    std::vector<Word> next(grid.words.size());
    for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
        const PackedView<Word> view = packed_view(grid, grid.words.data(), next.data(), border, iteration);
        const std::uint32_t last = view.words_per_row - 1;
        for (std::uint32_t row = 0; row < view.height; ++row) {
            packed_step_word<Variant>(view, word_stencil(view, 0, row));
            // The words are computed independently, as the input and the output do not overlap.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC ivdep
#endif
            for (std::uint32_t word = 1; word < last; ++word) {
                packed_step_word<Variant>(view, word_stencil(view, word, row, true));
            }
            if (last > 0) packed_step_word<Variant>(view, word_stencil(view, last, row));
        }
        grid.words.swap(next);
    }
}

}  // namespace stencil
