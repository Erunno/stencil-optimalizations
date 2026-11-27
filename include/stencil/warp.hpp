#pragma once

#include "stencil/packed.hpp"

#include <cstddef>
#include <cstdint>

// The warp layout of the bit-plane kernels: a thread loads only the words above, at and below its own one, counts
// the matching cells of each column of cells, and gets the counts of the columns across the word boundaries from
// the adjacent threads of its warp instead of loading their words. The pieces are host code as well, so that the
// tests can follow the exchange without a GPU.

namespace stencil {

// The counts must not depend on the cell that asks for them, which rules out Cyclic.
template <typename Variant>
inline constexpr bool supports_warp_layout =
    Variant::encoding == InputEncoding::compressed_moore && Variant::rule.automaton != Automaton::cyclic;

// Loads the words above, at and below word `word` of row `row` as cells[vertical position][plane]. The word may
// also be the one after the row or, as std::uint32_t(-1), the one before it. These are the first and the last word
// of a wrapped row.
template <typename Variant, typename Word>
STENCIL_HOST_DEVICE void load_column(const PackedView<Word> &view, std::uint32_t word, std::uint32_t row,
                                     Word (*cells)[variant_bits<Variant>]) {
    const bool inside = word < view.words_per_row;
    const std::uint32_t wrapped = inside ? word : word + 1 == 0 ? view.words_per_row - 1 : 0;
    const WordStencil<Word> stencil = word_stencil(view, wrapped, row);
    const Word word_mask = inside || view.wrap ? static_cast<Word>(~Word{0}) : Word{0};
    for (int plane = 0; plane < variant_bits<Variant>; ++plane) {
        const Word *words = view.input + static_cast<std::size_t>(plane) * view.plane_words + wrapped;
        for (int position = 0; position < 3; ++position) {
            cells[position][plane] = words[stencil.rows[position]] & stencil.row_masks[position] & word_mask;
        }
    }
}

// The cells in the target state per lane: above and below, and in the whole column.
template <typename Word>
struct ColumnCounts {
    Count<Word> outer;
    Count<Word> all;
};

template <typename Variant, typename Word>
STENCIL_HOST_DEVICE ColumnCounts<Word> column_counts(const Word (*cells)[variant_bits<Variant>]) {
    constexpr int bits = variant_bits<Variant>;
    Word target[bits];
    target_planes<Variant>(cells[1], target);
    const Word above = matching_lanes(cells[0], target, bits);
    const Word below = matching_lanes(cells[2], target, bits);
    return {count_lanes(above, below), count_lanes(above, below, matching_lanes(cells[1], target, bits))};
}

// The inputs of the program for word `word` from the counts of its own columns and of the words on its sides.
template <typename Variant, typename Word>
STENCIL_HOST_DEVICE void exchanged_inputs(const PackedView<Word> &view, std::uint32_t word,
                                          const ColumnCounts<Word> &own, Count<Word> left, Count<Word> right,
                                          const Word *center, Word *inputs) {
    const std::uint32_t left_shift = word == 0 ? view.last_bit : word_bits<Word> - 1;
    const std::uint32_t right_shift = word + 1 == view.words_per_row ? view.last_bit : word_bits<Word> - 1;
    inputs[0] = (own.all.low << 1) | ((left.low >> left_shift) & Word{1});
    inputs[1] = (own.all.high << 1) | ((left.high >> left_shift) & Word{1});
    inputs[2] = own.outer.low;
    inputs[3] = own.outer.high;
    inputs[4] = (own.all.low >> 1) | ((right.low & Word{1}) << right_shift);
    inputs[5] = (own.all.high >> 1) | ((right.high & Word{1}) << right_shift);
    for (int plane = 0; plane < variant_bits<Variant>; ++plane) inputs[6 + plane] = center[plane];
}

}  // namespace stencil
