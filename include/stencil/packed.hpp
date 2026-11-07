#pragma once

#include "stencil/automata.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace stencil {

enum class InputEncoding { moore, von_neumann, compressed_moore, compressed_fire };

STENCIL_HOST_DEVICE constexpr int state_bits(std::uint32_t states) {
    int bits = 0;
    for (auto value = states - 1; value != 0; value >>= 1) ++bits;
    return bits == 0 ? 1 : bits;
}

constexpr Automaton dataset_automaton(std::string_view dataset) {
    if (dataset == "gol" || dataset.starts_with("life")) return Automaton::life;
    if (dataset.starts_with("maze")) return Automaton::maze;
    if (dataset.starts_with("brian")) return Automaton::brian;
    if (dataset.starts_with("fire")) return Automaton::fire;
    if (dataset.starts_with("wire")) return Automaton::wire;
    if (dataset.starts_with("excitable")) return Automaton::excitable;
    if (dataset.starts_with("cyclic")) return Automaton::cyclic;
    throw std::invalid_argument("Unsupported dataset");
}

constexpr InputEncoding dataset_encoding(std::string_view dataset) {
    if (dataset == "gol") return InputEncoding::compressed_moore;
    if (dataset == "fire") return InputEncoding::von_neumann;
    if (dataset == "fire-compressed") return InputEncoding::compressed_fire;
    return dataset.ends_with("-compressed") ? InputEncoding::compressed_moore : InputEncoding::moore;
}

template <typename Word>
struct PackedView {
    const Word *input;
    Word *output;
    std::size_t width;
    std::size_t height;
    std::size_t words_per_row;
};

template <typename Word>
STENCIL_HOST_DEVICE Word tail_mask(std::size_t width) {
    constexpr std::size_t word_bits = sizeof(Word) * 8;
    const auto remainder = width % word_bits;
    return remainder == 0 ? static_cast<Word>(~Word{0}) : static_cast<Word>((Word{1} << remainder) - 1);
}

template <typename Word, Border border>
STENCIL_HOST_DEVICE Word neighbor_word(const PackedView<Word> &view, int plane, std::size_t word_x,
                                       std::size_t row, int delta_x, int delta_y) {
    constexpr std::size_t word_bits = sizeof(Word) * 8;
    auto neighbor_y = static_cast<std::int64_t>(row) + delta_y;
    const auto height = static_cast<std::int64_t>(view.height);
    if constexpr (border == Border::wrap) {
        if (neighbor_y < 0) neighbor_y += height;
        if (neighbor_y >= height) neighbor_y -= height;
    } else if (neighbor_y < 0 || neighbor_y >= height) {
        return 0;
    }
    const std::size_t row_start = (static_cast<std::size_t>(plane) * view.height +
                                   static_cast<std::size_t>(neighbor_y)) * view.words_per_row;
    Word center = view.input[row_start + word_x];
    if (word_x + 1 == view.words_per_row) center &= tail_mask<Word>(view.width);
    if (delta_x == 0) return center;

    Word result;
    if (delta_x < 0) {
        result = center << 1;
        if (word_x > 0) {
            result |= view.input[row_start + word_x - 1] >> (word_bits - 1);
        } else if constexpr (border == Border::wrap) {
            const auto last_bit = (view.width - 1) % word_bits;
            result |= (view.input[row_start + view.words_per_row - 1] >> last_bit) & Word{1};
        }
    } else {
        result = center >> 1;
        if (word_x + 1 < view.words_per_row) {
            result |= view.input[row_start + word_x + 1] << (word_bits - 1);
        } else if constexpr (border == Border::wrap) {
            const auto last_bit = (view.width - 1) % word_bits;
            result |= (view.input[row_start] & Word{1}) << last_bit;
        }
    }
    if (word_x + 1 == view.words_per_row) result &= tail_mask<Word>(view.width);
    return result;
}

template <typename Program, typename Word, InputEncoding encoding, Automaton automaton,
          std::uint32_t states, Border border>
STENCIL_HOST_DEVICE void packed_step_word(const PackedView<Word> &view, std::size_t word_x, std::size_t row) {
    constexpr int bits = state_bits(states);
    constexpr int expected_inputs = encoding == InputEncoding::moore ? 9 * bits
                                  : encoding == InputEncoding::von_neumann ? 5 * bits
                                  : encoding == InputEncoding::compressed_fire ? 4 + bits : 6 + bits;
    static_assert(Program::input_count == expected_inputs);
    static_assert(Program::output_count == bits);
    constexpr int offsets_x[9]{0, -1, 0, 1, -1, 1, -1, 0, 1};
    constexpr int offsets_y[9]{0, -1, -1, -1, 0, 0, 1, 1, 1};
    Word inputs[Program::input_count]{};
    Word outputs[Program::output_count]{};

    if constexpr (encoding == InputEncoding::moore || encoding == InputEncoding::von_neumann) {
        constexpr int fire_positions[5]{0, 2, 4, 5, 7};
        constexpr int cells = encoding == InputEncoding::moore ? 9 : 5;
        for (int cell = 0; cell < cells; ++cell) {
            const int position = encoding == InputEncoding::moore ? cell : fire_positions[cell];
            for (int plane = 0; plane < bits; ++plane) {
                inputs[cell * bits + plane] = neighbor_word<Word, border>(
                    view, plane, word_x, row, offsets_x[position], offsets_y[position]);
            }
        }
    } else {
        Word center[bits];
        Word target[bits];
        const Word all_ones = static_cast<Word>(~Word{0});
        for (int plane = 0; plane < bits; ++plane) {
            center[plane] = neighbor_word<Word, border>(view, plane, word_x, row, 0, 0);
        }
        if constexpr (automaton == Automaton::cyclic) {
            Word at_last = all_ones;
            Word carry = all_ones;
            for (int plane = 0; plane < bits; ++plane) {
                at_last &= ((states - 1) & (std::uint32_t{1} << plane)) ? center[plane] : ~center[plane];
            }
            for (int plane = 0; plane < bits; ++plane) {
                target[plane] = (center[plane] ^ carry) & ~at_last;
                carry &= center[plane];
            }
        } else {
            constexpr std::uint32_t counted = automaton == Automaton::fire || automaton == Automaton::wire ? 2 : 1;
            for (int plane = 0; plane < bits; ++plane) {
                target[plane] = (counted & (std::uint32_t{1} << plane)) ? all_ones : Word{0};
            }
        }
        Word matches[9]{};
        for (int position = 1; position < 9; ++position) {
            Word equal = all_ones;
            for (int plane = 0; plane < bits; ++plane) {
                const Word neighbor = neighbor_word<Word, border>(
                    view, plane, word_x, row, offsets_x[position], offsets_y[position]);
                equal &= ~(neighbor ^ target[plane]);
            }
            matches[position] = equal;
        }
        if constexpr (encoding == InputEncoding::compressed_fire) {
            inputs[0] = matches[4];
            inputs[1] = matches[2] ^ matches[7];
            inputs[2] = matches[2] & matches[7];
            inputs[3] = matches[5];
            for (int plane = 0; plane < bits; ++plane) inputs[4 + plane] = center[plane];
        } else {
            inputs[0] = matches[1] ^ matches[4] ^ matches[6];
            inputs[1] = (matches[1] & matches[4]) | (matches[1] & matches[6]) | (matches[4] & matches[6]);
            inputs[2] = matches[2] ^ matches[7];
            inputs[3] = matches[2] & matches[7];
            inputs[4] = matches[3] ^ matches[5] ^ matches[8];
            inputs[5] = (matches[3] & matches[5]) | (matches[3] & matches[8]) | (matches[5] & matches[8]);
            for (int plane = 0; plane < bits; ++plane) inputs[6 + plane] = center[plane];
        }
    }
    Program::template evaluate<Word>(inputs, outputs);
    for (int plane = 0; plane < bits; ++plane) {
        const auto index = (static_cast<std::size_t>(plane) * view.height + row) * view.words_per_row + word_x;
        view.output[index] = word_x + 1 == view.words_per_row ? outputs[plane] & tail_mask<Word>(view.width)
                                                            : outputs[plane];
    }
}

template <typename Word>
std::vector<Word> pack_grid(const Grid &grid, Rule rule) {
    validate_grid(grid, rule);
    constexpr std::size_t word_bits = sizeof(Word) * 8;
    const std::size_t words_per_row = (grid.width - 1) / word_bits + 1;
    const std::size_t plane_size = words_per_row * grid.height;
    const auto bits = static_cast<std::size_t>(state_bits(rule.states));
    if (plane_size > std::numeric_limits<std::size_t>::max() / bits) {
        throw std::overflow_error("Packed grid is too large");
    }
    std::vector<Word> packed(plane_size * bits, 0);
    for (std::size_t row = 0; row < grid.height; ++row) {
        for (std::size_t column = 0; column < grid.width; ++column) {
            const auto value = grid.cells[row * grid.width + column];
            for (std::size_t plane = 0; plane < bits; ++plane) {
                if ((value >> plane) & 1U) {
                    packed[plane * plane_size + row * words_per_row + column / word_bits] |=
                        Word{1} << (column % word_bits);
                }
            }
        }
    }
    return packed;
}

template <typename Word>
Grid unpack_grid(const std::vector<Word> &packed, std::size_t width, std::size_t height, Rule rule) {
    constexpr std::size_t word_bits = sizeof(Word) * 8;
    const std::size_t words_per_row = (width - 1) / word_bits + 1;
    const std::size_t plane_size = words_per_row * height;
    Grid grid{width, height, std::vector<std::uint32_t>(width * height, 0)};
    for (std::size_t row = 0; row < height; ++row) {
        for (std::size_t column = 0; column < width; ++column) {
            for (int plane = 0; plane < state_bits(rule.states); ++plane) {
                const Word word = packed[static_cast<std::size_t>(plane) * plane_size + row * words_per_row +
                                         column / word_bits];
                grid.cells[row * width + column] |= static_cast<std::uint32_t>((word >> (column % word_bits)) & 1U)
                                                    << plane;
            }
        }
    }
    return grid;
}

template <typename Program, typename Word, InputEncoding encoding, Automaton automaton,
          std::uint32_t states, Border border>
Grid evolve_packed(Grid grid, std::size_t iterations) {
    const Rule rule{automaton, states};
    std::vector<Word> input = pack_grid<Word>(grid, rule);
    std::vector<Word> output(input.size());
    const std::size_t words_per_row = (grid.width - 1) / (sizeof(Word) * 8) + 1;
    for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
        PackedView<Word> view{input.data(), output.data(), grid.width, grid.height, words_per_row};
        for (std::size_t row = 0; row < grid.height; ++row) {
            for (std::size_t word_x = 0; word_x < words_per_row; ++word_x) {
                packed_step_word<Program, Word, encoding, automaton, states, border>(view, word_x, row);
            }
        }
        input.swap(output);
    }
    return unpack_grid(input, grid.width, grid.height, rule);
}

}  // namespace stencil
