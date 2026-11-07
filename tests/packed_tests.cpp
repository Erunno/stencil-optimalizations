#include "stencil/packed.hpp"
#include "stencil/gol_warp.hpp"
#include "variants.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {

template <stencil::InputEncoding encoding, stencil::Automaton automaton, std::uint32_t states>
struct AdapterOracle {
    static constexpr int bits = stencil::state_bits(states);
    static constexpr int input_count = encoding == stencil::InputEncoding::moore ? 9 * bits
                                     : encoding == stencil::InputEncoding::von_neumann ? 5 * bits
                                     : encoding == stencil::InputEncoding::compressed_fire ? 4 + bits : 6 + bits;
    static constexpr int output_count = bits;

    template <typename Word>
    static void evaluate(const Word *inputs, Word *outputs) {
        for (int plane = 0; plane < bits; ++plane) outputs[plane] = 0;
        for (std::size_t lane = 0; lane < sizeof(Word) * 8; ++lane) {
            const auto bit = [&](int index) { return static_cast<std::uint32_t>((inputs[index] >> lane) & 1U); };
            const auto value = [&](int start, int count) {
                std::uint32_t result = 0;
                for (int plane = 0; plane < count; ++plane) result |= bit(start + plane) << plane;
                return result;
            };
            std::uint32_t cells[9]{};
            if constexpr (encoding == stencil::InputEncoding::moore || encoding == stencil::InputEncoding::von_neumann) {
                constexpr int fire_positions[5]{0, 2, 4, 5, 7};
                constexpr int count = encoding == stencil::InputEncoding::moore ? 9 : 5;
                for (int cell = 0; cell < count; ++cell) {
                    const int position = encoding == stencil::InputEncoding::moore ? cell : fire_positions[cell];
                    cells[position] = value(cell * bits, bits);
                }
            } else {
                constexpr int center_offset = encoding == stencil::InputEncoding::compressed_fire ? 4 : 6;
                cells[0] = value(center_offset, bits);
                const std::uint32_t target = automaton == stencil::Automaton::cyclic
                                                 ? (cells[0] == states - 1 ? 0 : cells[0] + 1)
                                                 : (automaton == stencil::Automaton::fire ||
                                                    automaton == stencil::Automaton::wire) ? 2 : 1;
                const std::uint32_t other = target == 0 ? 1 : 0;
                for (int position = 1; position < 9; ++position) cells[position] = other;
                if constexpr (encoding == stencil::InputEncoding::compressed_fire) {
                    if (bit(0)) cells[4] = target;
                    const auto vertical = value(1, 2);
                    if (vertical > 0) cells[2] = target;
                    if (vertical > 1) cells[7] = target;
                    if (bit(3)) cells[5] = target;
                } else {
                    constexpr int left[3]{1, 4, 6};
                    constexpr int middle[2]{2, 7};
                    constexpr int right[3]{3, 5, 8};
                    const auto left_count = value(0, 2);
                    const auto middle_count = value(2, 2);
                    const auto right_count = value(4, 2);
                    for (int index = 0; index < 3; ++index) {
                        if (static_cast<std::uint32_t>(index) < left_count) cells[left[index]] = target;
                        if (index < 2 && static_cast<std::uint32_t>(index) < middle_count) cells[middle[index]] = target;
                        if (static_cast<std::uint32_t>(index) < right_count) cells[right[index]] = target;
                    }
                }
            }
            const auto result = stencil::next_cell({automaton, states}, cells);
            for (int plane = 0; plane < bits; ++plane) {
                outputs[plane] |= static_cast<Word>((result >> plane) & 1U) << lane;
            }
        }
    }
};

template <typename Program, typename Word, stencil::InputEncoding encoding, stencil::Automaton automaton,
          std::uint32_t states, stencil::Border border>
void check_generated() {
    std::mt19937 random(137);
    const stencil::Rule rule{automaton, states};
    constexpr std::array<std::size_t, 9> widths{1, 2, 3, 31, 32, 33, 63, 64, 65};
    constexpr std::array<std::size_t, 3> heights{1, 2, 5};
    constexpr std::array<std::size_t, 4> iterations{0, 1, 2, 5};
    for (const auto width : widths) {
        for (const auto height : heights) {
            stencil::Grid grid{width, height, std::vector<std::uint32_t>(width * height)};
            for (auto &cell : grid.cells) cell = random() % states;
            for (const auto count : iterations) {
                const auto expected = stencil::evolve_reference(grid, rule, border, count);
                const auto actual = stencil::evolve_packed<Program, Word, encoding, automaton, states, border>(grid, count);
                if (actual.cells != expected.cells) {
                    throw std::runtime_error("Packed output mismatch at width " + std::to_string(width) +
                                             ", height " + std::to_string(height) +
                                             ", iterations " + std::to_string(count));
                }
            }
        }
    }
}

template <typename Word, stencil::Border border>
void check_warp_inputs() {
    constexpr std::size_t word_bits = sizeof(Word) * 8;
    constexpr std::array<std::size_t, 12> widths{1, 2, 31, 32, 33, 63, 64, 65, 959, 960, 961, 1921};
    std::mt19937 random(419);
    for (const auto width : widths) {
        for (const auto height : {std::size_t{1}, std::size_t{3}}) {
            stencil::Grid grid{width, height, std::vector<std::uint32_t>(width * height)};
            for (auto &cell : grid.cells) cell = random() % 2;
            const stencil::Rule rule{stencil::Automaton::life, 2};
            auto input = stencil::pack_grid<Word>(grid, rule);
            std::vector<Word> output(input.size());
            const auto words = (width - 1) / word_bits + 1;
            for (std::size_t iteration = 1; iteration <= 3; ++iteration) {
                const auto load = [&](std::int64_t column, std::int64_t row) -> Word {
                    const auto columns = static_cast<std::int64_t>(words);
                    const auto rows = static_cast<std::int64_t>(height);
                    if constexpr (border == stencil::Border::wrap) {
                        column = (column % columns + columns) % columns;
                        row = (row % rows + rows) % rows;
                    } else if (column < 0 || column >= columns || row < 0 || row >= rows) {
                        return 0;
                    }
                    Word value = input[static_cast<std::size_t>(row) * words + static_cast<std::size_t>(column)];
                    if (static_cast<std::size_t>(column) + 1 == words) value &= stencil::tail_mask<Word>(width);
                    return value;
                };
                for (std::size_t row = 0; row < height; ++row) {
                    for (std::size_t column = 0; column < words; ++column) {
                        const auto signed_column = static_cast<std::int64_t>(column);
                        const auto signed_row = static_cast<std::int64_t>(row);
                        const Word top = load(signed_column, signed_row - 1);
                        const Word center = load(signed_column, signed_row);
                        const Word bottom = load(signed_column, signed_row + 1);
                        const auto column_count = [&](std::int64_t neighbor_column, Word &low, Word &high) {
                            const Word neighbor_top = load(neighbor_column, signed_row - 1);
                            const Word neighbor_center = load(neighbor_column, signed_row);
                            const Word neighbor_bottom = load(neighbor_column, signed_row + 1);
                            const Word vertical = neighbor_top ^ neighbor_bottom;
                            low = vertical ^ neighbor_center;
                            high = (neighbor_top & neighbor_bottom) | (vertical & neighbor_center);
                        };
                        Word left_low, left_high, right_low, right_high;
                        column_count(signed_column - 1, left_low, left_high);
                        column_count(signed_column + 1, right_low, right_high);
                        Word inputs[7];
                        stencil::gol_warp_inputs(top, center, bottom, left_low, left_high, right_low, right_high,
                                                 column == 0, column + 1 == words, border == stencil::Border::wrap,
                                                 width, inputs);
                        Word lut3;
                        stencil::GoLLut3::evaluate(inputs, &lut3);
                        const Word mask = column + 1 == words ? stencil::tail_mask<Word>(width)
                                                              : static_cast<Word>(~Word{0});
                        output[row * words + column] = lut3 & mask;
                    }
                }
                input.swap(output);
                const auto expected = stencil::evolve_reference(grid, rule, border, iteration);
                const auto actual = stencil::unpack_grid(input, width, height, rule);
                if (actual.cells != expected.cells) {
                    throw std::runtime_error("Warp input mismatch at width " + std::to_string(width));
                }
            }
        }
    }
}

template <typename Word, stencil::Border border>
void run_checks() {
    using namespace stencil;
    check_generated<GoLLut3, Word, InputEncoding::compressed_moore, Automaton::life, 2, border>();
    check_warp_inputs<Word, border>();
#define CHECK_VARIANT(identifier, name, dataset, states) \
    check_generated<stencil_generated::Rule_##identifier, Word, dataset_encoding(dataset), \
                    dataset_automaton(dataset), states, border>();
    STENCIL_VARIANTS(CHECK_VARIANT)
#undef CHECK_VARIANT

#define CHECK_ADAPTER(encoding, automaton, states) \
    check_generated<AdapterOracle<InputEncoding::encoding, Automaton::automaton, states>, Word, \
                    InputEncoding::encoding, Automaton::automaton, states, border>();
    CHECK_ADAPTER(moore, life, 2)
    CHECK_ADAPTER(moore, maze, 2)
    CHECK_ADAPTER(compressed_moore, maze, 2)
    CHECK_ADAPTER(moore, brian, 3)
    CHECK_ADAPTER(compressed_moore, brian, 3)
    CHECK_ADAPTER(compressed_fire, fire, 4)
    CHECK_ADAPTER(moore, wire, 4)
    CHECK_ADAPTER(compressed_moore, wire, 4)
    CHECK_ADAPTER(moore, excitable, 5)
    CHECK_ADAPTER(compressed_moore, excitable, 5)
    CHECK_ADAPTER(moore, cyclic, 5)
    CHECK_ADAPTER(compressed_moore, cyclic, 5)
    CHECK_ADAPTER(compressed_moore, cyclic, 32)
#undef CHECK_ADAPTER
}

}  // namespace

int main() {
    try {
        run_checks<std::uint32_t, stencil::Border::zero>();
        run_checks<std::uint32_t, stencil::Border::wrap>();
        run_checks<std::uint64_t, stencil::Border::zero>();
        run_checks<std::uint64_t, stencil::Border::wrap>();
        std::cout << "Packed automata tests passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}