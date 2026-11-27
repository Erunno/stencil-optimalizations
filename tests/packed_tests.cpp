#include "stencil/implementation.hpp"
#include "stencil/packed.hpp"
#include "stencil/variants.hpp"
#include "stencil/warp.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace stencil;

constexpr std::array<std::size_t, 12> widths{1, 2, 3, 31, 32, 33, 63, 64, 65, 129, 193, 257};
constexpr std::array<std::size_t, 3> heights{1, 2, 5};
constexpr std::array<std::size_t, 4> iteration_counts{0, 1, 2, 5};

// Calls check(grid, border, iterations, expected) for random grids of the sizes above.
template <typename Check>
void for_each_case(Rule rule, Check check) {
    std::mt19937 random(137);
    for (const auto border : {Border::zero, Border::wrap}) {
        for (const auto width : widths) {
            for (const auto height : heights) {
                Grid grid{width, height, std::vector<std::uint32_t>(width * height)};
                for (auto &cell : grid.cells) cell = random() % rule.states;
                for (const auto iterations : iteration_counts) {
                    try {
                        check(grid, border, iterations, evolve_reference(grid, rule, border, iterations));
                    } catch (const std::exception &error) {
                        throw std::runtime_error(std::string(error.what()) + " at width " + std::to_string(width) +
                                                 ", height " + std::to_string(height) + ", iterations " +
                                                 std::to_string(iterations) +
                                                 (border == Border::wrap ? ", wrapped" : ", zero border"));
                    }
                }
            }
        }
    }
}

void require_equal(const Grid &actual, const Grid &expected, const std::string &what) {
    if (actual.cells != expected.cells) throw std::runtime_error(what + " mismatch");
}

// A program that decodes its inputs back into the neighborhood of every lane and applies the scalar rule. It
// checks the encodings independently of the generated programs, including the rules that have none.
template <InputEncoding encoding, Automaton automaton, std::uint32_t states>
struct Oracle {
    static constexpr int bits = state_bits(states);
    static constexpr int input_count = stencil::input_count(encoding, bits);
    static constexpr int output_count = bits;

    template <typename Word>
    static void evaluate(const Word *inputs, Word *outputs) {
        for (int plane = 0; plane < bits; ++plane) outputs[plane] = 0;
        for (unsigned lane = 0; lane < word_bits<Word>; ++lane) {
            const auto value = [&](int start, int count) {
                std::uint32_t result = 0;
                for (int bit = 0; bit < count; ++bit) {
                    result |= static_cast<std::uint32_t>((inputs[start + bit] >> lane) & 1U) << bit;
                }
                return result;
            };
            std::uint32_t cells[9]{};
            if constexpr (encoding == InputEncoding::moore) {
                for (int cell = 0; cell < 9; ++cell) cells[cell] = value(cell * bits, bits);
            } else if constexpr (encoding == InputEncoding::von_neumann) {
                constexpr int positions[5]{0, 2, 4, 5, 7};
                for (int cell = 0; cell < 5; ++cell) cells[positions[cell]] = value(cell * bits, bits);
            } else {
                // Put as many neighbors into the target state as counted, and the others into another state.
                cells[0] = value(encoding == InputEncoding::compressed_fire ? 4 : 6, bits);
                const std::uint32_t target =
                    automaton == Automaton::cyclic ? (cells[0] == states - 1 ? 0 : cells[0] + 1)
                    : automaton == Automaton::fire || automaton == Automaton::wire ? 2 : 1;
                for (int cell = 1; cell < 9; ++cell) cells[cell] = target == 0 ? 1 : 0;
                const auto fill = [&](std::initializer_list<int> column, std::uint32_t count) {
                    for (const int cell : column) {
                        if (count == 0) break;
                        cells[cell] = target;
                        --count;
                    }
                };
                if constexpr (encoding == InputEncoding::compressed_fire) {
                    fill({4}, value(0, 1));
                    fill({2, 7}, value(1, 2));
                    fill({5}, value(3, 1));
                } else {
                    fill({1, 4, 6}, value(0, 2));
                    fill({2, 7}, value(2, 2));
                    fill({3, 5, 8}, value(4, 2));
                }
            }
            const auto next = next_cell({automaton, states}, cells);
            for (int plane = 0; plane < bits; ++plane) {
                outputs[plane] |= static_cast<Word>((next >> plane) & 1U) << lane;
            }
        }
    }
};

template <InputEncoding oracle_encoding, Automaton automaton, std::uint32_t states>
struct OracleVariant {
    using Program = Oracle<oracle_encoding, automaton, states>;
    static constexpr const char *name = "oracle";
    static constexpr InputEncoding encoding = oracle_encoding;
    static constexpr Rule rule{automaton, states};
};

template <typename Variant, typename Word>
void check_packed() {
    for_each_case(Variant::rule, [](const Grid &grid, Border border, std::size_t iterations, const Grid &expected) {
        PackedGrid<Word> packed = pack_grid<Word>(grid, Variant::rule);
        evolve_packed<Variant>(packed, border, iterations);
        require_equal(unpack_grid(packed), expected, "Packed output");
        const PackedView<Word> view = packed_view(packed, packed.words.data(), packed.words.data(), border);
        for (std::size_t last = view.words_per_row - 1; last < packed.words.size(); last += view.words_per_row) {
            if ((packed.words[last] & ~view.tail_mask) != 0) throw std::runtime_error("Unused bits are set");
        }
    });
}

// Follows the warp layout on the host: the counts that a thread would receive from the adjacent threads are
// computed from the adjacent words.
template <typename Variant, typename Word>
void check_warp() {
    for_each_case(Variant::rule, [](const Grid &grid, Border border, std::size_t iterations, const Grid &expected) {
        constexpr int bits = variant_bits<Variant>;
        PackedGrid<Word> packed = pack_grid<Word>(grid, Variant::rule);
        std::vector<Word> next(packed.words.size());
        for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
            const PackedView<Word> view = packed_view(packed, packed.words.data(), next.data(), border);
            for (std::uint32_t row = 0; row < view.height; ++row) {
                for (std::uint32_t word = 0; word < view.words_per_row; ++word) {
                    Word cells[3][3][bits];
                    ColumnCounts<Word> counts[3];
                    for (int side = 0; side < 3; ++side) {
                        load_column<Variant>(view, word + side - 1, row, cells[side]);
                        counts[side] = column_counts<Variant>(cells[side]);
                    }
                    Word inputs[6 + bits];
                    Word outputs[bits];
                    exchanged_inputs<Variant>(view, word, counts[1], counts[0].all, counts[2].all, cells[1][1],
                                              inputs);
                    Variant::Program::template evaluate<Word>(inputs, outputs);
                    const Word mask = word + 1 == view.words_per_row ? view.tail_mask : static_cast<Word>(~Word{0});
                    for (int plane = 0; plane < bits; ++plane) {
                        next[plane * view.plane_words + std::size_t{row} * view.words_per_row + word] =
                            outputs[plane] & mask;
                    }
                }
            }
            packed.words.swap(next);
        }
        require_equal(unpack_grid(packed), expected, "Warp layout output");
    });
}

template <typename Variant>
void check_warp_layout() {
    if constexpr (supports_warp_layout<Variant>) {
        check_warp<Variant, std::uint32_t>();
        check_warp<Variant, std::uint64_t>();
    }
}

template <typename Variant>
void check_variant() {
    check_packed<Variant, std::uint32_t>();
    check_packed<Variant, std::uint64_t>();
    check_warp_layout<Variant>();
}

template <typename... Variants>
void check_warp_layouts(VariantList<Variants...>) {
    (..., check_warp_layout<Variants>());
}

}  // namespace

int main() {
    try {
        // The encodings and both layouts, for every rule.
        check_variant<OracleVariant<InputEncoding::moore, Automaton::life, 2>>();
        check_variant<OracleVariant<InputEncoding::compressed_moore, Automaton::life, 2>>();
        check_variant<OracleVariant<InputEncoding::moore, Automaton::maze, 2>>();
        check_variant<OracleVariant<InputEncoding::compressed_moore, Automaton::maze, 2>>();
        check_variant<OracleVariant<InputEncoding::moore, Automaton::brian, 3>>();
        check_variant<OracleVariant<InputEncoding::compressed_moore, Automaton::brian, 3>>();
        check_variant<OracleVariant<InputEncoding::von_neumann, Automaton::fire, 4>>();
        check_variant<OracleVariant<InputEncoding::compressed_fire, Automaton::fire, 4>>();
        check_variant<OracleVariant<InputEncoding::moore, Automaton::wire, 4>>();
        check_variant<OracleVariant<InputEncoding::compressed_moore, Automaton::wire, 4>>();
        check_variant<OracleVariant<InputEncoding::moore, Automaton::excitable, 5>>();
        check_variant<OracleVariant<InputEncoding::compressed_moore, Automaton::excitable, 5>>();
        check_variant<OracleVariant<InputEncoding::moore, Automaton::cyclic, 5>>();
        check_variant<OracleVariant<InputEncoding::compressed_moore, Automaton::cyclic, 5>>();
        check_variant<OracleVariant<InputEncoding::compressed_moore, Automaton::cyclic, 32>>();

        // The programs of this build, as registered and in the warp layout.
        for (const auto &implementation : cpu_implementations()) {
            if (!implementation.rule) continue;
            try {
                for_each_case(*implementation.rule, [&](const Grid &grid, Border border, std::size_t iterations,
                                                        const Grid &expected) {
                    require_equal(implementation.run(grid, *implementation.rule, border, iterations).grid, expected,
                                  "Packed output");
                });
            } catch (const std::exception &error) {
                throw std::runtime_error(implementation.name + ": " + error.what());
            }
        }
        check_warp_layouts(AllVariants{});
        std::cout << "Packed automata tests passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
