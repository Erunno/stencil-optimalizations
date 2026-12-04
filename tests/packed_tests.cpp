#include "stencil/implementation.hpp"
#include "stencil/packed.hpp"
#include "stencil/temporal.hpp"
#include "stencil/variants.hpp"
#include "stencil/warp.hpp"

#include <algorithm>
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

// Calls check(grid, border, iterations, expected) for a random grid of the given size.
template <typename Check>
void check_case(Rule rule, std::mt19937 &random, Border border, std::size_t width, std::size_t height,
                std::initializer_list<std::size_t> iteration_list, Check check) {
    Grid grid{width, height, std::vector<std::uint32_t>(width * height)};
    for (auto &cell : grid.cells) cell = random() % rule.states;
    for (const auto iterations : iteration_list) {
        try {
            check(grid, border, iterations, evolve_reference(grid, rule, border, iterations));
        } catch (const std::exception &error) {
            throw std::runtime_error(std::string(error.what()) + " at width " + std::to_string(width) + ", height " +
                                     std::to_string(height) + ", iterations " + std::to_string(iterations) +
                                     (border == Border::wrap ? ", wrapped" : ", zero border"));
        }
    }
}

// Checks random grids of the sizes above.
template <typename Check>
void for_each_case(Rule rule, Check check) {
    std::mt19937 random(137);
    for (const auto border : {Border::zero, Border::wrap}) {
        for (const auto width : widths) {
            for (const auto height : heights) check_case(rule, random, border, width, height, {0, 1, 2, 5}, check);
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
    static constexpr int output_count = stencil::output_count(encoding, bits);

    template <typename Word>
    static void evaluate(const Word *inputs, Word *outputs) {
        for (int output = 0; output < output_count; ++output) outputs[output] = 0;
        for (unsigned lane = 0; lane < word_bits<Word>; ++lane) {
            const auto value = [&](int start, int count) {
                std::uint32_t result = 0;
                for (int bit = 0; bit < count; ++bit) {
                    result |= static_cast<std::uint32_t>((inputs[start + bit] >> lane) & 1U) << bit;
                }
                return result;
            };
            if constexpr (encoding == InputEncoding::block) {
                // Each of the four cells of the block, with the other three where that cell has them.
                for (int cell = 0; cell < 4; ++cell) {
                    const bool right = cell % 2 != 0;
                    const bool bottom = cell / 2 != 0;
                    std::uint32_t cells[9]{};
                    cells[0] = value(cell, 1);
                    cells[right ? 4 : 5] = value(cell ^ 1, 1);
                    cells[bottom ? 2 : 7] = value(cell ^ 2, 1);
                    cells[bottom ? (right ? 1 : 3) : (right ? 6 : 8)] = value(cell ^ 3, 1);
                    outputs[cell] |= static_cast<Word>(next_cell({automaton, states}, cells, {false, right, bottom}))
                                     << lane;
                }
                continue;
            }
            std::uint32_t cells[9]{};
            Parity parity;
            if constexpr (encoding == InputEncoding::sides) {
                constexpr int positions[4]{7, 2, 5, 4};
                for (int cell = 0; cell < 4; ++cell) cells[positions[cell]] = value(cell * bits, bits);
            } else if constexpr (encoding == InputEncoding::line) {
                parity.step = value(0, 1) != 0;
                cells[parity.step ? 2 : 4] = value(1, bits);
                cells[0] = value(1 + bits, bits);
                cells[parity.step ? 7 : 5] = value(1 + 2 * bits, bits);
            } else if constexpr (encoding == InputEncoding::moore) {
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
            const auto next = next_cell({automaton, states}, cells, parity);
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

// Follows a tile of the temporal layout on the host, with the threads of its warp side by side. `stored` counts
// how many times the tiles store a word.
template <typename Variant, typename Word>
void advance_tile(const TemporalView<Word> &view, std::uint32_t column, std::uint32_t top, std::uint32_t rows,
                  std::vector<int> &stored) {
    constexpr int bits = variant_bits<Variant>;
    constexpr int exchanged = exchanged_planes<Variant>;
    std::array<TileThread<Word>, tile_threads> threads;
    for (std::uint32_t lane = 0; lane < tile_threads; ++lane) threads[lane] = tile_thread(view, column, lane);
    std::vector<std::array<TileStage<Variant, Word>, tile_threads>> stages(view.steps);
    std::uint32_t row = first_tile_row(view, top);
    std::uint32_t loaded = 0;
    for (std::uint32_t index = 0; index < rows + 2 * view.steps; ++index) {
        Word cells[tile_threads][bits];
        for (std::uint32_t lane = 0; lane < tile_threads; ++lane) {
            load_tile_row<Variant>(view, threads[lane], row, cells[lane]);
        }
        loaded = loaded_tile_row(loaded, row);
        row = next_tile_row(view, row);
        for (std::uint32_t step = 0; step < view.steps; ++step) {
            Word planes[tile_threads][exchanged];
            for (std::uint32_t lane = 0; lane < tile_threads; ++lane) {
                exchanged_tile_planes<Variant>(cells[lane], planes[lane]);
            }
            const bool inside = view.grid.wrap || top - view.steps + index - step - 1 < view.grid.height;
            for (std::uint32_t lane = 0; lane < tile_threads; ++lane) {
                // The first and the last thread of a warp get their own values, as from a warp shuffle.
                const std::uint32_t previous = lane == 0 ? lane : lane - 1;
                const std::uint32_t following = lane + 1 == tile_threads ? lane : lane + 1;
                std::uint32_t left[exchanged];
                std::uint32_t right[exchanged];
                for (int plane = 0; plane < exchanged; ++plane) {
                    left[plane] = last_cells(planes[previous][plane], threads[previous]);
                    right[plane] = first_cells(planes[following][plane]);
                }
                TileStage<Variant, Word> &stage = stages[step][lane];
                const TileRow<Variant, Word> below =
                    tile_row<Variant>(cells[lane], planes[lane], left, right, threads[lane]);
                step_tile_row<Variant>(stage.above, stage.at, below, cells[lane],
                                       stage_parity(view.grid.odd_step, step, loaded));
                for (int plane = 0; plane < bits; ++plane) cells[lane][plane] &= inside ? threads[lane].mask : Word{0};
                stage.above = stage.at;
                stage.at = below;
            }
        }
        if (index < 2 * view.steps) continue;
        for (std::uint32_t lane = 0; lane < tile_threads; ++lane) {
            if (threads[lane].stores) {
                const std::uint32_t stored_row = top + index - 2 * view.steps;
                store_tile_row<Variant>(view, threads[lane], stored_row, cells[lane]);
                ++stored[std::size_t{stored_row} * view.grid.words_per_row + threads[lane].word];
            }
        }
    }
}

template <typename Variant, typename Word>
void check_temporal() {
    // Tiles of the usual height, and short ones that do not divide the grids.
    for (const std::uint32_t tile_rows : {temporal_tile_rows, std::uint32_t{5}}) {
        const auto check = [tile_rows](const Grid &grid, Border border, std::size_t iterations,
                                       const Grid &expected) {
            PackedGrid<Word> packed = pack_grid<Word>(grid, Variant::rule);
            std::vector<Word> next(packed.words.size());
            for (std::size_t remaining = iterations; remaining > 0;) {
                const TemporalView<Word> view = temporal_view<Variant>(packed, packed.words.data(), next.data(), border,
                                                                       remaining, tile_rows, iterations - remaining);
                // The tiles run at once on a GPU, so each word must be stored by one of them.
                std::vector<int> stored(view.grid.plane_words);
                for (std::uint32_t top = 0; top < view.grid.height; top += view.tile_rows) {
                    const std::uint32_t rows = std::min(view.tile_rows, view.grid.height - top);
                    for (std::uint32_t column = 0; column * tile_words(view) < view.grid.words_per_row; ++column) {
                        advance_tile<Variant>(view, column, top, rows, stored);
                    }
                }
                if (std::count(stored.begin(), stored.end(), 1) != static_cast<std::ptrdiff_t>(stored.size())) {
                    throw std::runtime_error("The tiles do not store every word once");
                }
                packed.words.swap(next);
                remaining -= view.steps;
            }
            if (packed.words != pack_grid<Word>(expected, Variant::rule).words) {
                throw std::runtime_error("Temporal layout mismatch");
            }
        };
        for_each_case(Variant::rule, check);
        // Several tiles next to and below each other, and launches of all the steps and of some.
        std::mt19937 random(31);
        const std::size_t steps = temporal_stages<Variant, Word>;
        for (const auto border : {Border::zero, Border::wrap}) {
            check_case(Variant::rule, random, border, 30 * word_bits<Word> + 70, 3, {steps, steps + 1}, check);
            check_case(Variant::rule, random, border, 70, temporal_tile_rows + 3, {steps, 2 * steps + 1}, check);
        }
    }
}

// The heights of the tiles that the implementations of the GPU choose.
void check_fitted_tile_rows() {
    using Variant = OracleVariant<InputEncoding::compressed_moore, Automaton::life, 2>;
    const auto fitted = [](std::size_t side, std::uint32_t multiprocessors) {
        const PackedGrid<std::uint32_t> grid{side, side, Variant::rule, {}};  // only its size matters
        return fitted_tile_rows(temporal_view<Variant, std::uint32_t>(grid, nullptr, nullptr, Border::wrap, 8),
                                multiprocessors);
    };
    // The usual rows where a device has enough tiles of them, and half of them, and so on, where it has not.
    if (fitted(16384, 38) != 128 || fitted(8192, 38) != 128 || fitted(4096, 38) != 64 || fitted(8192, 188) != 32 ||
        fitted(64, 38) != 16) {
        throw std::runtime_error("Unexpected fitted tile rows");
    }
}

template <typename Variant>
void check_layouts() {
    if constexpr (supports_warp_layout<Variant>) {
        check_warp<Variant, std::uint32_t>();
        check_warp<Variant, std::uint64_t>();
    }
    check_temporal<Variant, std::uint32_t>();
    check_temporal<Variant, std::uint64_t>();
}

template <typename Variant>
void check_variant() {
    check_packed<Variant, std::uint32_t>();
    check_packed<Variant, std::uint64_t>();
    check_layouts<Variant>();
}

template <typename... Variants>
void check_layouts(VariantList<Variants...>) {
    (..., check_layouts<Variants>());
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
        check_variant<OracleVariant<InputEncoding::sides, Automaton::fluid, 16>>();
        check_variant<OracleVariant<InputEncoding::block, Automaton::critters, 2>>();
        check_variant<OracleVariant<InputEncoding::line, Automaton::traffic, 3>>();

        // The programs of this build, as registered and in the layouts of the GPU.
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
        check_layouts(AllVariants{});
        check_fitted_tile_rows();
        std::cout << "Packed automata tests passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
