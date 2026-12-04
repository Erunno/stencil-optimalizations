#include "stencil/automata.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <utility>

namespace stencil {

Automaton parse_automaton(std::string_view name) {
    if (name == "gol" || name == "life") return Automaton::life;
    if (name == "maze") return Automaton::maze;
    if (name == "brian") return Automaton::brian;
    if (name == "fire") return Automaton::fire;
    if (name == "wire") return Automaton::wire;
    if (name == "excitable") return Automaton::excitable;
    if (name == "cyclic") return Automaton::cyclic;
    if (name == "fluid") return Automaton::fluid;
    if (name == "critters") return Automaton::critters;
    if (name == "traffic") return Automaton::traffic;
    throw std::invalid_argument("Unknown automaton");
}

std::string_view automaton_name(Automaton automaton) {
    switch (automaton) {
    case Automaton::life: return "life";
    case Automaton::maze: return "maze";
    case Automaton::brian: return "brian";
    case Automaton::fire: return "fire";
    case Automaton::wire: return "wire";
    case Automaton::excitable: return "excitable";
    case Automaton::cyclic: return "cyclic";
    case Automaton::fluid: return "fluid";
    case Automaton::critters: return "critters";
    case Automaton::traffic: return "traffic";
    }
    throw std::invalid_argument("Unknown automaton");
}

std::uint32_t default_states(Automaton automaton) {
    switch (automaton) {
    case Automaton::life:
    case Automaton::maze:
    case Automaton::critters: return 2;
    case Automaton::brian:
    case Automaton::traffic: return 3;
    case Automaton::fire:
    case Automaton::wire: return 4;
    case Automaton::excitable: return 8;
    case Automaton::cyclic: return 32;
    case Automaton::fluid: return 16;
    }
    throw std::invalid_argument("Unknown automaton");
}

void validate_rule(Rule rule) {
    const auto minimum = rule.automaton == Automaton::excitable ? 3U : 2U;
    if (rule.states < minimum ||
        (rule.automaton != Automaton::excitable && rule.automaton != Automaton::cyclic &&
         rule.states != default_states(rule.automaton))) {
        throw std::invalid_argument("Invalid number of states for automaton");
    }
}

void validate_dimensions(std::size_t width, std::size_t height) {
    // The cells must be countable, and the reference implementation uses signed coordinates.
    constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max() - 1);
    if (width == 0 || height == 0 || width > limit || height > limit ||
        width > std::numeric_limits<std::size_t>::max() / height) {
        throw std::invalid_argument("Invalid grid dimensions");
    }
}

void validate_grid(const Grid &grid, Rule rule) {
    validate_rule(rule);
    validate_dimensions(grid.width, grid.height);
    if (grid.cells.size() != grid.width * grid.height) throw std::invalid_argument("Invalid grid dimensions");
    if (std::any_of(grid.cells.begin(), grid.cells.end(), [rule](auto state) { return state >= rule.states; })) {
        throw std::invalid_argument("Grid contains an invalid state");
    }
}

void reference_step(const Grid &input, Grid &output, Rule rule, Border border, std::size_t step) {
    constexpr std::array<std::pair<int, int>, 9> offsets{{
        {0, 0}, {-1, -1}, {0, -1}, {1, -1}, {-1, 0}, {1, 0}, {-1, 1}, {0, 1}, {1, 1},
    }};
    const auto width = static_cast<std::int64_t>(input.width);
    const auto height = static_cast<std::int64_t>(input.height);
    for (std::int64_t row = 0; row < height; ++row) {
        for (std::int64_t column = 0; column < width; ++column) {
            std::uint32_t neighbors[9]{};
            for (std::size_t index = 0; index < offsets.size(); ++index) {
                auto neighbor_x = column + offsets[index].first;
                auto neighbor_y = row + offsets[index].second;
                if (border == Border::wrap) {
                    if (neighbor_x < 0) neighbor_x += width;
                    if (neighbor_x >= width) neighbor_x -= width;
                    if (neighbor_y < 0) neighbor_y += height;
                    if (neighbor_y >= height) neighbor_y -= height;
                }
                if (neighbor_x >= 0 && neighbor_x < width && neighbor_y >= 0 && neighbor_y < height) {
                    neighbors[index] = input.cells[static_cast<std::size_t>(neighbor_y) * input.width +
                                                   static_cast<std::size_t>(neighbor_x)];
                }
            }
            output.cells[static_cast<std::size_t>(row) * input.width + static_cast<std::size_t>(column)] =
                next_cell(rule, neighbors, {step % 2 != 0, column % 2 != 0, row % 2 != 0});
        }
    }
}

Grid evolve_reference(Grid grid, Rule rule, Border border, std::size_t iterations) {
    validate_grid(grid, rule);
    Grid output{grid.width, grid.height, std::vector<std::uint32_t>(grid.cells.size())};
    for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
        reference_step(grid, output, rule, border, iteration);
        grid.cells.swap(output.cells);
    }
    return grid;
}

}  // namespace stencil
