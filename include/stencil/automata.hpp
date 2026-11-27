#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#ifdef __CUDACC__
#define STENCIL_HOST_DEVICE __host__ __device__
#else
#define STENCIL_HOST_DEVICE
#endif

namespace stencil {

enum class Automaton { life, maze, brian, fire, wire, excitable, cyclic };
enum class Border { zero, wrap };

struct Rule {
    Automaton automaton;
    std::uint32_t states;
};

struct Grid {
    std::size_t width;
    std::size_t height;
    std::vector<std::uint32_t> cells;
};

STENCIL_HOST_DEVICE inline std::uint32_t count_neighbors(const std::uint32_t *cells, std::uint32_t state) {
    std::uint32_t count = 0;
    for (int index = 1; index < 9; ++index) count += cells[index] == state;
    return count;
}

STENCIL_HOST_DEVICE inline std::uint32_t next_cell(Rule rule, const std::uint32_t *cells) {
    const std::uint32_t center = cells[0];
    switch (rule.automaton) {
    case Automaton::life: {
        const auto count = count_neighbors(cells, 1);
        return count == 3 || (center == 1 && count == 2);
    }
    case Automaton::maze: {
        const auto count = count_neighbors(cells, 1);
        return count == 3 || (center == 1 && count < 6);
    }
    case Automaton::brian:
        return center == 1 ? 2 : center == 2 ? 0 : count_neighbors(cells, 1) == 2 ? 1 : 0;
    case Automaton::fire: {
        const bool fire = cells[2] == 2 || cells[4] == 2 || cells[5] == 2 || cells[7] == 2;
        return center == 1 ? (fire ? 2 : 1) : center == 2 ? 3 : center == 3 ? (fire ? 3 : 0) : 0;
    }
    case Automaton::wire: {
        const auto heads = count_neighbors(cells, 2);
        return center == 0 ? 0 : center == 2 ? 3 : center == 3 ? 1 : (heads == 1 || heads == 2) ? 2 : 1;
    }
    case Automaton::excitable:
        return center == 0 ? (count_neighbors(cells, 1) > 0 ? 1 : 0)
                           : center == rule.states - 1 ? 0 : center + 1;
    case Automaton::cyclic: {
        const auto successor = center == rule.states - 1 ? 0 : center + 1;
        return count_neighbors(cells, successor) > 0 ? successor : center;
    }
    }
    return 0;
}

Automaton parse_automaton(std::string_view name);
std::string_view automaton_name(Automaton automaton);
std::uint32_t default_states(Automaton automaton);
void validate_rule(Rule rule);
void validate_dimensions(std::size_t width, std::size_t height);
void validate_grid(const Grid &grid, Rule rule);
void reference_step(const Grid &input, Grid &output, Rule rule, Border border);
Grid evolve_reference(Grid grid, Rule rule, Border border, std::size_t iterations);

}  // namespace stencil
