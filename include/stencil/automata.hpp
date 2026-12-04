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

enum class Automaton { life, maze, brian, fire, wire, excitable, cyclic, fluid, critters, traffic };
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

// Whether the step, and the column and the row of a cell, are odd. Critters and Traffic are not the same rule in
// every step, and Critters not for every cell. The first step is step 0.
struct Parity {
    bool step = false;
    bool column = false;
    bool row = false;
};

STENCIL_HOST_DEVICE inline std::uint32_t count_neighbors(const std::uint32_t *cells, std::uint32_t state) {
    std::uint32_t count = 0;
    for (int index = 1; index < 9; ++index) count += cells[index] == state;
    return count;
}

// The next state of a cell from the states of the cell and its eight neighbors, row by row after the cell itself:
// cells[2] is above the cell, cells[4] left of it, cells[5] right of it and cells[7] below it.
STENCIL_HOST_DEVICE inline std::uint32_t next_cell(Rule rule, const std::uint32_t *cells, Parity parity = {}) {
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
    case Automaton::fluid: {
        // The HPP lattice gas. A state is a set of particles, one bit for each way that a particle can go: 1 for
        // down, 2 for up, 4 for right and 8 for left. Every particle moves on by a cell, except that two which meet
        // head-on, with none crossing their way, leave to the sides.
        const std::uint32_t vertical = (cells[2] & 1U) | (cells[7] & 2U);
        const std::uint32_t horizontal = (cells[4] & 4U) | (cells[5] & 8U);
        if (vertical == 3 && horizontal == 0) return 12;
        if (horizontal == 12 && vertical == 0) return 3;
        return vertical | horizontal;
    }
    case Automaton::critters: {
        // The grid is cut into blocks of 2 x 2 cells, which start at the even columns and rows in the even steps
        // and at the odd ones in the odd steps. A block with two live cells stays, one with three turns by half a
        // turn and inverts its cells, and any other inverts them.
        const bool right = parity.column != parity.step;
        const bool bottom = parity.row != parity.step;
        const std::uint32_t opposite = cells[bottom ? (right ? 1 : 3) : (right ? 6 : 8)];
        const std::uint32_t count = center + cells[right ? 4 : 5] + cells[bottom ? 2 : 7] + opposite;
        return count == 2 ? center : count == 3 ? 1 - opposite : 1 - center;
    }
    case Automaton::traffic: {
        // The Biham-Middleton-Levine model: the red cars (1) move to the right in the even steps and the blue
        // ones (2) down in the odd steps, each by a cell, if that cell is empty.
        const std::uint32_t moving = parity.step ? 2 : 1;
        const std::uint32_t before = cells[parity.step ? 2 : 4];
        const std::uint32_t after = cells[parity.step ? 7 : 5];
        if (center == moving) return after == 0 ? 0 : center;
        return center == 0 && before == moving ? moving : center;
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
void reference_step(const Grid &input, Grid &output, Rule rule, Border border, std::size_t step = 0);
Grid evolve_reference(Grid grid, Rule rule, Border border, std::size_t iterations);

}  // namespace stencil
