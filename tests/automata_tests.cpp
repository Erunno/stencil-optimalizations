#include "stencil/automata.hpp"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

}  // namespace

int main() {
    using namespace stencil;
    try {
        const Grid blinker{5, 5, {
            0, 0, 0, 0, 0,
            0, 0, 1, 0, 0,
            0, 0, 1, 0, 0,
            0, 0, 1, 0, 0,
            0, 0, 0, 0, 0,
        }};
        const std::vector<std::uint32_t> horizontal{
            0, 0, 0, 0, 0,
            0, 0, 0, 0, 0,
            0, 1, 1, 1, 0,
            0, 0, 0, 0, 0,
            0, 0, 0, 0, 0,
        };
        const Rule life{Automaton::life, 2};
        require(evolve_reference(blinker, life, Border::zero, 0).cells == blinker.cells, "zero iterations");
        require(evolve_reference(blinker, life, Border::zero, 1).cells == horizontal, "life blinker");
        require(evolve_reference(blinker, life, Border::zero, 2).cells == blinker.cells, "life blinker period");

        const std::uint32_t fire_cells[9]{1, 0, 2, 0, 0, 0, 0, 0, 0};
        const std::uint32_t diagonal_fire[9]{1, 2, 0, 0, 0, 0, 0, 0, 0};
        require(next_cell({Automaton::fire, 4}, fire_cells) == 2, "fire orthogonal neighbor");
        require(next_cell({Automaton::fire, 4}, diagonal_fire) == 1, "fire ignores diagonal");

        const std::uint32_t two_alive[9]{0, 1, 1, 0, 0, 0, 0, 0, 0};
        require(next_cell({Automaton::brian, 3}, two_alive) == 1, "brian birth");
        const std::uint32_t wire_cells[9]{1, 2, 0, 0, 0, 0, 0, 0, 0};
        require(next_cell({Automaton::wire, 4}, wire_cells) == 2, "wire head");
        const std::uint32_t excited[9]{0, 1, 0, 0, 0, 0, 0, 0, 0};
        require(next_cell({Automaton::excitable, 5}, excited) == 1, "excitable activation");
        const std::uint32_t last_excited[9]{4, 0, 0, 0, 0, 0, 0, 0, 0};
        require(next_cell({Automaton::excitable, 5}, last_excited) == 0, "excitable wrap");

        const Grid single{1, 1, {4}};
        const Rule cyclic{Automaton::cyclic, 5};
        require(evolve_reference(single, cyclic, Border::zero, 1).cells[0] == 0, "cyclic zero border");
        require(evolve_reference(single, cyclic, Border::wrap, 1).cells[0] == 4, "cyclic wrapped border");
        const Grid wall{1, 1, {1}};
        require(evolve_reference(wall, {Automaton::maze, 2}, Border::zero, 1).cells[0] == 1, "maze zero border");
        require(evolve_reference(wall, {Automaton::maze, 2}, Border::wrap, 1).cells[0] == 0, "maze wrapped border");

        // A particle on its way down moves on, two that meet head-on leave to the sides, and not if a third one
        // crosses them.
        const Rule fluid{Automaton::fluid, 16};
        const std::uint32_t falling[9]{0, 0, 1, 0, 0, 0, 0, 0, 0};
        const std::uint32_t head_on[9]{0, 0, 1, 0, 0, 0, 0, 2, 0};
        const std::uint32_t crossed[9]{0, 0, 1, 0, 4, 0, 0, 2, 0};
        const std::uint32_t passing[9]{15, 0, 2, 0, 8, 4, 0, 1, 0};
        require(next_cell(fluid, falling) == 1, "fluid particle moves");
        require(next_cell(fluid, head_on) == 12, "fluid collision");
        require(next_cell(fluid, crossed) == 7, "fluid crossed collision");
        require(next_cell(fluid, passing) == 0, "fluid particles that leave");
        const Grid drop{1, 3, {1, 0, 0}};
        require(evolve_reference(drop, fluid, Border::zero, 2).cells == std::vector<std::uint32_t>{0, 0, 1},
                "fluid fall");
        require(evolve_reference(drop, fluid, Border::zero, 3).cells == std::vector<std::uint32_t>{0, 0, 0},
                "fluid zero border");
        require(evolve_reference(drop, fluid, Border::wrap, 3).cells == drop.cells, "fluid wrapped border");

        // The blocks of the first step start at the even columns and rows: the one with the live cell inverts, as
        // the empty ones do. Those of the second step start at the odd ones: the one with three live cells turns
        // and inverts, and the full ones invert. Together, the live cell has moved diagonally.
        const Rule critters{Automaton::critters, 2};
        const Grid critter{4, 4, {
            0, 0, 0, 0,
            0, 1, 0, 0,
            0, 0, 0, 0,
            0, 0, 0, 0,
        }};
        const std::vector<std::uint32_t> inverted{
            1, 1, 1, 1,
            1, 0, 1, 1,
            1, 1, 1, 1,
            1, 1, 1, 1,
        };
        const std::vector<std::uint32_t> moved{
            0, 0, 0, 0,
            0, 0, 0, 0,
            0, 0, 1, 0,
            0, 0, 0, 0,
        };
        require(evolve_reference(critter, critters, Border::wrap, 1).cells == inverted, "critters first step");
        require(evolve_reference(critter, critters, Border::wrap, 2).cells == moved, "critters second step");
        const Grid pair{2, 2, {1, 0, 0, 1}};
        require(evolve_reference(pair, critters, Border::wrap, 3).cells == pair.cells, "critters block of two");
        const Grid three{2, 2, {1, 1, 1, 0}};
        require(evolve_reference(three, critters, Border::wrap, 1).cells == std::vector<std::uint32_t>{1, 0, 0, 0},
                "critters block of three");

        // The red car moves to the right in the even steps, and the blue one down in the odd steps, unless
        // another car is in the way.
        const Rule traffic{Automaton::traffic, 3};
        const Grid cars{3, 2, {
            1, 0, 2,
            0, 0, 0,
        }};
        require(evolve_reference(cars, traffic, Border::wrap, 1).cells == std::vector<std::uint32_t>{0, 1, 2, 0, 0, 0},
                "traffic red step");
        require(evolve_reference(cars, traffic, Border::wrap, 2).cells == std::vector<std::uint32_t>{0, 1, 0, 0, 0, 2},
                "traffic blue step");
        require(evolve_reference(cars, traffic, Border::wrap, 3).cells == std::vector<std::uint32_t>{0, 0, 1, 0, 0, 2},
                "traffic red step again");
        const Grid jam{2, 1, {1, 2}};
        require(evolve_reference(jam, traffic, Border::wrap, 4).cells == jam.cells, "traffic jam");
        require(evolve_reference(jam, traffic, Border::zero, 2).cells == std::vector<std::uint32_t>{1, 0},
                "traffic zero border");

        bool rejected = false;
        try {
            validate_grid({1, 1, {3}}, {Automaton::brian, 3});
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        require(rejected, "invalid state rejected");
        std::cout << "Scalar automata tests passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
