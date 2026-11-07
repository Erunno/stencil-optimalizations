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
