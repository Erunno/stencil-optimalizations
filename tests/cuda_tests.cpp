#include "stencil/automata.hpp"
#include "stencil/implementation.hpp"

#include <cuda_runtime_api.h>

#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace stencil;

void check_implementation(const Implementation &implementation, Rule rule) {
    std::mt19937 random(17);
    // 30 words of 32 and 64 cells make one row of a warp layout block.
    constexpr std::array<std::size_t, 13> widths{1, 2, 31, 32, 33, 63, 64, 65, 959, 960, 961, 1920, 1921};
    constexpr std::array<std::size_t, 3> heights{1, 3, 9};
    for (const auto border : {Border::zero, Border::wrap}) {
        for (const auto width : widths) {
            for (const auto height : heights) {
                Grid grid{width, height, std::vector<std::uint32_t>(width * height)};
                for (auto &cell : grid.cells) cell = random() % rule.states;
                for (const auto iterations : {std::size_t{0}, std::size_t{1}, std::size_t{5}}) {
                    const auto expected = evolve_reference(grid, rule, border, iterations);
                    const auto actual = implementation.run(grid, rule, border, iterations);
                    if (actual.grid.cells != expected.cells) {
                        throw std::runtime_error("CUDA mismatch for " + implementation.name + " (" +
                                                 std::string(automaton_name(rule.automaton)) + ") at width " +
                                                 std::to_string(width) + ", height " + std::to_string(height) +
                                                 ", iterations " + std::to_string(iterations));
                    }
                }
            }
        }
    }
}

}  // namespace

int main() {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::cout << "No CUDA device available; skipping CUDA tests\n";
        return 77;
    }
    try {
        for (const auto &implementation : cuda_implementations()) {
            if (implementation.rule) {
                check_implementation(implementation, *implementation.rule);
                continue;
            }
            for (const auto automaton : {Automaton::life, Automaton::maze, Automaton::brian, Automaton::fire,
                                         Automaton::wire, Automaton::excitable, Automaton::cyclic}) {
                check_implementation(implementation, {automaton, default_states(automaton)});
            }
        }
        std::cout << "CUDA automata tests passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
