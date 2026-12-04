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

struct Case {
    std::size_t width;
    std::size_t height;
    std::size_t iterations;
};

std::vector<Case> test_cases() {
    std::vector<Case> cases;
    // 30 words of 32 and 64 cells are what a warp computes of a row in the warp and the temporal layout.
    constexpr std::array<std::size_t, 13> widths{1, 2, 31, 32, 33, 63, 64, 65, 959, 960, 961, 1920, 1921};
    for (const auto width : widths) {
        for (const std::size_t height : {1, 3, 9}) {
            for (const std::size_t iterations : {0, 1, 5}) cases.push_back({width, height, iterations});
        }
    }
    // Tiles of the temporal layout below each other, and enough steps for launches of all its stages and of some.
    cases.push_back({33, 130, 17});
    cases.push_back({64, 259, 17});
    cases.push_back({961, 130, 17});
    cases.push_back({1921, 259, 17});
    return cases;
}

// Compares the implementations of a rule with the reference.
void check_rule(Rule rule, const std::vector<Implementation> &implementations) {
    std::mt19937 random(17);
    for (const auto border : {Border::zero, Border::wrap}) {
        for (const auto &[width, height, iterations] : test_cases()) {
            Grid grid{width, height, std::vector<std::uint32_t>(width * height)};
            for (auto &cell : grid.cells) cell = random() % rule.states;
            const auto expected = evolve_reference(grid, rule, border, iterations);
            for (const auto &implementation : implementations) {
                if (implementation.run(grid, rule, border, iterations).grid.cells != expected.cells) {
                    throw std::runtime_error("CUDA mismatch for " + implementation.name + " (" +
                                             std::string(automaton_name(rule.automaton)) + ") at width " +
                                             std::to_string(width) + ", height " + std::to_string(height) +
                                             ", iterations " + std::to_string(iterations) +
                                             (border == Border::wrap ? ", wrapped" : ", zero border"));
                }
            }
        }
    }
}

bool same_rule(Rule first, Rule second) {
    return first.automaton == second.automaton && first.states == second.states;
}

}  // namespace

int main() {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::cout << "No CUDA device available; skipping CUDA tests\n";
        return 77;
    }
    try {
        const auto implementations = cuda_implementations();
        // The rules of the implementations, and the default ones for those that implement every rule.
        std::vector<Rule> rules;
        for (const auto automaton : {Automaton::life, Automaton::maze, Automaton::brian, Automaton::fire,
                                     Automaton::wire, Automaton::excitable, Automaton::cyclic, Automaton::fluid,
                                     Automaton::critters, Automaton::traffic}) {
            rules.push_back({automaton, default_states(automaton)});
        }
        for (const auto &implementation : implementations) {
            bool known = !implementation.rule;
            for (const auto rule : rules) known = known || same_rule(rule, *implementation.rule);
            if (!known) rules.push_back(*implementation.rule);
        }
        for (const auto rule : rules) {
            std::vector<Implementation> of_rule;
            for (const auto &implementation : implementations) {
                if (implementation.rule ? same_rule(*implementation.rule, rule)
                                        : rule.states == default_states(rule.automaton)) {
                    of_rule.push_back(implementation);
                }
            }
            check_rule(rule, of_rule);
        }
        std::cout << "CUDA automata tests passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
