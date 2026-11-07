#include "stencil/automata.hpp"
#include "stencil/benchmark.hpp"
#include "stencil/packed.hpp"
#include "variants.hpp"

#include <cuda_runtime_api.h>

#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Variant {
    std::string name;
    stencil::Rule rule;
};

void check_variant(const Variant &variant) {
    std::mt19937 random(17);
    constexpr std::array<std::size_t, 13> widths{1, 2, 31, 32, 33, 63, 64, 65, 959, 960, 961, 1920, 1921};
    for (const auto border : {stencil::Border::zero, stencil::Border::wrap}) {
        for (const auto width : widths) {
            for (const auto height : {std::size_t{1}, std::size_t{3}}) {
                stencil::Grid grid{width, height, std::vector<std::uint32_t>(width * height)};
                for (auto &cell : grid.cells) cell = random() % variant.rule.states;
                for (const auto iterations : {std::size_t{0}, std::size_t{1}, std::size_t{2}, std::size_t{5}}) {
                    const auto expected = stencil::evolve_reference(grid, variant.rule, border, iterations);
                    const auto actual = stencil::run_cuda(variant.name, grid, variant.rule, border, iterations);
                    if (actual.grid.cells != expected.cells) {
                        throw std::runtime_error("CUDA mismatch for " + variant.name + " at width " +
                                                 std::to_string(width) + ", height " + std::to_string(height));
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
        std::vector<Variant> variants;
        for (const auto automaton : {stencil::Automaton::life, stencil::Automaton::maze, stencil::Automaton::brian,
                                     stencil::Automaton::fire, stencil::Automaton::wire, stencil::Automaton::excitable,
                                     stencil::Automaton::cyclic}) {
            variants.push_back({"cuda-naive", {automaton, stencil::default_states(automaton)}});
        }
        variants.push_back({"cuda-lut3-32", {stencil::Automaton::life, 2}});
        variants.push_back({"cuda-lut3-64", {stencil::Automaton::life, 2}});
#define REGISTER_CUDA_TEST(identifier, variant_name, dataset, states) \
        variants.push_back({"cuda-packed32:" variant_name, {stencil::dataset_automaton(dataset), states}}); \
        variants.push_back({"cuda-packed64:" variant_name, {stencil::dataset_automaton(dataset), states}});
        STENCIL_VARIANTS(REGISTER_CUDA_TEST)
#undef REGISTER_CUDA_TEST
        for (const auto &variant : variants) check_variant(variant);
        std::cout << "CUDA automata tests passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
