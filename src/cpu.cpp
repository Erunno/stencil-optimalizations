#include "stencil/implementation.hpp"
#include "stencil/variants.hpp"

#include <chrono>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace stencil {
namespace {

template <typename Evolve>
double measure(Evolve evolve) {
    const auto start = std::chrono::steady_clock::now();
    evolve();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

RunResult run_reference(const Grid &input, Rule rule, Border border, std::size_t iterations) {
    Grid grid;
    const double milliseconds = measure([&] { grid = evolve_reference(input, rule, border, iterations); });
    return {std::move(grid), milliseconds};
}

template <typename Variant, typename Word>
RunResult run_packed(const Grid &input, Rule, Border border, std::size_t iterations) {
    PackedGrid<Word> grid = pack_grid<Word>(input, Variant::rule);
    const double milliseconds = measure([&] { evolve_packed<Variant>(grid, border, iterations); });
    return {unpack_grid(grid), milliseconds};
}

template <typename... Variants>
void add_packed(VariantList<Variants...>, std::vector<Implementation> &implementations) {
    (..., (implementations.push_back({std::string("cpu-packed32:") + Variants::name, "cpu-wall", Variants::rule,
                                      run_packed<Variants, std::uint32_t>}),
           implementations.push_back({std::string("cpu-packed64:") + Variants::name, "cpu-wall", Variants::rule,
                                      run_packed<Variants, std::uint64_t>})));
}

}  // namespace

std::vector<Implementation> cpu_implementations() {
    std::vector<Implementation> implementations{{"cpu", "cpu-wall", std::nullopt, run_reference}};
    add_packed(AllVariants{}, implementations);
    return implementations;
}

}  // namespace stencil
