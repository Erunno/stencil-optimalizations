#pragma once

#include "stencil/automata.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace stencil {

struct RunResult {
    Grid grid;
    double milliseconds;  // the time spent in the iterations, without setup and transfers
};

struct Implementation {
    std::string name;
    std::string_view timer;    // what the time is measured with: "cpu-wall" or "cuda-events"
    std::optional<Rule> rule;  // the rule it implements, unless it implements all of them
    RunResult (*run)(const Grid &input, Rule rule, Border border, std::size_t iterations);
};

std::vector<Implementation> cpu_implementations();

#ifdef STENCIL_HAS_CUDA
std::vector<Implementation> cuda_implementations();
std::string cuda_device_name();
#endif

inline std::vector<Implementation> all_implementations() {
    std::vector<Implementation> implementations = cpu_implementations();
#ifdef STENCIL_HAS_CUDA
    for (auto &implementation : cuda_implementations()) implementations.push_back(std::move(implementation));
#endif
    return implementations;
}

}  // namespace stencil
