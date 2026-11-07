#pragma once

#include "stencil/automata.hpp"

#include <cstddef>
#include <string>
#include <string_view>

namespace stencil {

struct RunResult {
    Grid grid;
    double milliseconds;
};

#if STENCIL_HAS_CUDA
RunResult run_cuda(std::string_view implementation, const Grid &input, Rule rule, Border border,
                   std::size_t iterations);
std::string cuda_device_name();
#endif

}  // namespace stencil
