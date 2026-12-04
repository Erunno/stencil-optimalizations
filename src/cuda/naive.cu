#include "device.cuh"

#include "stencil/automata.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

// The baseline: the scalar rule with one thread per cell and a 32-bit state per cell.

namespace stencil {
namespace {

__global__ void naive_kernel(const std::uint32_t *input, std::uint32_t *output, std::uint32_t width,
                             std::uint32_t height, Rule rule, bool wrap, bool odd_step) {
    const std::uint32_t column = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t row = launch_row();
    if (column >= width || row >= height) return;
    constexpr int offsets_x[9]{0, -1, 0, 1, -1, 1, -1, 0, 1};
    constexpr int offsets_y[9]{0, -1, -1, -1, 0, 0, 1, 1, 1};
    std::uint32_t neighbors[9]{};
    for (int position = 0; position < 9; ++position) {
        // Unsigned arithmetic turns the positions before the first row or column into ones behind the last.
        std::uint32_t neighbor_x = column + static_cast<std::uint32_t>(offsets_x[position]);
        std::uint32_t neighbor_y = row + static_cast<std::uint32_t>(offsets_y[position]);
        if (wrap) {
            if (neighbor_x >= width) neighbor_x = offsets_x[position] < 0 ? width - 1 : 0;
            if (neighbor_y >= height) neighbor_y = offsets_y[position] < 0 ? height - 1 : 0;
        }
        if (neighbor_x < width && neighbor_y < height) {
            neighbors[position] = input[static_cast<std::size_t>(neighbor_y) * width + neighbor_x];
        }
    }
    output[static_cast<std::size_t>(row) * width + column] =
        next_cell(rule, neighbors, {odd_step, column % 2 != 0, row % 2 != 0});
}

RunResult run_naive(const Grid &input, Rule rule, Border border, std::size_t iterations) {
    validate_grid(input, rule);
    Grid grid = input;
    const Launch launch(grid.width, grid.height, dim3(32, 8), 32);
    const double milliseconds =
        iterate_on_device(grid.cells, iterations, [&](const auto *from, auto *to, std::size_t remaining) {
            naive_kernel<<<launch.grid, launch.block>>>(from, to, static_cast<std::uint32_t>(grid.width),
                                                        static_cast<std::uint32_t>(grid.height), rule,
                                                        border == Border::wrap, (iterations - remaining) % 2 != 0);
            return 1;
        });
    return {std::move(grid), milliseconds};
}

}  // namespace

void add_naive(std::vector<Implementation> &implementations) {
    implementations.push_back({"cuda-naive", "cuda-events", std::nullopt, run_naive});
}

}  // namespace stencil
