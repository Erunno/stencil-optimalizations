#include "stencil/automata.hpp"
#include "stencil/benchmark.hpp"
#include "stencil/gol_warp.hpp"
#include "stencil/packed.hpp"
#include "variants.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace stencil {
namespace {

void check_cuda(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

template <typename Value>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(Value)) {
            throw std::overflow_error("CUDA buffer is too large");
        }
        check_cuda(cudaMalloc(reinterpret_cast<void **>(&data_), count * sizeof(Value)), "cudaMalloc");
    }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    ~DeviceBuffer() { if (data_ != nullptr) cudaFree(data_); }
    Value *get() const { return data_; }

private:
    Value *data_ = nullptr;
};

class Event {
public:
    Event() { check_cuda(cudaEventCreate(&event_), "cudaEventCreate"); }
    Event(const Event &) = delete;
    Event &operator=(const Event &) = delete;
    ~Event() { if (event_ != nullptr) cudaEventDestroy(event_); }
    cudaEvent_t get() const { return event_; }

private:
    cudaEvent_t event_ = nullptr;
};

template <typename Launch>
double measure_cuda(std::size_t iterations, Launch launch) {
    Event start;
    Event end;
    check_cuda(cudaEventRecord(start.get()), "cudaEventRecord(start)");
    for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
        launch();
        check_cuda(cudaGetLastError(), "CUDA kernel launch");
    }
    check_cuda(cudaEventRecord(end.get()), "cudaEventRecord(end)");
    check_cuda(cudaEventSynchronize(end.get()), "cudaEventSynchronize");
    float milliseconds = 0;
    check_cuda(cudaEventElapsedTime(&milliseconds, start.get(), end.get()), "cudaEventElapsedTime");
    return milliseconds;
}

unsigned int block_count(std::size_t work, unsigned int threads) {
    const std::size_t blocks = (work - 1) / threads + 1;
    if (blocks > std::numeric_limits<unsigned int>::max()) {
        throw std::overflow_error("CUDA grid is too large");
    }
    return static_cast<unsigned int>(blocks);
}

template <Border border>
__global__ void naive_kernel(const std::uint32_t *input, std::uint32_t *output, std::size_t width,
                             std::size_t height, Rule rule) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= width * height) return;
    const auto column = static_cast<std::int64_t>(index % width);
    const auto row = static_cast<std::int64_t>(index / width);
    const auto signed_width = static_cast<std::int64_t>(width);
    const auto signed_height = static_cast<std::int64_t>(height);
    constexpr int offsets_x[9]{0, -1, 0, 1, -1, 1, -1, 0, 1};
    constexpr int offsets_y[9]{0, -1, -1, -1, 0, 0, 1, 1, 1};
    std::uint32_t neighbors[9]{};
    for (int position = 0; position < 9; ++position) {
        auto neighbor_x = column + offsets_x[position];
        auto neighbor_y = row + offsets_y[position];
        if constexpr (border == Border::wrap) {
            if (neighbor_x < 0) neighbor_x += signed_width;
            if (neighbor_x >= signed_width) neighbor_x -= signed_width;
            if (neighbor_y < 0) neighbor_y += signed_height;
            if (neighbor_y >= signed_height) neighbor_y -= signed_height;
        }
        if (neighbor_x >= 0 && neighbor_x < signed_width && neighbor_y >= 0 && neighbor_y < signed_height) {
            neighbors[position] = input[static_cast<std::size_t>(neighbor_y) * width +
                                        static_cast<std::size_t>(neighbor_x)];
        }
    }
    output[index] = next_cell(rule, neighbors);
}

template <Border border>
RunResult run_naive(const Grid &grid, Rule rule, std::size_t iterations) {
    constexpr unsigned int threads = 256;
    const auto blocks = block_count(grid.cells.size(), threads);
    DeviceBuffer<std::uint32_t> first(grid.cells.size());
    DeviceBuffer<std::uint32_t> second(grid.cells.size());
    check_cuda(cudaMemcpy(first.get(), grid.cells.data(), grid.cells.size() * sizeof(std::uint32_t), cudaMemcpyHostToDevice),
               "cudaMemcpy(input)");
    auto *input = first.get();
    auto *output = second.get();
    const double milliseconds = measure_cuda(iterations, [&] {
        naive_kernel<border><<<blocks, threads>>>(input, output, grid.width, grid.height, rule);
        std::swap(input, output);
    });
    Grid result{grid.width, grid.height, std::vector<std::uint32_t>(grid.cells.size())};
    check_cuda(cudaMemcpy(result.cells.data(), input, result.cells.size() * sizeof(std::uint32_t), cudaMemcpyDeviceToHost),
               "cudaMemcpy(output)");
    return {std::move(result), milliseconds};
}

template <typename Program, typename Word, InputEncoding encoding, Automaton automaton,
          std::uint32_t states, Border border>
__global__ void packed_kernel(PackedView<Word> view) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= view.words_per_row * view.height) return;
    packed_step_word<Program, Word, encoding, automaton, states, border>(
        view, index % view.words_per_row, index / view.words_per_row);
}

template <typename Word, Border border>
__device__ Word warp_load_word(const PackedView<Word> &view, std::int64_t column, std::int64_t row) {
    const auto columns = static_cast<std::int64_t>(view.words_per_row);
    const auto rows = static_cast<std::int64_t>(view.height);
    if constexpr (border == Border::wrap) {
        if (column < 0 || column >= columns) {
            column %= columns;
            if (column < 0) column += columns;
        }
        if (row < 0) row += rows;
        if (row >= rows) row -= rows;
    } else if (column < 0 || column >= columns || row < 0 || row >= rows) {
        return 0;
    }
    Word value = view.input[static_cast<std::size_t>(row) * view.words_per_row + static_cast<std::size_t>(column)];
    if (static_cast<std::size_t>(column) + 1 == view.words_per_row) value &= tail_mask<Word>(view.width);
    return value;
}

template <typename Word, bool left>
__device__ Word warp_neighbor(Word value) {
    const auto low = static_cast<unsigned int>(value);
    const auto shifted_low = left ? __shfl_up_sync(0xffffffffU, low, 1) : __shfl_down_sync(0xffffffffU, low, 1);
    if constexpr (sizeof(Word) == 8) {
        const auto high = static_cast<unsigned int>(value >> 32);
        const auto shifted_high = left ? __shfl_up_sync(0xffffffffU, high, 1) : __shfl_down_sync(0xffffffffU, high, 1);
        return static_cast<Word>(shifted_low) | (static_cast<Word>(shifted_high) << 32);
    }
    return static_cast<Word>(shifted_low);
}

template <typename Program, typename Word, Border border>
__global__ void gol_warp_kernel(PackedView<Word> view, std::size_t tiles_per_row) {
    static_assert(Program::input_count == 7 && Program::output_count == 1);
    const std::size_t row = static_cast<std::size_t>(blockIdx.x) / tiles_per_row;
    const auto tile = static_cast<std::int64_t>(static_cast<std::size_t>(blockIdx.x) % tiles_per_row);
    const auto column = tile * 30 + static_cast<std::int64_t>(threadIdx.x) - 1;
    const auto signed_row = static_cast<std::int64_t>(row);
    const Word top = warp_load_word<Word, border>(view, column, signed_row - 1);
    const Word center = warp_load_word<Word, border>(view, column, signed_row);
    const Word bottom = warp_load_word<Word, border>(view, column, signed_row + 1);
    const Word vertical = top ^ bottom;
    const Word column_low = vertical ^ center;
    const Word column_high = (top & bottom) | (vertical & center);
    const Word left_low = warp_neighbor<Word, true>(column_low);
    const Word left_high = warp_neighbor<Word, true>(column_high);
    const Word right_low = warp_neighbor<Word, false>(column_low);
    const Word right_high = warp_neighbor<Word, false>(column_high);
    Word inputs[7];
    Word output[1];
    gol_warp_inputs(top, center, bottom, left_low, left_high, right_low, right_high,
                    column == 0, column == static_cast<std::int64_t>(view.words_per_row) - 1,
                    border == Border::wrap, view.width, inputs);
    Program::template evaluate<Word>(inputs, output);
    if (threadIdx.x > 0 && threadIdx.x < 31 && column >= 0 &&
        column < static_cast<std::int64_t>(view.words_per_row)) {
        if (static_cast<std::size_t>(column) + 1 == view.words_per_row) output[0] &= tail_mask<Word>(view.width);
        view.output[row * view.words_per_row + static_cast<std::size_t>(column)] = output[0];
    }
}

template <typename Program, typename Word, InputEncoding encoding, Automaton automaton,
          std::uint32_t states, Border border>
RunResult run_generated(const Grid &grid, std::size_t iterations) {
    constexpr unsigned int threads = 256;
    constexpr bool use_warp = automaton == Automaton::life && encoding == InputEncoding::compressed_moore;
    const Rule rule{automaton, states};
    const auto host_input = pack_grid<Word>(grid, rule);
    const std::size_t words_per_row = (grid.width - 1) / (sizeof(Word) * 8) + 1;
    const std::size_t tiles_per_row = (words_per_row - 1) / 30 + 1;
    const auto blocks = use_warp ? block_count(tiles_per_row * grid.height, 1)
                                 : block_count(words_per_row * grid.height, threads);
    DeviceBuffer<Word> first(host_input.size());
    DeviceBuffer<Word> second(host_input.size());
    check_cuda(cudaMemcpy(first.get(), host_input.data(), host_input.size() * sizeof(Word), cudaMemcpyHostToDevice),
               "cudaMemcpy(packed input)");
    auto *input = first.get();
    auto *output = second.get();
    const double milliseconds = measure_cuda(iterations, [&] {
        const PackedView<Word> view{input, output, grid.width, grid.height, words_per_row};
        if constexpr (use_warp) {
            gol_warp_kernel<Program, Word, border><<<blocks, 32>>>(view, tiles_per_row);
        } else {
            packed_kernel<Program, Word, encoding, automaton, states, border><<<blocks, threads>>>(view);
        }
        std::swap(input, output);
    });
    std::vector<Word> host_output(host_input.size());
    check_cuda(cudaMemcpy(host_output.data(), input, host_output.size() * sizeof(Word), cudaMemcpyDeviceToHost),
               "cudaMemcpy(packed output)");
    return {unpack_grid(host_output, grid.width, grid.height, rule), milliseconds};
}

template <typename Program, typename Word, InputEncoding encoding, Automaton automaton, std::uint32_t states>
RunResult run_generated_border(const Grid &grid, Border border, std::size_t iterations) {
    if (border == Border::wrap) {
        return run_generated<Program, Word, encoding, automaton, states, Border::wrap>(grid, iterations);
    }
    return run_generated<Program, Word, encoding, automaton, states, Border::zero>(grid, iterations);
}

}  // namespace

RunResult run_cuda(std::string_view implementation, const Grid &input, Rule rule, Border border,
                   std::size_t iterations) {
    validate_grid(input, rule);
    if (implementation == "cuda-naive") {
        return border == Border::wrap ? run_naive<Border::wrap>(input, rule, iterations)
                                      : run_naive<Border::zero>(input, rule, iterations);
    }
    if (implementation == "cuda-lut3-32" || implementation == "cuda-lut3-64") {
        if (rule.automaton != Automaton::life || rule.states != 2) {
            throw std::invalid_argument("LUT3 implementation requires the Life rule");
        }
        int device = 0;
        check_cuda(cudaGetDevice(&device), "cudaGetDevice");
        cudaDeviceProp properties{};
        check_cuda(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
        if (properties.major < 5) throw std::runtime_error("LUT3 requires compute capability 5.0 or newer");
        if (implementation == "cuda-lut3-32") {
            return run_generated_border<GoLLut3, std::uint32_t, InputEncoding::compressed_moore,
                                        Automaton::life, 2>(input, border, iterations);
        }
        return run_generated_border<GoLLut3, std::uint64_t, InputEncoding::compressed_moore,
                                    Automaton::life, 2>(input, border, iterations);
    }
#define DISPATCH_CUDA(identifier, variant_name, dataset, variant_states) \
    if (implementation == "cuda-packed32:" variant_name) { \
        if (rule.automaton != dataset_automaton(dataset) || rule.states != variant_states) \
            throw std::invalid_argument("CUDA implementation does not match the selected rule"); \
        return run_generated_border<stencil_generated::Rule_##identifier, std::uint32_t, dataset_encoding(dataset), \
                                    dataset_automaton(dataset), variant_states>(input, border, iterations); } \
    if (implementation == "cuda-packed64:" variant_name) { \
        if (rule.automaton != dataset_automaton(dataset) || rule.states != variant_states) \
            throw std::invalid_argument("CUDA implementation does not match the selected rule"); \
        return run_generated_border<stencil_generated::Rule_##identifier, std::uint64_t, dataset_encoding(dataset), \
                                    dataset_automaton(dataset), variant_states>(input, border, iterations); }
    STENCIL_VARIANTS(DISPATCH_CUDA)
#undef DISPATCH_CUDA
    throw std::invalid_argument("Unknown CUDA implementation: " + std::string(implementation));
}

std::string cuda_device_name() {
    int device = 0;
    check_cuda(cudaGetDevice(&device), "cudaGetDevice");
    cudaDeviceProp properties{};
    check_cuda(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
    int runtime_version = 0;
    check_cuda(cudaRuntimeGetVersion(&runtime_version), "cudaRuntimeGetVersion");
    return std::string(properties.name) + " (sm_" + std::to_string(properties.major) +
            std::to_string(properties.minor) + ", CUDA runtime " + std::to_string(runtime_version) +
            ", toolkit " + std::to_string(CUDART_VERSION) + ")";
}

}  // namespace stencil
