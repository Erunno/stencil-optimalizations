#include "device.cuh"

#include "stencil/variants.hpp"
#include "stencil/warp.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

// The warp layout of the bit-plane kernels, see warp.hpp: one thread per word, which gets the neighbor counts across
// the word boundaries from the adjacent threads of its warp.

namespace stencil {
namespace {

// A row of a block is one warp; its first and last thread only supply the counts of the words next to the 30 words
// that the warp computes.
constexpr unsigned int warp_words = warp_size - 2;

template <typename Variant, typename Word>
__global__ void warp_kernel(PackedView<Word> view) {
    constexpr int bits = variant_bits<Variant>;
    constexpr unsigned int all_lanes = 0xffffffffU;
    const std::uint32_t row = launch_row();
    if (row >= view.height) return;
    // The first thread of a row is at the word before the row, which the unsigned index wraps around to.
    const std::uint32_t word = blockIdx.x * warp_words + threadIdx.x - 1;
    Word cells[3][bits];
    load_column<Variant>(view, word, row, cells);
    const ColumnCounts<Word> own = column_counts<Variant>(cells);
    const Count<Word> left{__shfl_up_sync(all_lanes, own.all.low, 1), __shfl_up_sync(all_lanes, own.all.high, 1)};
    const Count<Word> right{__shfl_down_sync(all_lanes, own.all.low, 1),
                            __shfl_down_sync(all_lanes, own.all.high, 1)};
    if (threadIdx.x == 0 || threadIdx.x == warp_size - 1 || word >= view.words_per_row) return;
    Word inputs[6 + bits];
    Word outputs[bits];
    exchanged_inputs<Variant>(view, word, own, left, right, cells[1], inputs);
    Variant::Program::template evaluate<Word>(inputs, outputs);
    const Word mask = word + 1 == view.words_per_row ? view.tail_mask : static_cast<Word>(~Word{0});
    Word *output = view.output + static_cast<std::size_t>(row) * view.words_per_row + word;
    for (int plane = 0; plane < bits; ++plane) output[plane * view.plane_words] = outputs[plane] & mask;
}

template <typename Variant, typename Word>
RunResult run_warp(const Grid &input, Rule, Border border, std::size_t iterations) {
    PackedGrid<Word> grid = pack_grid<Word>(input, Variant::rule);
    const Launch launch(grid.words_per_row(), grid.height, dim3(warp_size, 8), warp_words);
    const double milliseconds =
        iterate_on_device(grid.words, iterations, [&](const Word *from, Word *to, std::size_t) {
            warp_kernel<Variant, Word><<<launch.grid, launch.block>>>(packed_view(grid, from, to, border));
            return 1;
        });
    return {unpack_grid(grid), milliseconds};
}

template <typename Variant>
void add_variant(std::vector<Implementation> &implementations) {
    if constexpr (supports_warp_layout<Variant>) {
        implementations.push_back(variant_implementation<Variant>("cuda-warp32:", run_warp<Variant, std::uint32_t>));
        implementations.push_back(variant_implementation<Variant>("cuda-warp64:", run_warp<Variant, std::uint64_t>));
    }
}

template <typename... Variants>
void add_variants(VariantList<Variants...>, std::vector<Implementation> &implementations) {
    (..., add_variant<Variants>(implementations));
}

}  // namespace

void add_warp(std::vector<Implementation> &implementations) { add_variants(AllVariants{}, implementations); }

}  // namespace stencil
