#include "device.cuh"

#include "stencil/packed.hpp"
#include "stencil/variants.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

// The bit-plane kernels with one thread per word, which loads the words around its own, see packed.hpp.

namespace stencil {
namespace {

template <typename Variant, typename Word>
__global__ void packed_kernel(PackedView<Word> view) {
    const std::uint32_t word = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t row = launch_row();
    if (word >= view.words_per_row || row >= view.height) return;
    packed_step_word<Variant>(view, word_stencil(view, word, row));
}

template <typename Variant, typename Word>
RunResult run_packed(const Grid &input, Rule, Border border, std::size_t iterations) {
    PackedGrid<Word> grid = pack_grid<Word>(input, Variant::rule);
    const Launch launch(grid.words_per_row(), grid.height, dim3(64, 4), 64);
    const double milliseconds =
        iterate_on_device(grid.words, iterations, [&](const Word *from, Word *to, std::size_t remaining) {
            packed_kernel<Variant, Word><<<launch.grid, launch.block>>>(
                packed_view(grid, from, to, border, iterations - remaining));
            return 1;
        });
    return {unpack_grid(grid), milliseconds};
}

template <typename... Variants>
void add_variants(VariantList<Variants...>, std::vector<Implementation> &implementations) {
    (..., (implementations.push_back(
               variant_implementation<Variants>("cuda-packed32:", run_packed<Variants, std::uint32_t>)),
           implementations.push_back(
               variant_implementation<Variants>("cuda-packed64:", run_packed<Variants, std::uint64_t>))));
}

}  // namespace

void add_packed(std::vector<Implementation> &implementations) { add_variants(AllVariants{}, implementations); }

}  // namespace stencil
