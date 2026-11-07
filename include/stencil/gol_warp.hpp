#pragma once

#include "stencil/automata.hpp"

#include <cstddef>
#include <cstdint>

namespace stencil {

template <typename Word>
STENCIL_HOST_DEVICE void gol_warp_inputs(Word top, Word center, Word bottom, Word left_low, Word left_high,
                                         Word right_low, Word right_high, bool first_word, bool last_word,
                                         bool wrap, std::size_t width, Word *inputs) {
    constexpr std::size_t word_bits = sizeof(Word) * 8;
    const auto last_bit = (width - 1) % word_bits;
    const Word vertical_low = top ^ bottom;
    const Word vertical_high = top & bottom;
    const Word column_low = vertical_low ^ center;
    const Word column_high = vertical_high | (vertical_low & center);
    const auto left_shift = first_word && wrap ? last_bit : word_bits - 1;
    const auto right_shift = last_word && wrap ? last_bit : word_bits - 1;
    inputs[0] = (column_low << 1) | ((left_low >> left_shift) & Word{1});
    inputs[1] = (column_high << 1) | ((left_high >> left_shift) & Word{1});
    inputs[2] = vertical_low;
    inputs[3] = vertical_high;
    inputs[4] = (column_low >> 1) | ((right_low & Word{1}) << right_shift);
    inputs[5] = (column_high >> 1) | ((right_high & Word{1}) << right_shift);
    inputs[6] = center;
}

template <unsigned int table>
STENCIL_HOST_DEVICE inline std::uint32_t lut3(std::uint32_t first, std::uint32_t second, std::uint32_t third) {
#ifdef __CUDA_ARCH__
    std::uint32_t result;
    asm("lop3.b32 %0, %1, %2, %3, %4;"
        : "=r"(result)
        : "r"(first), "r"(second), "r"(third), "n"(table));
    return result;
#else
    std::uint32_t result = 0;
    for (unsigned int row = 0; row < 8; ++row) {
        if ((table & (1U << row)) != 0) {
            result |= ((row & 4U) ? first : ~first) & ((row & 2U) ? second : ~second) &
                      ((row & 1U) ? third : ~third);
        }
    }
    return result;
#endif
}

struct GoLLut3 {
    static constexpr int input_count = 7;
    static constexpr int output_count = 1;

    STENCIL_HOST_DEVICE static std::uint32_t evaluate32(const std::uint32_t *inputs) {
        const auto gate18 = lut3<0x96>(inputs[0], inputs[2], inputs[4]);
        const auto gate8 = lut3<0xd4>(inputs[0], inputs[4], gate18);
        const auto gate11 = lut3<0xfc>(inputs[3], gate8, gate18);
        const auto gate9 = lut3<0x16>(inputs[1], inputs[5], gate11);
        const auto gate10 = lut3<0x2a>(inputs[0], inputs[3], inputs[6]);
        return lut3<0xe0>(gate9, gate18, gate10);
    }

    template <typename Word>
    STENCIL_HOST_DEVICE static void evaluate(const Word *inputs, Word *outputs) {
        static_assert(sizeof(Word) == 4 || sizeof(Word) == 8);
        std::uint32_t lower[7];
        for (int index = 0; index < 7; ++index) lower[index] = static_cast<std::uint32_t>(inputs[index]);
        outputs[0] = static_cast<Word>(evaluate32(lower));
        if constexpr (sizeof(Word) == 8) {
            std::uint32_t upper[7];
            for (int index = 0; index < 7; ++index) upper[index] = static_cast<std::uint32_t>(inputs[index] >> 32);
            outputs[0] |= static_cast<Word>(evaluate32(upper)) << 32;
        }
    }
};

}  // namespace stencil
