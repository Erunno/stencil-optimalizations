#pragma once

#include "stencil/packed.hpp"
#include "stencil_programs.hpp"  // generated: the programs and their list, STENCIL_PROGRAMS

#include <cstdint>

// The kernel variants of this build: one per program in the program directory, plus a handwritten one.

namespace stencil {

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

// Life as six three-input lookup tables, the instruction that GPUs execute. The compiler fuses the two-input
// gates of the generated programs into such tables on its own; this one is fused by hand, as a reference.
struct GolLut3 {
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
        std::uint32_t half[7];
        for (int index = 0; index < 7; ++index) half[index] = static_cast<std::uint32_t>(inputs[index]);
        outputs[0] = static_cast<Word>(evaluate32(half));
        if constexpr (sizeof(Word) == 8) {
            for (int index = 0; index < 7; ++index) half[index] = static_cast<std::uint32_t>(inputs[index] >> 32);
            outputs[0] |= static_cast<Word>(evaluate32(half)) << 32;
        }
    }
};

struct HandwrittenGolLut3 {
    using Program = GolLut3;
    static constexpr const char *name = "handwritten/gol-lut3";
    static constexpr InputEncoding encoding = InputEncoding::compressed_moore;
    static constexpr Rule rule{Automaton::life, 2};
};

#define STENCIL_DECLARE_VARIANT(identifier, variant_name, dataset, state_count) \
    struct Variant_##identifier { \
        using Program = stencil_generated::Rule_##identifier; \
        static constexpr const char *name = variant_name; \
        static constexpr InputEncoding encoding = dataset_encoding(dataset); \
        static constexpr Rule rule{dataset_automaton(dataset), state_count}; \
    };
STENCIL_PROGRAMS(STENCIL_DECLARE_VARIANT)
#undef STENCIL_DECLARE_VARIANT

template <typename... Variants>
struct VariantList {};

#define STENCIL_VARIANT_TYPE(identifier, variant_name, dataset, state_count) Variant_##identifier,
using AllVariants = VariantList<STENCIL_PROGRAMS(STENCIL_VARIANT_TYPE) HandwrittenGolLut3>;
#undef STENCIL_VARIANT_TYPE

}  // namespace stencil
