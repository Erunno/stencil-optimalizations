#pragma once

#include "stencil/packed.hpp"
#include "stencil_programs.hpp"  // generated: the programs and their list, STENCIL_PROGRAMS

#include <cstdint>

// The kernel variants of this build: one per program in the program directory, plus the handwritten ones.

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
// gates of the generated programs into such tables on its own; this one is fused by hand, as a reference. The
// programs that the solver makes of lookup tables (gol/solver-lut3) bring their own lut3 in the generated header.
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

// Algorithm SINGLE-WORD of "Fast Simulation of Conway's Game of Life Using Bitwise Parallel Bulk Computation on a
// GPU" by Fujita, Nakano and Ito: the eight neighbors are added by a tree of adders into a 4-bit count, of which
// the cells with two or three live neighbors are selected. It is the usual handwritten kernel to compare the
// programs with. Their Algorithm DOUBLE-WORD computes two rows at once, see cuda-fujita64 in src/cuda/fujita.cu.
struct GolFujita {
    static constexpr int input_count = 9;
    static constexpr int output_count = 1;

    template <typename Word>
    STENCIL_HOST_DEVICE static void evaluate(const Word *inputs, Word *outputs) {
        // Sums of pairs of neighbors, of two pairs each, and of all of them; the suffix is the bit of the sum.
        const Word ab0 = inputs[1] ^ inputs[2], ab1 = inputs[1] & inputs[2];
        const Word cd0 = inputs[3] ^ inputs[5], cd1 = inputs[3] & inputs[5];
        const Word ef0 = inputs[8] ^ inputs[7], ef1 = inputs[8] & inputs[7];
        const Word gh0 = inputs[6] ^ inputs[4], gh1 = inputs[6] & inputs[4];
        const Word ad0 = ab0 ^ cd0, ad1 = ab1 ^ cd1 ^ (ab0 & cd0), ad2 = ab1 & cd1;
        const Word eh0 = ef0 ^ gh0, eh1 = ef1 ^ gh1 ^ (ef0 & gh0), eh2 = ef1 & gh1;
        const Word ah0 = ad0 ^ eh0;
        const Word carry = ad0 & eh0;
        const Word twos = ad1 ^ eh1;
        const Word ah1 = carry ^ twos;
        const Word four_or_more = ad2 | eh2 | (ad1 & eh1) | (carry & twos);
        const Word two_or_three = ~four_or_more & ah1;
        outputs[0] = (inputs[0] & ~ah0 & two_or_three) | (ah0 & two_or_three);
    }
};

struct HandwrittenGolFujita {
    using Program = GolFujita;
    static constexpr const char *name = "handwritten/gol-fujita";
    static constexpr InputEncoding encoding = InputEncoding::moore;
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
using AllVariants = VariantList<STENCIL_PROGRAMS(STENCIL_VARIANT_TYPE) HandwrittenGolLut3, HandwrittenGolFujita>;
#undef STENCIL_VARIANT_TYPE

}  // namespace stencil
