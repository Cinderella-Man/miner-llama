#pragma once

// GGML_CUDA_MMQ_IQ2_PRMT (Miner Llama, C1189, Q1927): the MMQ tile loaders of IQ2_XXS, IQ2_XS and IQ2_S decode each 8
// weights' grid values and signs with PRMT, as C1138's multi-token kernels do (mmvq-pascal-mtok-iq2_xxs-fast.cu), and
// write the same int8 values as upstream's loaders, which form 0xFF sign masks with __vcmpne4 and apply them with XOR
// and __vsub4 (several instructions each on compute 6.1) and, for IQ2_XXS and IQ2_XS, broadcast the signs with a 32-bit
// multiply (three XMAD on Pascal). Included only by the translation units that define GGML_CUDA_MMQ_IQ2_PRMT_TU
// (template-instances/mmq-instance-iq2prmt-*.cu and mmq-instance-j64i64-iq2prmt-iq2_xxs.cu); in every other one the
// loaders are upstream's, unchanged. mmq.cu sends the three types' prompt products to those kernels when the switch is on.
//
// A weight's int8 is byte (code + 4 sign) of the pair {8, 25, 43, 0, -8, -25, -43, 0}, code 0, 1, 2 its grid value:
//   - The codes: one word per grid entry (mmq-iq2-prmt-codes.cuh), each weight's code in a nibble, in the order
//     PI = (0, 1, 4, 5, 2, 3, 6, 7): nibble n is weight PI[n].
//   - The signs: the 8 sign bits' pairs (0, 1), (4, 5), (2, 3), (6, 7) go to bits 0 and 1 of nibbles 0 to 3 with one
//     shift and one AND (for IQ2_XXS and IQ2_XS the eighth sign, the parity of the other seven, with a POPC and a BFI);
//     one PRMT over a 4-entry byte table puts each pair's two signs at bit 2 of two nibbles, again in the order PI.
//   - The 4-byte reorder PRMT 0x3120 turns (codes | signs) into natural order, nibble j weight j, and one PRMT per
//     4 weights reads their int8 values from the pair: weights 0 to 3 from nibbles 0 to 3, weights 4 to 7 from 4 to 7.

#include <cstdint>

#include "mmq-iq2-prmt-codes.cuh"

static constexpr uint32_t GGML_CUDA_IQ2_PRMT_POS   = 0x002b1908u; // bytes 8, 25, 43, 0: the grid values by code
static constexpr uint32_t GGML_CUDA_IQ2_PRMT_NEG   = 0x00d5e7f8u; // -8, -25, -43, 0
static constexpr uint32_t GGML_CUDA_IQ2_PRMT_SGN   = 0x44400400u; // two sign bits (index b0 + 2 b1) -> bit 2 of two nibbles
static constexpr uint32_t GGML_CUDA_IQ2_PRMT_ORDER = 0x3120u;     // the bytes of nibble order PI in natural order

static __device__ __forceinline__ uint32_t ggml_cuda_iq2_prmt(const uint32_t a, const uint32_t b, const uint32_t c) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// 8 sign bits (bit j: weight j) -> the pairs (0, 1), (4, 5), (2, 3), (6, 7) in bits 0 and 1 of nibbles 0 to 3 (IQ2_S)
static __device__ __forceinline__ uint32_t ggml_cuda_iq2_prmt_pairs8(const uint32_t s8) {
    return (s8 | (s8 << 6)) & 0x3333u;
}

// 7 sign bits (bits 0 to 6 only; weight 7's sign is their parity, as ksigns_iq2xs has it) -> the same (IQ2_XXS, IQ2_XS)
static __device__ __forceinline__ uint32_t ggml_cuda_iq2_prmt_pairs7(const uint32_t s7) {
    uint32_t d;
    asm("bfi.b32 %0, %1, %2, %3, %4;" : "=r"(d) : "r"((uint32_t) __popc(s7)), "r"((s7 | (s7 << 6)) & 0x3333u), "r"(13u), "r"(1u));
    return d;
}

// codes: the grid entry's word of mmq-iq2-prmt-codes.cuh; pairs: from ggml_cuda_iq2_prmt_pairs8/7. lo and hi: the int8
// values of weights 0 to 3 and 4 to 7, as upstream's loaders write them.
static __device__ __forceinline__ void ggml_cuda_iq2_prmt_decode(const uint32_t codes, const uint32_t pairs, int & lo, int & hi) {
    const uint32_t sg = ggml_cuda_iq2_prmt(GGML_CUDA_IQ2_PRMT_SGN, 0, pairs);                // bit 2 of nibble n: sign of PI[n]
    const uint32_t s  = ggml_cuda_iq2_prmt(codes | sg, 0, GGML_CUDA_IQ2_PRMT_ORDER);         // nibble j: weight j
    lo = (int) ggml_cuda_iq2_prmt(GGML_CUDA_IQ2_PRMT_POS, GGML_CUDA_IQ2_PRMT_NEG, s);
    hi = (int) ggml_cuda_iq2_prmt(GGML_CUDA_IQ2_PRMT_POS, GGML_CUDA_IQ2_PRMT_NEG, s >> 16);
}
