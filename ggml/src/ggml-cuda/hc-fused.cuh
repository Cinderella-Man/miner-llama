#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "common-float.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "quantize-types.cuh"

// GGML_CUDA_HC_FUSED (C21, Q439): Flash-Next's (qwen4exp's) hyper-connection read in two kernels, with the previous
// half's write folded in. The chain it replaces, as qwen4exp builds it with the fused DSV4 HC ops:
//
//   [ SIGMOID(inject_prev) -> SCALE -> DSV4_HC_POST(block_out, R, w) ]   the previous half's write (optional)
//     RMS_NORM -> MUL(w_norm) -> MUL_MAT(BF16 down[+inject]) -> SCALE(1/hc) -> SILU -> MUL_MAT(BF16 up)
//     [ MUL_MAT(BF16 inject) -> SCALE(1/hc) ]                            files with a separate inject matrix
//     -> DSV4_HC_PRE (sigmoid gate and mean over the streams)
//
// kernel 1: R' = R + w * block_out on the fly, the per-stream RMS of R', the down (and inject) products of
//           R' * w_norm with the RMS applied per stream; writes only a scratch buffer from the pool
// kernel 2: the up product and the gate and mean; writes R' (when folded), the inject rows and the mixed stream
//
// Values: 0 off (default), 1 on compute 6.1 only, 2 any NVIDIA GPU (tests). 1-8 tokens, BF16 weights, hc = 4,
// n_embd a multiple of 512.

bool ggml_cuda_hc_fused_enabled(int cc);

// Tries the fusion at node i; returns the number of nodes after i that it replaced (0: nothing fused). The caller
// checks that no concurrent streams are in use.
int ggml_cuda_hc_fused_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
