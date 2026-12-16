#pragma once

// Miner Llama's switch readers that both ggml-cuda.cu and fusion.cu read (each translation unit has its own copy and
// reads the environment once)

#include "common-arch.cuh"
#include "common-context.cuh"

#include <cstdlib>

static inline bool ggml_cuda_env_flag(const char * name) {
    const char * env = getenv(name);
    return env != nullptr && std::atoi(env) != 0;
}

static inline int ggml_cuda_env_int(const char * name, int default_value) {
    const char * env = getenv(name);
    return env != nullptr ? std::atoi(env) : default_value;
}

static inline bool ggml_cuda_env_set(const char * name) {
    return getenv(name) != nullptr;
}

static inline bool ggml_cuda_fusion_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_DISABLE_FUSION");
    return disabled;
}

// GGML_CUDA_GDN_FUSE=0 turns off the recurrent-layer fusions (the state read from the cache, the conv window's tail
// write, the gated output norm), so one binary runs both arms; the other fusions stay on
static inline bool ggml_cuda_gdn_fuse_enabled() {
    static const bool enabled = ggml_cuda_env_int("GGML_CUDA_GDN_FUSE", 1) != 0 && !ggml_cuda_fusion_disabled();
    return enabled;
}

// GGML_CUDA_GLU_ALIAS_FUSE=0: a gate/up/GLU whose GLU output reuses the activations' memory is not fused, as upstream
static inline bool ggml_cuda_glu_alias_fuse_enabled() {
    static const bool enabled = ggml_cuda_env_int("GGML_CUDA_GLU_ALIAS_FUSE", 1) != 0;
    return enabled;
}

// GGML_CUDA_MMID_GLU_UNFUSE (C865, Q350's first arm) acts on Pascal cards above compute 6.0 (6.0 never fuses these):
//   unset or 0: the fusions as before;
//   1: a routed experts' gate and up product (MUL_MAT_ID) is not fused with its GLU: two mul_mat_vec_q launches, then
//      the GLU. The shared-expert match (the routed and the shared triple in one launch) needs that fusion, so it is
//      not made either: graph_optimize leaves the shared expert where the model builds it, and it is fused there on
//      its own like a dense FFN's;
//   2: upstream #32239: no fused mul_mat_vec_q at all (cc < GGML_CUDA_CC_VOLTA in ggml_cuda_should_fuse_mul_mat_vec_q).
static inline int ggml_cuda_mmid_glu_unfuse_mode() {
    static const int mode = [] {
        const int m = ggml_cuda_env_int("GGML_CUDA_MMID_GLU_UNFUSE", 0);
        if (m == 1 || m == 2) {
            GGML_LOG_INFO("%s: GGML_CUDA_MMID_GLU_UNFUSE=%d: on compute 6.1 and 6.2, %s\n", __func__, m,
                          m == 1 ? "a routed gate/up/GLU (MUL_MAT_ID) runs unfused; no shared-expert match"
                                 : "no fused mul_mat_vec_q (upstream #32239)");
            return m;
        }
        if (m != 0) {
            GGML_LOG_WARN("%s: GGML_CUDA_MMID_GLU_UNFUSE=%d is not 0, 1 or 2; ignored\n", __func__, m);
        }
        return 0;
    }();
    return mode;
}

// GGML_CUDA_MMID_GLU_UNFUSE=1 on the current device: no routed gate/up/GLU fusion
static inline bool ggml_cuda_mmid_glu_unfused_here() {
    return ggml_cuda_mmid_glu_unfuse_mode() == 1 &&
           ggml_cuda_info().devices[ggml_cuda_get_device()].cc < GGML_CUDA_CC_VOLTA;
}

// Miner Llama: upstream b13338's one-thread-per-row soft_max and sum_rows for rows of at most 8 values (#33187) only with
// GGML_CUDA_SHORT_ROWS=1: they sum in another order than the warp kernels (Flash-Next's hyper-connection weights are
// rows of 4), which changes a release file's replies on a P106
static inline bool ggml_cuda_short_rows_enabled() {
    static const bool enabled = ggml_cuda_env_int("GGML_CUDA_SHORT_ROWS", 0) != 0;
    return enabled;
}

// Miner Llama: upstream b13338's fusion of the hyper-connection pre/post weights (MUL, ADD, SIGMOID, SCALE; #34052) and the
// HC_PRE that computes them itself (#34207) only with GGML_CUDA_HC_UP_FUSE=1
static inline bool ggml_cuda_hc_up_fuse_enabled() {
    static const bool enabled = ggml_cuda_env_int("GGML_CUDA_HC_UP_FUSE", 0) != 0;
    return enabled;
}
