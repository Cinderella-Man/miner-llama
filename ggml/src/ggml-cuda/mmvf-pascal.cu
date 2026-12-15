#include "mmvf-pascal.cuh"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include "mmvf-pascal-impl.cuh"

// How the launch shape is chosen (G lanes per row group, R rows per group; 4 warps per block):
//   - G from the row width: the smallest of 8, 32 and 128 that leaves each lane at most 16 chunks of 8 weights
//     (K = 320: 8 lanes, 5 chunks each; K = 2,560: 32 lanes; K = 10,240: 128 lanes, 10 chunks each).
//   - R rows per group: 4 for 1 to 4 tokens, 8 for 5 to 8 (each activation load then serves 8 rows, which keeps the
//     activation loads at most 2 per weight load), lowered while the grid has fewer than 4 blocks per SM; if one row
//     per group still leaves too few blocks, G grows so that a few rows are spread over more lanes (K = 2,560 with
//     48 rows: 128 lanes). At 2 tokens and R = 4 a P106 runs the 320- and 10,240-wide projections as fast as at one
//     (R16); at 3 and 4 tokens the earlier rule's R = 2 cost 1.2-1.5x.
//   - 3 and 4 tokens (Q611, from R16's sweep on a P106): at most 32 lanes from the width, and a grid short of blocks
//     gets more lanes before fewer rows. At R = 2 the 10,240-wide rows ran 50.7 / 58.5 us at G = 32 against
//     59.4 / 70.0 at G = 128 (3 / 4 tokens; the 4 warps of a 32-lane block read the same activations), and the
//     2,560 x 48 alpha and beta 4.4 / 4.9 at G = 128, R = 2 against 5.6 / 7.3 at R = 1.
// On the P106-090 (5 SMs) this gives Flash-Next's 320 x 10,240 projections G = 8, R = 4 (160 blocks), 10,240 x 320
// G = 128, R = 4 (80 blocks; at 3-4 tokens G = 32, R = 4, 20 blocks), 10,240 x 4 G = 128, R = 1, 2,560 x 512 G = 32,
// R = 4 and 2,560 x 48 G = 128, R = 1 (at 3-4 tokens R = 2).

#define MMVF_PASCAL_MAX_COLS 8

namespace {

struct mmvfp_params {
    const uint4  * x;
    const float4 * y;
    const float  * bias;
    float        * dst;
    int            nrows;
    int            nchunks;
    int            stride_row;      // in 16-byte chunks
    int            stride_col_y4;   // in float4
    int            stride_col_dst;  // in floats
};

static int mmvfp_env_int(const char * name, const int def) {
    const char * env = getenv(name);
    return env ? atoi(env) : def;
}

static int mmvfp_mode() {
    static const int mode = mmvfp_env_int("GGML_CUDA_MMVF_PASCAL", 1);
    return mode;
}

// GGML_CUDA_MMVF_PASCAL_NSM=n: the SM count the launch shape is chosen for (0: the device's)
static int mmvfp_nsm_override() {
    static const int nsm = mmvfp_env_int("GGML_CUDA_MMVF_PASCAL_NSM", 0);
    return nsm;
}

// GGML_CUDA_MMVF_PASCAL_SHAPE=G,R: a forced launch shape, {0, 0} if unset
static const int * mmvfp_forced_shape() {
    static const int * shape = [] {
        static int gr[2] = { 0, 0 };
        const char * env = getenv("GGML_CUDA_MMVF_PASCAL_SHAPE");
        if (env && sscanf(env, "%d,%d", &gr[0], &gr[1]) == 2) {
            if ((gr[0] != 8 && gr[0] != 32 && gr[0] != 128) || (gr[1] != 1 && gr[1] != 2 && gr[1] != 4 && gr[1] != 8)) {
                GGML_LOG_WARN("%s: GGML_CUDA_MMVF_PASCAL_SHAPE=%s ignored: G must be 8, 32 or 128 and R 1, 2, 4 or 8\n",
                              __func__, env);
                gr[0] = gr[1] = 0;
            }
        }
        return gr;
    }();
    return shape;
}

// GGML_CUDA_MMVF_PASCAL_RULE: the launch-shape rule, 2 (default) as below, 1 without the 3-4 token rule (C84, Q611), 0 also
// with R <= 2 at 3-4 tokens (the first kernel's rule, C54)
static int mmvfp_rule() {
    static const int rule = mmvfp_env_int("GGML_CUDA_MMVF_PASCAL_RULE", 2);
    return rule;
}

// GGML_CUDA_MMVF_PASCAL_EXACT=1 (C750, Q1325): every product of 2 to 4 tokens adds each row in the order of one token.
// Where the 3-4 token rule gives 32 lanes and one token 128 (on a P106-090 the 10,240-wide hyper-connection products),
// mul_mat_vec_bf16_pascal_x4p takes it: the 128-lane order with the 32-lane shape's loads; =2: mul_mat_vec_bf16_pascal_x4,
// the same order with the four chains interleaved. Where the two shapes' lane counts differ otherwise (on cards of more
// SMs: 128 lanes at 3-4 tokens against 32 at one), the product takes its one-token shape. 0 (default): the rule alone,
// whose 3-4 token shapes may add in another order. A forced shape (GGML_CUDA_MMVF_PASCAL_SHAPE) is left as it is.
static int mmvfp_exact() {
    static const int mode = mmvfp_env_int("GGML_CUDA_MMVF_PASCAL_EXACT", 0);
    return mode;
}

// GGML_CUDA_MMVF_PASCAL_EXACT_FAULT=1 (checks only): the 32-lane kernels of that order leave a quarter of each row's terms out
static bool mmvfp_exact_fault() {
    static const bool on = mmvfp_env_int("GGML_CUDA_MMVF_PASCAL_EXACT_FAULT", 0) != 0;
    return on;
}

// GGML_CUDA_MMVF_PASCAL_MAX_COLS=n: the kernel takes 1 to n tokens (default 8; 4 leaves 5-8 tokens to llama.cpp's
// BF16 path, as before C70)
static int mmvfp_max_cols() {
    static const int n = std::min(std::max(mmvfp_env_int("GGML_CUDA_MMVF_PASCAL_MAX_COLS", MMVF_PASCAL_MAX_COLS), 1),
                                  MMVF_PASCAL_MAX_COLS);
    return n;
}

static int mmvfp_blocks(const int nrows, const int G, const int R) {
    const int rows_per_block = (MMVF_PASCAL_NT / G) * R;
    return (nrows + rows_per_block - 1) / rows_per_block;
}

static void mmvfp_pick_shape(const int nchunks, const int nrows, const int ncols_dst, const int nsm, int & G, int & R) {
    const int rule = mmvfp_rule();
    const int rmax = rule == 0 ? (ncols_dst <= 2 ? 4 : 2) : (ncols_dst <= 4 ? 4 : 8);
    const int * forced = mmvfp_forced_shape();
    if (forced[0] != 0) {
        G = forced[0];
        R = forced[1];
        return;
    }
    const int target = 4 * nsm;
    // 3 and 4 tokens: at most 32 lanes from the width, and a short grid gets more lanes before fewer rows
    const bool mid = rule >= 2 && (ncols_dst == 3 || ncols_dst == 4);
    G = 8;
    while (G < (mid ? 32 : 128) && nchunks > 16 * G) {
        G *= 4;
    }
    R = rmax;
    if (mid) {
        while (G < 128 && mmvfp_blocks(nrows, G, R) < target && nchunks >= 8 * G) {
            G *= 4;
        }
    }
    while (R > 1 && mmvfp_blocks(nrows, G, R) < target) {
        R /= 2;
    }
    while (G < 128 && mmvfp_blocks(nrows, G, R) < target && nchunks >= 8 * G) {
        G *= 4;
    }
}

template <int G, int R, int T, bool has_bias>
static void mmvfp_launch(const mmvfp_params & p, cudaStream_t stream) {
    const dim3 grid(mmvfp_blocks(p.nrows, G, R), 1, 1);
    mul_mat_vec_bf16_pascal<G, R, T, has_bias><<<grid, MMVF_PASCAL_NT, 0, stream>>>(
        p.x, p.y, p.bias, p.dst, p.nrows, p.nchunks, p.stride_row, p.stride_col_y4, p.stride_col_dst);
}

template <int G, int R>
static void mmvfp_launch_cols(const mmvfp_params & p, const int ncols_dst, cudaStream_t stream) {
    if (p.bias) {
        GGML_ASSERT(ncols_dst == 1);
        mmvfp_launch<G, R, 1, true>(p, stream);
        return;
    }
    switch (ncols_dst) {
        case 1: mmvfp_launch<G, R, 1, false>(p, stream); break;
        case 2: mmvfp_launch<G, R, 2, false>(p, stream); break;
        case 3: mmvfp_launch<G, R, 3, false>(p, stream); break;
        case 4: mmvfp_launch<G, R, 4, false>(p, stream); break;
        case 5: mmvfp_launch<G, R, 5, false>(p, stream); break;
        case 6: mmvfp_launch<G, R, 6, false>(p, stream); break;
        case 7: mmvfp_launch<G, R, 7, false>(p, stream); break;
        case 8: mmvfp_launch<G, R, 8, false>(p, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

template <int R, int T, bool fault>
static void mmvfp_launch_x4_kernel(const mmvfp_params & p, cudaStream_t stream) {
    const dim3 grid(mmvfp_blocks(p.nrows, 32, R), 1, 1);
    if (mmvfp_exact() == 2) {
        mul_mat_vec_bf16_pascal_x4<R, T, fault><<<grid, MMVF_PASCAL_NT, 0, stream>>>(
            p.x, p.y, p.dst, p.nrows, p.nchunks, p.stride_row, p.stride_col_y4, p.stride_col_dst);
    } else {
        mul_mat_vec_bf16_pascal_x4p<R, T, fault><<<grid, MMVF_PASCAL_NT, 0, stream>>>(
            p.x, p.y, p.dst, p.nrows, p.nchunks, p.stride_row, p.stride_col_y4, p.stride_col_dst);
    }
}

template <int R, int T>
static void mmvfp_launch_x4(const mmvfp_params & p, cudaStream_t stream) {
    if (mmvfp_exact_fault()) {
        mmvfp_launch_x4_kernel<R, T, true>(p, stream);
    } else {
        mmvfp_launch_x4_kernel<R, T, false>(p, stream);
    }
}

template <int G>
static void mmvfp_launch_rows(const mmvfp_params & p, const int R, const int ncols_dst, cudaStream_t stream) {
    switch (R) {
        case 1: mmvfp_launch_cols<G, 1>(p, ncols_dst, stream); break;
        case 2: mmvfp_launch_cols<G, 2>(p, ncols_dst, stream); break;
        case 4: mmvfp_launch_cols<G, 4>(p, ncols_dst, stream); break;
        case 8: mmvfp_launch_cols<G, 8>(p, ncols_dst, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

static bool mmvfp_aligned(const void * ptr, const size_t al) {
    return (uintptr_t) ptr % al == 0;
}

// The launch shape of ggml_cuda_mmvf_pascal for p and ncols_dst tokens: G and R, or true for the 32-lane kernels of
// the one-token order (mul_mat_vec_bf16_pascal_x4p or _x4, R = 4)
static bool mmvfp_decide(const mmvfp_params & p, const int ncols_dst, int & G, int & R) {
    const int nsm = mmvfp_nsm_override() > 0 ? mmvfp_nsm_override() : ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    mmvfp_pick_shape(p.nchunks, p.nrows, ncols_dst, nsm, G, R);
    if (mmvfp_exact() != 0 && ncols_dst >= 2 && ncols_dst <= 4 && mmvfp_forced_shape()[0] == 0) {
        int G1 = 0;
        int R1 = 0;
        mmvfp_pick_shape(p.nchunks, p.nrows, 1, nsm, G1, R1);
        // the rule gives this kernel R = 4 (the 32 lanes are kept only for a grid of enough 4-row blocks)
        if (G1 == 128 && G == 32 && R == 4 && (ncols_dst == 3 || ncols_dst == 4)) {
            return true;
        }
        if (G1 != G) {
            G = G1;
            R = R1;
        }
    }
    return false;
}

// C308 (Q868), GGML_CUDA_GDN_AB: a Gated DeltaNet layer's beta and alpha products (two BF16 matrices of one shape with
// the same activations) and the gates made from them, in one launch. Blocks [0, nb) compute beta's rows and write
// sigmoid(beta), blocks [nb, 2 nb) alpha's rows and write softplus(alpha + dt) * a. Each row's sum is
// mul_mat_vec_bf16_pascal<G, R, T>'s at the G and R that ggml_cuda_mmvf_pascal takes for either product, so the same
// FMAs in the same order; the gates are ggml-cuda's op_sigmoid, ADD, op_softplus and MUL arithmetic, so the two outputs
// are the unfused nodes' bit for bit. fault (checks only) adds 1 to every gate.
template <int G, int R, int T>
MMVF_PASCAL_BOUNDS
static __global__ void mul_mat_vec_bf16_pascal_ab(
        const uint4 * __restrict__ xb, const uint4 * __restrict__ xa, const float4 * __restrict__ y,
        const float * __restrict__ dt, const float * __restrict__ ssm_a, float * __restrict__ dst_b,
        float * __restrict__ dst_a, const int nrows, const int nb, const int nchunks, const int stride_row,
        const int stride_col_y4, const int stride_col_b, const int stride_col_a, const float fault) {
    constexpr int warp = 32;
    constexpr int NW   = MMVF_PASCAL_NT / warp;
    constexpr int GW   = G < warp ? G : warp;     // lanes of a group within one warp
    constexpr int WPG  = G > warp ? G / warp : 1; // warps per group
    static_assert(G == 8 || G == 32 || G == 128, "unsupported group size");

    const bool is_a = (int) blockIdx.x >= nb;
    const int  bx   = is_a ? (int) blockIdx.x - nb : (int) blockIdx.x;
    const uint4 * x = is_a ? xa : xb;

    const int tid  = threadIdx.x;
    const int sl   = tid % G;
    const int lg   = tid % GW;
    const int row0 = (bx * (MMVF_PASCAL_NT / G) + tid / G) * R;

    const uint4 * xr[R];
#pragma unroll
    for (int i = 0; i < R; ++i) {
        xr[i] = x + (int64_t) min(row0 + i, nrows - 1) * stride_row + sl;
    }
    const float4 * yp = y + 2 * sl;

    float acc[T][R];
#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
            acc[t][i] = 0.0f;
        }
    }

#pragma unroll 2
    for (int c = sl; c < nchunks; c += G) {
        uint4 w[R];
#pragma unroll
        for (int i = 0; i < R; ++i) {
            w[i] = __ldg(xr[i]);
            xr[i] += G;
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 a = __ldg(yp + t * stride_col_y4);
            const float4 b = __ldg(yp + t * stride_col_y4 + 1);
#pragma unroll
            for (int i = 0; i < R; ++i) {
                acc[t][i] = mmvfp_dot8(w[i], a, b, acc[t][i]);
            }
        }
        yp += 2 * G;
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
#pragma unroll
            for (int off = GW / 2; off > 0; off >>= 1) {
                acc[t][i] += __shfl_xor_sync(0xFFFFFFFF, acc[t][i], off, warp);
            }
        }
    }

    if constexpr (WPG > 1) {
        __shared__ float buf[NW][T * R];
        const int wid = tid / warp;
#pragma unroll
        for (int t = 0; t < T; ++t) {
#pragma unroll
            for (int i = 0; i < R; ++i) {
                if ((t * R + i) % GW == lg) {
                    buf[wid][t * R + i] = acc[t][i];
                }
            }
        }
        __syncthreads();
        if (wid % WPG != 0) {
            return;
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
#pragma unroll
            for (int i = 0; i < R; ++i) {
                if ((t * R + i) % GW == lg) {
#pragma unroll
                    for (int k = 1; k < WPG; ++k) {
                        acc[t][i] += buf[wid + k][t * R + i];
                    }
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const int row = row0 + i;
            if ((t * R + i) % GW != lg || row >= nrows) {
                continue;
            }
            const float v = acc[t][i];
            if (is_a) {
                // ADD (alpha + dt), op_softplus, MUL (by a)
                const float s  = v + dt[row];
                const float sp = (s > 20.0f) ? s : log1pf(expf(s));
                float gate = sp * ssm_a[row];
                if (fault != 0.0f) {
                    gate += fault;
                }
                dst_a[t * stride_col_a + row] = gate;
            } else {
                // op_sigmoid
                dst_b[t * stride_col_b + row] = 1.0f / (1.0f + expf(-v));
            }
        }
    }
}

template <int G, int R, int T>
static void mmvfp_launch_ab(const mmvfp_params & pb, const mmvfp_params & pa, const float * dt, const float * ssm_a,
                            const float fault, cudaStream_t stream) {
    const int nb = mmvfp_blocks(pb.nrows, G, R);
    mul_mat_vec_bf16_pascal_ab<G, R, T><<<2 * nb, MMVF_PASCAL_NT, 0, stream>>>(
        pb.x, pa.x, pb.y, dt, ssm_a, pb.dst, pa.dst, pb.nrows, nb, pb.nchunks, pb.stride_row, pb.stride_col_y4,
        pb.stride_col_dst, pa.stride_col_dst, fault);
}

template <int G, int R>
static void mmvfp_launch_ab_cols(const mmvfp_params & pb, const mmvfp_params & pa, const float * dt, const float * ssm_a,
                                 const int ncols_dst, const float fault, cudaStream_t stream) {
    switch (ncols_dst) {
        case 1: mmvfp_launch_ab<G, R, 1>(pb, pa, dt, ssm_a, fault, stream); break;
        case 2: mmvfp_launch_ab<G, R, 2>(pb, pa, dt, ssm_a, fault, stream); break;
        case 3: mmvfp_launch_ab<G, R, 3>(pb, pa, dt, ssm_a, fault, stream); break;
        case 4: mmvfp_launch_ab<G, R, 4>(pb, pa, dt, ssm_a, fault, stream); break;
        case 5: mmvfp_launch_ab<G, R, 5>(pb, pa, dt, ssm_a, fault, stream); break;
        case 6: mmvfp_launch_ab<G, R, 6>(pb, pa, dt, ssm_a, fault, stream); break;
        case 7: mmvfp_launch_ab<G, R, 7>(pb, pa, dt, ssm_a, fault, stream); break;
        case 8: mmvfp_launch_ab<G, R, 8>(pb, pa, dt, ssm_a, fault, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

template <int G>
static void mmvfp_launch_ab_rows(const mmvfp_params & pb, const mmvfp_params & pa, const float * dt, const float * ssm_a,
                                 const int R, const int ncols_dst, const float fault, cudaStream_t stream) {
    switch (R) {
        case 1: mmvfp_launch_ab_cols<G, 1>(pb, pa, dt, ssm_a, ncols_dst, fault, stream); break;
        case 2: mmvfp_launch_ab_cols<G, 2>(pb, pa, dt, ssm_a, ncols_dst, fault, stream); break;
        case 4: mmvfp_launch_ab_cols<G, 4>(pb, pa, dt, ssm_a, ncols_dst, fault, stream); break;
        case 8: mmvfp_launch_ab_cols<G, 8>(pb, pa, dt, ssm_a, ncols_dst, fault, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

static mmvfp_params mmvfp_params_of(const ggml_tensor * src0, const ggml_tensor * src1, float * dst, const int64_t stride_col_dst) {
    mmvfp_params p;
    p.x              = (const uint4  *) src0->data;
    p.y              = (const float4 *) src1->data;
    p.bias           = nullptr;
    p.dst            = dst;
    p.nrows          = (int) src0->ne[1];
    p.nchunks        = (int) (src0->ne[0] / 8);
    p.stride_row     = (int) (src0->nb[1] / 16);
    p.stride_col_y4  = (int) (src1->nb[1] / 16);
    p.stride_col_dst = (int) stride_col_dst;
    return p;
}

} // namespace

bool ggml_cuda_mmvf_pascal_active(const int cc) {
    const int mode = mmvfp_mode();
    return GGML_CUDA_CC_IS_NVIDIA(cc) && (mode == 2 || (mode == 1 && cc == GGML_CUDA_CC_DP4A));
}

bool ggml_cuda_mmvf_pascal_supports(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (src0->type != GGML_TYPE_BF16 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_cuda_mmvf_pascal_active(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
        return false;
    }
    // 2-D weights with rows of whole 16-byte chunks, 1 to 8 tokens of one channel, float4-aligned activation columns
    return src0->ne[0] % 8 == 0 && src0->ne[2] == 1 && src0->ne[3] == 1 &&
        src0->nb[0] == ggml_type_size(src0->type) && src0->nb[1] % 16 == 0 && mmvfp_aligned(src0->data, 16) &&
        src0->ne[1] <= INT_MAX && src0->nb[1] / 16 <= INT_MAX &&
        src1->ne[0] == src0->ne[0] && src1->ne[1] >= 1 && src1->ne[1] <= mmvfp_max_cols() &&
        src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src1->nb[0] == sizeof(float) && src1->nb[1] % 16 == 0 && mmvfp_aligned(src1->data, 16) &&
        src1->nb[1] / 16 <= INT_MAX &&
        dst->ne[0] == src0->ne[1] && dst->ne[1] == src1->ne[1] && dst->nb[0] == sizeof(float) &&
        dst->nb[1] % sizeof(float) == 0 && dst->nb[1] / sizeof(float) <= INT_MAX;
}

bool ggml_cuda_mmvf_pascal(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_cuda_mm_fusion_args_host * fusion,
                           ggml_tensor * dst, cudaStream_t stream) {
    if (!ggml_cuda_mmvf_pascal_supports(src0, src1, dst)) {
        return false;
    }
    const float * bias = nullptr;
    if (fusion) {
        if (fusion->gate || fusion->gate_bias || fusion->x_scale || fusion->gate_scale || fusion->shared_up ||
                fusion->shared_gate || fusion->shared_dst) {
            return false;
        }
        if (fusion->x_bias) {
            const ggml_tensor * b = fusion->x_bias;
            if (b->type != GGML_TYPE_F32 || b->ne[0] != dst->ne[0] || dst->ne[1] != 1 || !ggml_is_contiguous(b)) {
                return false;
            }
            bias = (const float *) b->data;
        }
    }

    const int64_t ncols_dst = src1->ne[1];
    mmvfp_params p;
    p.x              = (const uint4  *) src0->data;
    p.y              = (const float4 *) src1->data;
    p.bias           = bias;
    p.dst            = (float *) dst->data;
    p.nrows          = (int) src0->ne[1];
    p.nchunks        = (int) (src0->ne[0] / 8);
    p.stride_row     = (int) (src0->nb[1] / 16);
    p.stride_col_y4  = (int) (src1->nb[1] / 16);
    p.stride_col_dst = (int) (dst->nb[1] / sizeof(float));

    int G = 0;
    int R = 0;
    if (mmvfp_decide(p, (int) ncols_dst, G, R)) {
        if (ncols_dst == 3) {
            mmvfp_launch_x4<4, 3>(p, stream);
        } else {
            mmvfp_launch_x4<4, 4>(p, stream);
        }
        return true;
    }
    switch (G) {
        case   8: mmvfp_launch_rows<  8>(p, R, (int) ncols_dst, stream); break;
        case  32: mmvfp_launch_rows< 32>(p, R, (int) ncols_dst, stream); break;
        case 128: mmvfp_launch_rows<128>(p, R, (int) ncols_dst, stream); break;
        default:  GGML_ABORT("fatal error");
    }
    return true;
}

bool ggml_cuda_mmvf_pascal_gdn_ab(const ggml_tensor * mm_b, const ggml_tensor * mm_a, const ggml_tensor * dt,
                                   const ggml_tensor * ssm_a, ggml_tensor * dst_b, ggml_tensor * dst_a, const bool fault,
                                   cudaStream_t stream) {
    const ggml_tensor * wb = mm_b->src[0];
    const ggml_tensor * wa = mm_a->src[0];
    const ggml_tensor * x  = mm_b->src[1];
    if (mm_a->src[1] != x || !ggml_are_same_shape(wb, wa) || wb->nb[1] != wa->nb[1] ||
            !ggml_cuda_mmvf_pascal_supports(wb, x, mm_b) || !ggml_cuda_mmvf_pascal_supports(wa, x, mm_a)) {
        return false;
    }
    const int64_t nrows = wb->ne[1];
    const int64_t ncols_dst = x->ne[1];
    // dt and a: one FP32 value a row; the gates: FP32, a token's rows contiguous, tokens stride_col floats apart
    if (dt->type != GGML_TYPE_F32 || ssm_a->type != GGML_TYPE_F32 || ggml_nelements(dt) != nrows ||
            ggml_nelements(ssm_a) != nrows || !ggml_is_contiguous(dt) || !ggml_is_contiguous(ssm_a) ||
            dst_b->type != GGML_TYPE_F32 || dst_a->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst_b) ||
            !ggml_is_contiguous(dst_a) || ggml_nelements(dst_b) != nrows * ncols_dst ||
            ggml_nelements(dst_a) != nrows * ncols_dst) {
        return false;
    }

    const mmvfp_params pb = mmvfp_params_of(wb, x, (float *) dst_b->data, nrows);
    const mmvfp_params pa = mmvfp_params_of(wa, x, (float *) dst_a->data, nrows);
    int G = 0;
    int R = 0;
    if (mmvfp_decide(pb, (int) ncols_dst, G, R)) {
        return false; // the 32-lane kernels of the one-token order are not fused
    }
    const float f = fault ? 1.0f : 0.0f;
    switch (G) {
        case   8: mmvfp_launch_ab_rows<  8>(pb, pa, (const float *) dt->data, (const float *) ssm_a->data, R, (int) ncols_dst, f, stream); break;
        case  32: mmvfp_launch_ab_rows< 32>(pb, pa, (const float *) dt->data, (const float *) ssm_a->data, R, (int) ncols_dst, f, stream); break;
        case 128: mmvfp_launch_ab_rows<128>(pb, pa, (const float *) dt->data, (const float *) ssm_a->data, R, (int) ncols_dst, f, stream); break;
        default:  GGML_ABORT("fatal error");
    }
    return true;
}

#else

bool ggml_cuda_mmvf_pascal_gdn_ab(const ggml_tensor * mm_b, const ggml_tensor * mm_a, const ggml_tensor * dt,
                                   const ggml_tensor * ssm_a, ggml_tensor * dst_b, ggml_tensor * dst_a, const bool fault,
                                   cudaStream_t stream) {
    GGML_UNUSED_VARS(mm_b, mm_a, dt, ssm_a, dst_b, dst_a, fault, stream);
    return false;
}

bool ggml_cuda_mmvf_pascal_active(const int cc) {
    GGML_UNUSED(cc);
    return false;
}

bool ggml_cuda_mmvf_pascal_supports(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    GGML_UNUSED_VARS(src0, src1, dst);
    return false;
}

bool ggml_cuda_mmvf_pascal(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_cuda_mm_fusion_args_host * fusion,
                           ggml_tensor * dst, cudaStream_t stream) {
    GGML_UNUSED_VARS(src0, src1, fusion, dst, stream);
    return false;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
