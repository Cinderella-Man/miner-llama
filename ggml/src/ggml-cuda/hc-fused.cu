#include "hc-fused.cuh"

#include "ggml-impl.h"

#include <climits>
#include <cstdlib>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include "mmvf-pascal-impl.cuh"

// GGML_CUDA_HC_FUSED (C21, Q439): see hc-fused.cuh for the chain. The design is Strata's fused_gr (MIT), the
// hyper-connection read in two kernels with the previous half's write folded in, reworked for a 5-SM Pascal card:
// kernel 1 stages R' * w_norm tile by tile in shared memory once per block and applies each stream's RMS when that
// stream's tiles are done, so a block reads the activations once; kernel 2 gives each 8-lane group the four rows of one
// column (one per stream), so the gate and the mean over the streams stay in the group's registers.
//
// Memory: once nodes are fused, the graph allocator may have placed an output of the chain over an input whose last
// listed reader was inside it. So kernel 1 reads the graph's inputs and writes only a scratch buffer from the pool
// (R', the down and inject rows, the RMS factors), and kernel 2 reads only that scratch and the weights and writes the
// graph's outputs.

#define HCF_HC        4
#define HCF_TILE      512   // activations per token staged at a time by kernel 1 (n_embd must be a multiple)
#define HCF_MAX_T     8
#define HCF_K1_NT     256
#define HCF_K2_NT     128
#define HCF_K2_COLS   (HCF_K2_NT / 8) // columns per kernel-2 block, one 8-lane group each
#define HCF_MAX_LR    1024

static int hcf_env_int(const char * name, const int def) {
    const char * env = getenv(name);
    return env ? atoi(env) : def;
}

static int hcf_mode() {
    static const int mode = hcf_env_int("GGML_CUDA_HC_FUSED", 0);
    return mode;
}

// rows per warp of kernel 1 (1, 2 or 4; 0: by the card's SM count)
static int hcf_rw_override() {
    static const int rw = hcf_env_int("GGML_CUDA_HC_FUSED_RW", 0);
    return rw;
}

// checks only: kernel 1 leaves the last stream out of the down and inject products, which every test must catch
static bool hcf_fault() {
    static const bool on = hcf_env_int("GGML_CUDA_HC_FUSED_FAULT", 0) != 0;
    return on;
}

bool ggml_cuda_hc_fused_enabled(const int cc) {
    const int mode = hcf_mode();
    return GGML_CUDA_CC_IS_NVIDIA(cc) && (mode == 2 || (mode == 1 && cc == GGML_CUDA_CC_DP4A));
}

namespace {

struct hcf_args {
    // kernel 1: the residual, the previous half's pending write, the norm and the down/inject products
    const float * R;     int64_t sR1, sR2;      // floats between streams, tokens
    const float * bo;    int64_t sbo1;          // the previous half's block output, floats between tokens
    const float * inj;   int64_t sinj0, sinj1;  // the previous half's injection, floats between streams, tokens
    float g_scale, g_bias;                      // its write weight: g_scale * sigmoid(inj) + g_bias
    int   apply;                                // fold that write in
    const float * wn;                           // w_norm, [hc][N]
    const uint4 * Wd;    int stride_d;          // rows [0, n_down): 16-byte chunks between rows
    const uint4 * Wi;    int stride_i;          // rows [n_down, nrows), when the inject matrix is separate
    int   n_down, nrows, N;
    float eps;
    float s_lo, b_lo;                           // the SCALE after the down product (rows < n_lo)
    float s_inj, b_inj;                         // the SCALE after the inject product (rows >= n_lo)
    int   n_lo;                                 // rows that are the low-rank down projection (the rest inject)
    int   fault;
    // scratch from the pool: Rp [T][hc N] | v [T][nrows] | rs [T][hc]
    float * Rp; float * v; float * rs;
    // kernel 2
    const uint4 * Wu;    int stride_u;          // up: hc N rows of n_lo weights
    float s_mix;                                // the DSV4_HC_PRE scale
    float * R_out;       int64_t sRo1, sRo2;    // R' (DSV4_HC_POST's output) when apply
    float * mixed;       int64_t smix1;         // DSV4_HC_PRE's output
    float * vout;        int64_t svout1;        // rows [vout_row0, vout_row0 + vout_rows) of v (the graph's inject)
    int   vout_row0, vout_rows;
};

static __device__ __forceinline__ float hcf_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFF, v, off, 32);
    }
    return v;
}

// a chunk of 8 activations is stored as two float4 halves, swapped in every other group of four chunks, so the eight
// lanes of a 128-bit shared load phase hit 32 different banks
static __device__ __forceinline__ int hcf_half_pos(const int j, const int half) {
    return 8 * j + 4 * (half ^ ((j >> 2) & 1));
}

template <int T, int RW>
__launch_bounds__(HCF_K1_NT)
static __global__ void hcf_down(const hcf_args a) {
    constexpr int NW = HCF_K1_NT / 32;
    constexpr int TQ = HCF_TILE / 8 / 32;   // chunks per lane per tile
    constexpr int Q4 = HCF_TILE / 4;        // float4 per token per tile

    __shared__ __align__(16) float tile[T][HCF_TILE];
    __shared__ float red[NW][T];
    __shared__ float gate[T][HCF_HC];

    const int tid  = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int N    = a.N;
    const int D    = HCF_HC * N;

    if (tid < T * HCF_HC) {
        const int t = tid / HCF_HC;
        const int c = tid % HCF_HC;
        float g = 0.0f;
        if (a.apply) {
            const float x = a.inj[c * a.sinj0 + t * a.sinj1];
            const float s = 1.0f / (1.0f + expf(-x)); // the SIGMOID op
            g = a.g_scale * s + a.g_bias;              // the SCALE op
        }
        gate[t][c] = g;
    }

    const int row0 = (blockIdx.x * NW + warp) * RW;
    const uint4 * wr[RW];
#pragma unroll
    for (int i = 0; i < RW; ++i) {
        const int row = min(row0 + i, a.nrows - 1);
        wr[i] = (row < a.n_down ? a.Wd + (int64_t) row * a.stride_d : a.Wi + (int64_t) (row - a.n_down) * a.stride_i) + lane;
    }

    float acc[T][RW];
    float p[T][RW];
    float ssp[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        ssp[t] = 0.0f;
#pragma unroll
        for (int i = 0; i < RW; ++i) {
            acc[t][i] = 0.0f;
            p[t][i]   = 0.0f;
        }
    }

    const int tps    = N / HCF_TILE;   // tiles per stream
    const int ntiles = HCF_HC * tps;

    for (int k = 0; k < ntiles; ++k) {
        const int c  = k / tps;
        const int d0 = (k - c * tps) * HCF_TILE;

        // this tile's weights first, so the loads are in flight while the activations are staged
        uint4 w[TQ][RW];
#pragma unroll
        for (int q = 0; q < TQ; ++q) {
#pragma unroll
            for (int i = 0; i < RW; ++i) {
                w[q][i] = __ldg(wr[i] + 32 * q);
            }
        }
#pragma unroll
        for (int i = 0; i < RW; ++i) {
            wr[i] += HCF_TILE / 8;
        }

        __syncthreads(); // the previous tile is consumed (and gate[] is written)

        // R' = R + w * block_out (DSV4_HC_POST), its squares, and R' * w_norm into the tile
        const bool own = k % gridDim.x == blockIdx.x; // one block writes each tile of R' to the scratch
        for (int idx = tid; idx < T * Q4; idx += HCF_K1_NT) {
            const int t = idx / Q4;
            const int q = idx % Q4;
            const int d = d0 + 4 * q;
            float4 r = *(const float4 *) (a.R + t * a.sR2 + c * a.sR1 + d);
            if (a.apply) {
                const float4 b = *(const float4 *) (a.bo + t * a.sbo1 + d);
                const float  g = gate[t][c];
                float s;
                s = b.x * g; s += r.x; r.x = s;
                s = b.y * g; s += r.y; r.y = s;
                s = b.z * g; s += r.z; r.z = s;
                s = b.w * g; s += r.w; r.w = s;
            }
            if (own) {
                *(float4 *) (a.Rp + (int64_t) t * D + c * N + d) = r;
            }
            const float sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
#pragma unroll
            for (int tt = 0; tt < T; ++tt) {
                if (tt == t) {
                    ssp[tt] += sq;
                }
            }
            const float4 g4 = __ldg((const float4 *) (a.wn + c * N + d));
            const float4 x  = make_float4(r.x * g4.x, r.y * g4.y, r.z * g4.z, r.w * g4.w);
            *(float4 *) &tile[t][hcf_half_pos(q / 2, q % 2)] = x;
        }

        __syncthreads();

#pragma unroll
        for (int q = 0; q < TQ; ++q) {
            const int j = lane + 32 * q;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4 x0 = *(const float4 *) &tile[t][hcf_half_pos(j, 0)];
                const float4 x1 = *(const float4 *) &tile[t][hcf_half_pos(j, 1)];
#pragma unroll
                for (int i = 0; i < RW; ++i) {
                    p[t][i] = mmvfp_dot8(w[q][i], x0, x1, p[t][i]);
                }
            }
        }

        if ((k + 1) % tps == 0) {
            // stream c is complete: its RMS over the block, then its partial products scaled by it
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float s = hcf_warp_sum(ssp[t]);
                if (lane == 0) {
                    red[warp][t] = s;
                }
                ssp[t] = 0.0f;
            }
            __syncthreads();
            const bool use = !(a.fault && c == HCF_HC - 1);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float s = 0.0f;
#pragma unroll
                for (int ww = 0; ww < NW; ++ww) {
                    s += red[ww][t];
                }
                const float mean = s / N;
                const float rsc  = rsqrtf(mean + a.eps);
                if (blockIdx.x == 0 && tid == 0) {
                    a.rs[t * HCF_HC + c] = rsc;
                }
#pragma unroll
                for (int i = 0; i < RW; ++i) {
                    if (use) {
                        acc[t][i] += rsc * p[t][i];
                    }
                    p[t][i] = 0.0f;
                }
            }
            // red[] is next written at the next stream's end, two __syncthreads() later
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int i = 0; i < RW; ++i) {
            acc[t][i] = hcf_warp_sum(acc[t][i]);
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int i = 0; i < RW; ++i) {
            const int row = row0 + i;
            if ((t * RW + i) % 32 != lane || row >= a.nrows) {
                continue;
            }
            const bool lo = row < a.n_lo;
            a.v[t * a.nrows + row] = (lo ? a.s_lo : a.s_inj) * acc[t][i] + (lo ? a.b_lo : a.b_inj);
        }
    }
}

template <int T>
__launch_bounds__(HCF_K2_NT)
static __global__ void hcf_up(const hcf_args a) {
    extern __shared__ __align__(16) float lo_s[]; // [T][n_lo], each chunk of 8 stored as hcf_half_pos
    __shared__ float rs_s[T][HCF_HC];

    const int tid  = threadIdx.x;
    const int LR   = a.n_lo;
    const int nch  = LR / 8;
    const int N    = a.N;
    const int D    = HCF_HC * N;

    for (int idx = tid; idx < T * LR; idx += HCF_K2_NT) {
        const int t = idx / LR;
        const int k = idx % LR;
        const float x = a.v[t * a.nrows + k];
        const int   j = k / 8;
        const int   e = k % 8;
        lo_s[t * LR + hcf_half_pos(j, e / 4) + e % 4] = x / (1.0f + expf(-x)); // the SILU op
    }
    if (tid < T * HCF_HC) {
        rs_s[tid / HCF_HC][tid % HCF_HC] = a.rs[tid];
    }
    if (blockIdx.x == 0) {
        for (int idx = tid; idx < T * a.vout_rows; idx += HCF_K2_NT) {
            const int t = idx / a.vout_rows;
            const int r = idx % a.vout_rows;
            a.vout[t * a.svout1 + r] = a.v[t * a.nrows + a.vout_row0 + r];
        }
    }
    __syncthreads();

    const int grp = tid / 8;
    const int gl  = tid % 8;
    const int d   = blockIdx.x * HCF_K2_COLS + grp;

    // the group's rows: column d of each stream
    const uint4 * wr[HCF_HC];
#pragma unroll
    for (int c = 0; c < HCF_HC; ++c) {
        wr[c] = a.Wu + (int64_t) (c * N + d) * a.stride_u + gl;
    }

    float acc[T][HCF_HC];
#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int c = 0; c < HCF_HC; ++c) {
            acc[t][c] = 0.0f;
        }
    }

#pragma unroll 2
    for (int j = gl; j < nch; j += 8) {
        uint4 w[HCF_HC];
#pragma unroll
        for (int c = 0; c < HCF_HC; ++c) {
            w[c] = __ldg(wr[c]);
            wr[c] += 8;
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 x0 = *(const float4 *) &lo_s[t * LR + hcf_half_pos(j, 0)];
            const float4 x1 = *(const float4 *) &lo_s[t * LR + hcf_half_pos(j, 1)];
#pragma unroll
            for (int c = 0; c < HCF_HC; ++c) {
                acc[t][c] = mmvfp_dot8(w[c], x0, x1, acc[t][c]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int c = 0; c < HCF_HC; ++c) {
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                acc[t][c] += __shfl_xor_sync(0xFFFFFFFF, acc[t][c], off, 8);
            }
        }
    }

    // lane gl of the group takes token gl: R', then the sigmoid gate and the mean over the streams (DSV4_HC_PRE)
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (t != gl) {
            continue;
        }
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HCF_HC; ++c) {
            const float rp = a.Rp[(int64_t) t * D + c * N + d];
            if (a.apply) {
                a.R_out[t * a.sRo2 + c * a.sRo1 + d] = rp;
            }
            const float xv = rs_s[t][c] * rp * __ldg(a.wn + c * N + d); // RMS_NORM, then MUL
            const float wv = 1.0f / (1.0f + expf(-acc[t][c]));
            sum += xv * wv;
        }
        a.mixed[t * a.smix1 + d] = a.s_mix * sum;
    }
}

// the previous half's write alone, where no read follows it on this card: R' = (g_scale sigmoid(inj) + g_bias) bo + R
static __global__ void hcf_post(const hcf_args a, const int T, const int64_t sRo1, const int64_t sRo2) {
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int     N  = a.N;
    if (ir >= (int64_t) N * HCF_HC * T) {
        return;
    }
    const int d = ir % N;
    const int c = (ir / N) % HCF_HC;
    const int t = ir / ((int64_t) N * HCF_HC);
    const float x = a.inj[c * a.sinj0 + t * a.sinj1];
    const float s = 1.0f / (1.0f + expf(-x));
    const float g = a.g_scale * s + a.g_bias;
    float sum = a.bo[t * a.sbo1 + d] * g;
    sum += a.R[t * a.sR2 + c * a.sR1 + d];
    a.R_out[t * sRo2 + c * sRo1 + d] = sum;
}

template <int T, int RW>
static void hcf_launch_down(const hcf_args & a, cudaStream_t stream) {
    const int nblk = (a.nrows + (HCF_K1_NT / 32) * RW - 1) / ((HCF_K1_NT / 32) * RW);
    hcf_down<T, RW><<<nblk, HCF_K1_NT, 0, stream>>>(a);
}

template <int T>
static void hcf_launch(const hcf_args & a, const int RW, cudaStream_t stream) {
    switch (RW) {
        case 1: hcf_launch_down<T, 1>(a, stream); break;
        case 2: hcf_launch_down<T, 2>(a, stream); break;
        case 4: hcf_launch_down<T, 4>(a, stream); break;
        default: GGML_ABORT("fatal error");
    }
    hcf_up<T><<<a.N / HCF_K2_COLS, HCF_K2_NT, T * a.n_lo * sizeof(float), stream>>>(a);
}

// ---------------------------------------------------------------------------------------------------------------------
// matching the chain in the graph

static bool hcf_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE ||
           t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_NONE;
}

// the next node after j that does work, within [j + 1, limit]; -1 if none
static int hcf_next(const ggml_cgraph * g, int j, const int limit) {
    for (++j; j < g->n_nodes && j <= limit; ++j) {
        if (!hcf_noop(g->nodes[j])) {
            return j;
        }
    }
    return -1;
}

static bool hcf_unary(const ggml_tensor * t, const ggml_unary_op op) {
    return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == op;
}

static bool hcf_aligned16(const void * p) {
    return (uintptr_t) p % 16 == 0;
}

// F32 [ne0, ne1, ne2], unit stride in ne0, 16-byte aligned rows (float4 loads)
static bool hcf_f32_rows(const ggml_tensor * t, const int64_t ne0, const int64_t ne1, const int64_t ne2) {
    return t->type == GGML_TYPE_F32 && t->ne[0] == ne0 && t->ne[1] == ne1 && t->ne[2] == ne2 && t->ne[3] == 1 &&
           t->nb[0] == sizeof(float) && t->nb[1] % 16 == 0 && t->nb[2] % 16 == 0 && hcf_aligned16(t->data);
}

// F32 with unit or larger stride, any alignment (scalar loads and stores)
static bool hcf_f32(const ggml_tensor * t, const int64_t ne0, const int64_t ne1, const int64_t ne2) {
    return t->type == GGML_TYPE_F32 && t->ne[0] == ne0 && t->ne[1] == ne1 && t->ne[2] == ne2 && t->ne[3] == 1 &&
           t->nb[0] == sizeof(float) && t->nb[1] % sizeof(float) == 0 && t->nb[2] % sizeof(float) == 0;
}

static bool hcf_bf16_weight(const ggml_tensor * w, const int64_t ne0, const int64_t ne1) {
    return w->type == GGML_TYPE_BF16 && w->ne[0] == ne0 && w->ne[1] == ne1 && w->ne[2] == 1 && w->ne[3] == 1 &&
           w->nb[0] == ggml_type_size(GGML_TYPE_BF16) && w->nb[1] % 16 == 0 && w->nb[1] / 16 <= INT_MAX &&
           hcf_aligned16(w->data);
}

// t is x itself, or a contiguous reshape of x with the given shape
static bool hcf_view_of(const ggml_tensor * t, const ggml_tensor * x, const int64_t ne0, const int64_t ne1,
                        const int64_t ne2) {
    if (t == nullptr) {
        return false;
    }
    if (t != x && !(t->view_src == x && t->view_offs == 0 && t->op == GGML_OP_RESHAPE)) {
        return false;
    }
    return t->ne[0] == ne0 && t->ne[1] == ne1 && t->ne[2] == ne2 && t->ne[3] == 1 && ggml_is_contiguous(t);
}

struct hcf_match {
    int first = -1;
    int last  = -1;
    ggml_tensor * sig    = nullptr; // the previous half's write: SIGMOID, SCALE, DSV4_HC_POST
    ggml_tensor * gscale = nullptr;
    ggml_tensor * post   = nullptr;
    ggml_tensor * norm   = nullptr; // RMS_NORM
    ggml_tensor * mul    = nullptr; // MUL(w_norm)
    ggml_tensor * mm_d   = nullptr; // MUL_MAT down (or down + inject)
    ggml_tensor * sc_d   = nullptr; // its SCALE
    ggml_tensor * silu   = nullptr;
    ggml_tensor * mm_u   = nullptr; // MUL_MAT up
    ggml_tensor * mm_i   = nullptr; // MUL_MAT inject, when separate
    ggml_tensor * sc_i   = nullptr; // its SCALE
    ggml_tensor * pre    = nullptr; // DSV4_HC_PRE
    const ggml_tensor * R = nullptr;
    int64_t N = 0, T = 0, LR = 0;
};

static bool hcf_scale_params(const ggml_tensor * t, float & s, float & b) {
    s = ggml_get_op_params_f32(t, 0);
    b = ggml_get_op_params_f32(t, 1);
    return true;
}

// the chain's nodes from i, structure only
static bool hcf_match_structure(const ggml_cgraph * g, const int i, hcf_match & m) {
    const int limit = i + 31;
    int j = i;
    ggml_tensor * node = g->nodes[i];

    if (hcf_unary(node, GGML_UNARY_OP_SIGMOID)) {
        m.sig = node;
        if ((j = hcf_next(g, j, limit)) < 0) { return false; }
        m.gscale = g->nodes[j];
        if (m.gscale->op != GGML_OP_SCALE || m.gscale->src[0] != m.sig) { return false; }
        if ((j = hcf_next(g, j, limit)) < 0) { return false; }
        m.post = g->nodes[j];
        if (m.post->op != GGML_OP_DSV4_HC_POST || m.post->src[2] != m.gscale || m.post->src[3] != nullptr) { return false; }
        if ((j = hcf_next(g, j, limit)) < 0) { return false; }
        m.norm = g->nodes[j];
        if (m.norm->op != GGML_OP_RMS_NORM || m.norm->src[0] != m.post) { return false; }
        m.R = m.post->src[1];
    } else if (node->op == GGML_OP_RMS_NORM) {
        m.norm = node;
        m.R = node->src[0];
    } else {
        return false;
    }
    m.first = i;

    if ((j = hcf_next(g, j, limit)) < 0) { return false; }
    m.mul = g->nodes[j];
    if (m.mul->op != GGML_OP_MUL || m.mul->src[0] != m.norm) { return false; }

    m.N = m.norm->ne[0];
    m.T = m.norm->ne[2];
    const int64_t D = HCF_HC * m.N;

    // a separate inject product first (qwen4exp builds it there when GGML_CUDA_HC_FUSED is set)
    if ((j = hcf_next(g, j, limit)) < 0) { return false; }
    ggml_tensor * t = g->nodes[j];
    if (t->op != GGML_OP_MUL_MAT || !hcf_view_of(t->src[1], m.mul, D, m.T, 1)) { return false; }
    if (t->src[0]->ne[1] == HCF_HC) {
        m.mm_i = t;
        if ((j = hcf_next(g, j, limit)) < 0) { return false; }
        m.sc_i = g->nodes[j];
        if (m.sc_i->op != GGML_OP_SCALE || m.sc_i->src[0] != m.mm_i) { return false; }
        if ((j = hcf_next(g, j, limit)) < 0) { return false; }
        t = g->nodes[j];
        if (t->op != GGML_OP_MUL_MAT || !hcf_view_of(t->src[1], m.mul, D, m.T, 1)) { return false; }
    }
    m.mm_d = t;

    if ((j = hcf_next(g, j, limit)) < 0) { return false; }
    m.sc_d = g->nodes[j];
    if (m.sc_d->op != GGML_OP_SCALE || m.sc_d->src[0] != m.mm_d) { return false; }

    if ((j = hcf_next(g, j, limit)) < 0) { return false; }
    m.silu = g->nodes[j];
    if (!hcf_unary(m.silu, GGML_UNARY_OP_SILU)) { return false; }
    const ggml_tensor * lo = m.silu->src[0];
    if (m.mm_i) {
        if (lo != m.sc_d) { return false; }
    } else {
        // the merged matrix: the low-rank rows are a view at the start of each column
        if (lo->op != GGML_OP_VIEW || lo->src[0] != m.sc_d || lo->view_offs != 0 || lo->nb[1] != m.sc_d->nb[1] ||
                lo->ne[1] != m.T) {
            return false;
        }
    }
    m.LR = lo->ne[0];

    if ((j = hcf_next(g, j, limit)) < 0) { return false; }
    m.mm_u = g->nodes[j];
    if (m.mm_u->op != GGML_OP_MUL_MAT || m.mm_u->src[1] != m.silu) { return false; }

    if ((j = hcf_next(g, j, limit)) < 0) { return false; }
    m.pre = g->nodes[j];
    if (m.pre->op != GGML_OP_DSV4_HC_PRE || ggml_get_op_params_i32(m.pre, 1) == 0) { return false; }
    if (!hcf_view_of(m.pre->src[0], m.mul, m.N, HCF_HC, m.T) || !hcf_view_of(m.pre->src[1], m.mm_u, m.N, HCF_HC, m.T)) {
        return false;
    }
    m.last = j;
    return true;
}

// shapes, types and alignment the kernels need
static bool hcf_match_shapes(const hcf_match & m) {
    const int64_t N = m.N, T = m.T, LR = m.LR, D = HCF_HC * N;
    if (m.norm->ne[1] != HCF_HC || m.norm->ne[3] != 1 || T < 1 || T > HCF_MAX_T || N % HCF_TILE != 0 ||
            LR < 8 || LR % 8 != 0 || LR > HCF_MAX_LR || D > INT_MAX / HCF_MAX_T) {
        return false;
    }
    if (!hcf_f32_rows(m.R, N, HCF_HC, T) || !hcf_f32(m.norm, N, HCF_HC, T) || !hcf_f32(m.mul, N, HCF_HC, T)) {
        return false;
    }
    const ggml_tensor * wn = m.mul->src[1];
    if (wn->type != GGML_TYPE_F32 || wn->ne[0] != N || wn->ne[1] != HCF_HC || wn->ne[2] != 1 || wn->ne[3] != 1 ||
            !ggml_is_contiguous(wn) || !hcf_aligned16(wn->data)) {
        return false;
    }
    if (m.post) {
        const ggml_tensor * inj = m.sig->src[0];
        if (!hcf_f32(inj, HCF_HC, T, 1) || !hcf_f32(m.sig, HCF_HC, T, 1) || !hcf_f32(m.gscale, HCF_HC, T, 1) ||
                !hcf_f32_rows(m.post->src[0], N, T, 1) || !hcf_f32(m.post, N, HCF_HC, T)) {
            return false;
        }
    }
    const int64_t nrows = m.mm_i ? LR + HCF_HC : m.mm_d->src[0]->ne[1];
    if (m.mm_i) {
        if (!hcf_bf16_weight(m.mm_i->src[0], D, HCF_HC) || !hcf_bf16_weight(m.mm_d->src[0], D, LR) ||
                !hcf_f32(m.mm_i, HCF_HC, T, 1) || !hcf_f32(m.sc_i, HCF_HC, T, 1) || !hcf_f32(m.sc_d, LR, T, 1)) {
            return false;
        }
    } else {
        if (nrows < LR || !hcf_bf16_weight(m.mm_d->src[0], D, nrows) || !hcf_f32(m.sc_d, nrows, T, 1)) {
            return false;
        }
    }
    if (!hcf_f32(m.mm_d, nrows - (m.mm_i ? HCF_HC : 0), T, 1) || !hcf_f32(m.silu, LR, T, 1)) {
        return false;
    }
    if (!hcf_bf16_weight(m.mm_u->src[0], LR, D) || !hcf_f32(m.mm_u, D, T, 1) || !hcf_f32(m.pre, N, T, 1)) {
        return false;
    }
    return true;
}

static bool hcf_logged = false;

static void hcf_log_once(const hcf_match & m, const int RW) {
    if (hcf_logged) {
        return;
    }
    hcf_logged = true;
    GGML_LOG_INFO("%s: GGML_CUDA_HC_FUSED: the hyper-connection read in two kernels (n_embd %d, low rank %d, %s inject, "
                  "%d rows a warp%s)\n", __func__, (int) m.N, (int) m.LR, m.mm_i ? "separate" : "merged", RW,
                  hcf_fault() ? ", FAULT" : "");
}

static int hcf_pick_rw(const int nrows, const int nsm) {
    const int ov = hcf_rw_override();
    if (ov == 1 || ov == 2 || ov == 4) {
        return ov;
    }
    for (int rw = 4; rw > 1; rw /= 2) {
        const int nblk = (nrows + (HCF_K1_NT / 32) * rw - 1) / ((HCF_K1_NT / 32) * rw);
        if (nblk >= 2 * nsm) {
            return rw;
        }
    }
    return 1;
}

// [SIGMOID, SCALE, DSV4_HC_POST] alone (a write with no read after it on this card) as one launch
static int hcf_try_post(ggml_backend_cuda_context & ctx, const ggml_cgraph * g, const int i) {
    ggml_tensor * sig = g->nodes[i];
    if (!hcf_unary(sig, GGML_UNARY_OP_SIGMOID)) {
        return 0;
    }
    int j = hcf_next(g, i, i + 8);
    if (j < 0) { return 0; }
    ggml_tensor * gscale = g->nodes[j];
    if (gscale->op != GGML_OP_SCALE || gscale->src[0] != sig) { return 0; }
    if ((j = hcf_next(g, j, i + 8)) < 0) { return 0; }
    ggml_tensor * post = g->nodes[j];
    if (post->op != GGML_OP_DSV4_HC_POST || post->src[2] != gscale || post->src[3] != nullptr) { return 0; }

    const ggml_tensor * bo  = post->src[0];
    const ggml_tensor * R   = post->src[1];
    const ggml_tensor * inj = sig->src[0];
    const int64_t N = bo->ne[0];
    const int64_t T = bo->ne[1];
    if (!hcf_f32(bo, N, T, 1) || !hcf_f32(R, N, HCF_HC, T) || !hcf_f32(inj, HCF_HC, T, 1) || !hcf_f32(post, N, HCF_HC, T) ||
            !hcf_f32(sig, HCF_HC, T, 1) || !hcf_f32(gscale, HCF_HC, T, 1) || N > INT_MAX) {
        return 0;
    }

    const int count = j - i + 1;
    int idxs[16];
    ggml_op ops[16];
    if (count > 16) { return 0; }
    for (int k = 0; k < count; ++k) {
        idxs[k] = i + k;
        ops[k]  = g->nodes[i + k]->op;
    }
    const int outputs[] = { j };
    if (!ggml_can_fuse_subgraph_ext(g, idxs, count, ops, outputs, 1)) {
        return 0;
    }

    hcf_args a{};
    a.R = (const float *) R->data;    a.sR1 = R->nb[1] / sizeof(float); a.sR2 = R->nb[2] / sizeof(float);
    a.bo = (const float *) bo->data;  a.sbo1 = bo->nb[1] / sizeof(float);
    a.inj = (const float *) inj->data; a.sinj0 = inj->nb[0] / sizeof(float); a.sinj1 = inj->nb[1] / sizeof(float);
    hcf_scale_params(gscale, a.g_scale, a.g_bias);
    a.N = (int) N;
    a.R_out = (float *) post->data;
    const int64_t n = N * HCF_HC * T;
    hcf_post<<<(n + 255) / 256, 256, 0, ctx.stream()>>>(a, (int) T, post->nb[1] / sizeof(float), post->nb[2] / sizeof(float));
    CUDA_CHECK(cudaGetLastError());
    return count - 1;
}

} // namespace

int ggml_cuda_hc_fused_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_UNARY && node->op != GGML_OP_RMS_NORM) {
        return 0;
    }
    if (!ggml_cuda_hc_fused_enabled(ggml_cuda_info().devices[ctx.device].cc) ||
            !ctx.stream_context().concurrent_events.empty()) {
        return 0;
    }

    hcf_match m;
    if (!hcf_match_structure(cgraph, i, m) || !hcf_match_shapes(m)) {
        return hcf_try_post(ctx, cgraph, i);
    }

    // every node in the range is the chain's: what it computes is read only inside the range, but for its outputs
    const int count = m.last - m.first + 1;
    int idxs[32];
    ggml_op ops[32];
    if (count > 32) {
        return hcf_try_post(ctx, cgraph, i);
    }
    for (int k = 0; k < count; ++k) {
        idxs[k] = m.first + k;
        ops[k]  = cgraph->nodes[m.first + k]->op;
    }
    int outputs[3];
    int n_out = 0;
    auto idx_of = [&](const ggml_tensor * t) {
        for (int k = 0; k < count; ++k) {
            if (cgraph->nodes[m.first + k] == t) {
                return m.first + k;
            }
        }
        return -1;
    };
    outputs[n_out++] = m.last;                                // the mixed stream
    outputs[n_out++] = idx_of(m.mm_i ? m.sc_i : m.sc_d);      // the inject rows (the merged SCALE holds them)
    if (m.post) {
        outputs[n_out++] = idx_of(m.post);                    // R'
    }
    for (int k = 0; k < n_out; ++k) {
        if (outputs[k] < 0) {
            return hcf_try_post(ctx, cgraph, i);
        }
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, count, ops, outputs, n_out)) {
        return hcf_try_post(ctx, cgraph, i);
    }

    const int64_t N = m.N, T = m.T, LR = m.LR, D = HCF_HC * N;
    const ggml_tensor * Wd = m.mm_d->src[0];
    const ggml_tensor * Wu = m.mm_u->src[0];
    const ggml_tensor * vo = m.mm_i ? m.sc_i : m.sc_d;

    hcf_args a{};
    a.R   = (const float *) m.R->data;
    a.sR1 = m.R->nb[1] / sizeof(float);
    a.sR2 = m.R->nb[2] / sizeof(float);
    if (m.post) {
        const ggml_tensor * bo  = m.post->src[0];
        const ggml_tensor * inj = m.sig->src[0];
        a.bo    = (const float *) bo->data;
        a.sbo1  = bo->nb[1] / sizeof(float);
        a.inj   = (const float *) inj->data;
        a.sinj0 = inj->nb[0] / sizeof(float);
        a.sinj1 = inj->nb[1] / sizeof(float);
        hcf_scale_params(m.gscale, a.g_scale, a.g_bias);
        a.apply = 1;
        a.R_out = (float *) m.post->data;
        a.sRo1  = m.post->nb[1] / sizeof(float);
        a.sRo2  = m.post->nb[2] / sizeof(float);
    }
    a.wn       = (const float *) m.mul->src[1]->data;
    a.Wd       = (const uint4 *) Wd->data;
    a.stride_d = (int) (Wd->nb[1] / 16);
    a.n_down   = (int) Wd->ne[1];
    if (m.mm_i) {
        a.Wi       = (const uint4 *) m.mm_i->src[0]->data;
        a.stride_i = (int) (m.mm_i->src[0]->nb[1] / 16);
        a.nrows    = (int) (LR + HCF_HC);
        hcf_scale_params(m.sc_i, a.s_inj, a.b_inj);
    } else {
        a.Wi       = a.Wd;
        a.stride_i = a.stride_d;
        a.nrows    = a.n_down;
    }
    a.N   = (int) N;
    a.eps = ggml_get_op_params_f32(m.norm, 0);
    hcf_scale_params(m.sc_d, a.s_lo, a.b_lo);
    if (!m.mm_i) {
        a.s_inj = a.s_lo; // one SCALE over the merged rows
        a.b_inj = a.b_lo;
    }
    a.n_lo  = (int) LR;
    a.fault = hcf_fault() ? 1 : 0;

    a.Wu       = (const uint4 *) Wu->data;
    a.stride_u = (int) (Wu->nb[1] / 16);
    a.s_mix    = ggml_get_op_params_f32(m.pre, 0);
    a.mixed    = (float *) m.pre->data;
    a.smix1    = m.pre->nb[1] / sizeof(float);
    a.vout     = (float *) vo->data;
    a.svout1   = vo->nb[1] / sizeof(float);
    a.vout_row0 = m.mm_i ? (int) LR : 0;
    a.vout_rows = m.mm_i ? HCF_HC : a.nrows;

    ggml_cuda_pool_alloc<float> scratch(ctx.pool(), (size_t) T * (D + a.nrows + HCF_HC));
    a.Rp = scratch.get();
    a.v  = a.Rp + T * D;
    a.rs = a.v + T * a.nrows;

    const int RW = hcf_pick_rw(a.nrows, ggml_cuda_info().devices[ctx.device].nsm);
    hcf_log_once(m, RW);

    cudaStream_t stream = ctx.stream();
    switch (T) {
        case 1: hcf_launch<1>(a, RW, stream); break;
        case 2: hcf_launch<2>(a, RW, stream); break;
        case 3: hcf_launch<3>(a, RW, stream); break;
        case 4: hcf_launch<4>(a, RW, stream); break;
        case 5: hcf_launch<5>(a, RW, stream); break;
        case 6: hcf_launch<6>(a, RW, stream); break;
        case 7: hcf_launch<7>(a, RW, stream); break;
        case 8: hcf_launch<8>(a, RW, stream); break;
        default: GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());
    return count - 1;
}

#else // GGML_USE_HIP || GGML_USE_MUSA

bool ggml_cuda_hc_fused_enabled(const int cc) {
    GGML_UNUSED(cc);
    return false;
}

int ggml_cuda_hc_fused_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(cgraph);
    GGML_UNUSED(i);
    return 0;
}

#endif // !GGML_USE_HIP && !GGML_USE_MUSA
