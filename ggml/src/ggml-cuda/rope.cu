#include "convert.cuh"
#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/common-reduce.cuh"
#include "ggml-cuda/common-fastdiv.cuh"
#include "ggml-cuda/common-math.cuh"
#include "ggml.h"
#include "rope.cuh"

struct rope_corr_dims {
    float v[2];
};


struct mrope_sections {
    int v[4];
};

static __device__ float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / max(0.001f, high - low);
    return 1.0f - min(1.0f, max(0.0f, y));
}

// YaRN algorithm based on LlamaYaRNScaledRotaryEmbedding.py from https://github.com/jquesnelle/yarn
// MIT licensed. Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng.
template<bool forward>
static __device__ void rope_yarn(
        const float theta_extrap, const float freq_scale, const rope_corr_dims corr_dims, const int64_t i0, const float ext_factor,
        float mscale, float & cos_theta, float & sin_theta) {
    // Get n-d rotational scaling corrected for extrapolation
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp(corr_dims.v[0], corr_dims.v[1], i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        // Get n-d magnitude scaling corrected for interpolation
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    cos_theta = cosf(theta) * mscale;
    sin_theta = sinf(theta) * mscale;
    if (!forward) {
        sin_theta *= -1.0f;
    }
}

template <bool forward, bool has_ff, typename T, typename D>
static __global__ void rope_norm(const T *            x,
                                 D *                  dst,
                                 const int            ne00,
                                 const int            ne01,
                                 const int            ne02,
                                 const int            s01,
                                 const int            s02,
                                 const int            s03,
                                 const int            s1,
                                 const int            s2,
                                 const int            s3,
                                 const int            n_dims,
                                 const int            n_offs,
                                 const int32_t *      pos,
                                 const float          freq_scale,
                                 const float          ext_factor,
                                 const float          attn_factor,
                                 const rope_corr_dims corr_dims,
                                 const float          theta_scale,
                                 const float *        freq_factors,
                                 const int64_t *      row_indices,
                                 const int            set_rows_stride,
                                 const bool           inplace) {
    const int i0 = 2*(blockDim.y*blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 + i1 * s01 + i2 * s02 + i3 * s03;
    // Fusion optimization: ROPE + VIEW + SET_ROWS.
    // The rope output is viewed as a 1D tensor and offset based on a row index in row_indices.
    if (set_rows_stride != 0) {
        idst = i1 * s1 + i0;
        idst += row_indices[i2] * set_rows_stride;
    }

    const auto & store_coaelsced = [&](float x0, float x1) {
        if constexpr (std::is_same_v<float, D>) {
            float2 v = make_float2(x0, x1);
            ggml_cuda_memcpy_1<8>(dst + idst, &v);
        } else if constexpr (std::is_same_v<half, D>) {
            half2 v = make_half2(x0, x1);
            ggml_cuda_memcpy_1<4>(dst + idst, &v);
        } else if constexpr (std::is_same_v<nv_bfloat16, D>) {
            const __align__(4) nv_bfloat16 v[2] = { ggml_cuda_cast<nv_bfloat16>(x0), ggml_cuda_cast<nv_bfloat16>(x1) };
            ggml_cuda_memcpy_1<sizeof(v)>(dst + idst, v);
        }
    };
    if (i0 < n_offs || i0 >= n_offs + n_dims) {
        if (inplace) {
            return;
        }
        store_coaelsced(ggml_cuda_cast<float>(x[ix + 0]), ggml_cuda_cast<float>(x[ix + 1]));
        return;
    }

    const int iw = i0 - n_offs; // relative idx

    const float theta_base = pos[i2]*powf(theta_scale, iw/2.0f);

    const float freq_factor = has_ff ? freq_factors[iw/2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, iw, ext_factor, attn_factor, cos_theta, sin_theta);

    const float x0 = ggml_cuda_cast<float>(x[ix + 0]);
    const float x1 = ggml_cuda_cast<float>(x[ix + 1]);

    store_coaelsced(x0 * cos_theta - x1 * sin_theta, x0 * sin_theta + x1 * cos_theta);
}

template <bool forward, bool has_ff, typename T, typename D>
static __global__ void rope_neox(const T *            x,
                                 D *                  dst,
                                 const int            ne00,
                                 const int            ne01,
                                 const int            ne02,
                                 const int            s01,
                                 const int            s02,
                                 const int            s03,
                                 const int            s1,
                                 const int            s2,
                                 const int            s3,
                                 const int            n_dims,
                                 const int            n_offs,
                                 const int32_t *      pos,
                                 const float          freq_scale,
                                 const float          ext_factor,
                                 const float          attn_factor,
                                 const rope_corr_dims corr_dims,
                                 const float          theta_scale,
                                 const float *        freq_factors,
                                 const int64_t *      row_indices,
                                 const int            set_rows_stride,
                                 const bool           inplace) {
    ggml_cuda_pdl_lc();
    const int i0 = 2*(blockDim.y*blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 / 2 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 / 2 + i1 * s01 + i2 * s02 + i3 * s03;
    ggml_cuda_pdl_sync();

    // Fusion optimization: ROPE + VIEW + SET_ROWS.
    // The rope output is viewed as a 1D tensor and offset based on a row index in row_indices.
    if (set_rows_stride != 0) {
        idst = i1 * s1 + i0 / 2;
        idst += row_indices[i2] * set_rows_stride;
    }

    if (i0 < n_offs || i0 >= n_offs + n_dims) {
        if (inplace) {
            return;
        }
        dst[idst + i0 / 2 + 0] = ggml_cuda_cast<D>(x[ix + i0 / 2 + 0]);
        dst[idst + i0 / 2 + 1] = ggml_cuda_cast<D>(x[ix + i0 / 2 + 1]);

        return;
    }

    const int iw = i0 - n_offs; // relative idx

    const float theta_base = pos[i2]*powf(theta_scale, iw/2.0f);

    const float freq_factor = has_ff ? freq_factors[iw/2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, iw, ext_factor, attn_factor, cos_theta, sin_theta);

    // idst/ix point at channel i0/2; the first channel of the rotated pair is n_offs + iw/2 = i0/2 + n_offs/2
    const float x0 = ggml_cuda_cast<float>(x[ix + n_offs/2 + 0]);
    const float x1 = ggml_cuda_cast<float>(x[ix + n_offs/2 + n_dims/2]);

    dst[idst + n_offs/2 + 0]          = ggml_cuda_cast<D>(x0 * cos_theta - x1 * sin_theta);
    dst[idst + n_offs/2 + n_dims / 2] = ggml_cuda_cast<D>(x0 * sin_theta + x1 * cos_theta);
}

static __device__ __forceinline__ int rope_mrope_pos_idx(
        const int iw, const int channel, const int nchannels,
        const mrope_sections sections, const bool is_imrope) {
    const int sect_dims = sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
    const int sec_w     = sections.v[1] + sections.v[0];
    const int sector    = (iw / 2) % sect_dims;

    if (is_imrope) {
        if (sector % 3 == 1 && sector < 3 * sections.v[1]) {
            return channel + nchannels * 1;
        } else if (sector % 3 == 2 && sector < 3 * sections.v[2]) {
            return channel + nchannels * 2;
        } else if (sector % 3 == 0 && sector < 3 * sections.v[0]) {
            return channel;
        } else {
            return channel + nchannels * 3;
        }
    } else {
        if (sector < sections.v[0]) {
            return channel;
        } else if (sector < sec_w) {
            return channel + nchannels * 1;
        } else if (sector < sec_w + sections.v[2]) {
            return channel + nchannels * 2;
        } else {
            return channel + nchannels * 3;
        }
    }
}

template <bool forward, bool has_ff, typename T, typename D>
static __global__ void rope_multi(const T *            x,
                                  D *                  dst,
                                  const int            ne00,
                                  const int            ne01,
                                  const int            ne02,
                                  const int            s01,
                                  const int            s02,
                                  const int            s03,
                                  const int            s1,
                                  const int            s2,
                                  const int            s3,
                                  const int            n_dims,
                                  const int            n_offs,
                                  const int32_t *      pos,
                                  const float          freq_scale,
                                  const float          ext_factor,
                                  const float          attn_factor,
                                  const rope_corr_dims corr_dims,
                                  const float          theta_scale,
                                  const float *        freq_factors,
                                  const mrope_sections sections,
                                  const bool           is_imrope,
                                  const int64_t *      row_indices,
                                  const int            set_rows_stride,
                                  const bool           inplace) {
    const int i0 = 2 * (blockDim.y * blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 / 2 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 / 2 + i1 * s01 + i2 * s02 + i3 * s03;

    ggml_cuda_pdl_sync();

    // Fusion optimization: ROPE + VIEW + SET_ROWS.
    // The rope output is viewed as a 1D tensor and offset based on a row index in row_indices.
    if (set_rows_stride != 0) {
        idst = i1 * s1 + i0 / 2;
        idst += row_indices[i2] * set_rows_stride;
    }

    if (i0 < n_offs || i0 >= n_offs + n_dims) {
        if (inplace) {
            return;
        }
        dst[idst + i0/2 + 0] = ggml_cuda_cast<D>(x[ix + i0/2 + 0]);
        dst[idst + i0/2 + 1] = ggml_cuda_cast<D>(x[ix + i0/2 + 1]);

        return;
    }

    const int iw = i0 - n_offs; // relative idx

    const float theta_base = pos[rope_mrope_pos_idx(iw, i2, ne02, sections, is_imrope)] * powf(theta_scale, iw / 2.0f);

    const float freq_factor = has_ff ? freq_factors[iw/2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, iw, ext_factor, attn_factor, cos_theta, sin_theta);

    // idst/ix point at channel i0/2; the first channel of the rotated pair is n_offs + iw/2 = i0/2 + n_offs/2
    const float x0 = ggml_cuda_cast<float>(x[ix + n_offs/2 + 0]);
    const float x1 = ggml_cuda_cast<float>(x[ix + n_offs/2 + n_dims/2]);

    dst[idst + n_offs/2 + 0]        = ggml_cuda_cast<D>(x0*cos_theta - x1*sin_theta);
    dst[idst + n_offs/2 + n_dims/2] = ggml_cuda_cast<D>(x0*sin_theta + x1*cos_theta);
}

template <bool forward, bool has_ff, typename T>
static __global__ void rope_vision(const T *            x,
                                   T *                  dst,
                                   const int            ne00,
                                   const int            ne01,
                                   const int            ne02,
                                   const int            s01,
                                   const int            s02,
                                   const int            s03,
                                   const int            s1,
                                   const int            s2,
                                   const int            s3,
                                   const int            n_dims,
                                   const int32_t *      pos,
                                   const float          freq_scale,
                                   const float          ext_factor,
                                   const float          attn_factor,
                                   const rope_corr_dims corr_dims,
                                   const float          theta_scale,
                                   const float *        freq_factors,
                                   const mrope_sections sections) {
    const int i0 = 2*(blockDim.y*blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 / 2 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 / 2 + i1 * s01 + i2 * s02 + i3 * s03;

    ggml_cuda_pdl_sync();
    const int sect_dims = sections.v[0] + sections.v[1];
    const int sec_w     = sections.v[1] + sections.v[0];
    const int sector    = (i0 / 2) % sect_dims;

    float theta_base = 0.0;
    if (sector < sections.v[0]) {
        const int p = sector;
        theta_base  = pos[i2] * powf(theta_scale, p);
    } else if (sector >= sections.v[0] && sector < sec_w) {
        const int p = sector - sections.v[0];
        theta_base  = pos[i2 + ne02] * powf(theta_scale, p);
    }

    const float freq_factor = has_ff ? freq_factors[i0/2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);

    const float x0 = ggml_cuda_cast<float>(x[ix + 0]);
    const float x1 = ggml_cuda_cast<float>(x[ix + n_dims]);

    dst[idst + 0]      = ggml_cuda_cast<T>(x0*cos_theta - x1*sin_theta);
    dst[idst + n_dims] = ggml_cuda_cast<T>(x0*sin_theta + x1*cos_theta);
}

template <bool forward, typename T, typename D>
static void rope_norm_cuda(const T *            x,
                           D *                  dst,
                           const int            ne00,
                           const int            ne01,
                           const int            ne02,
                           const int            s01,
                           const int            s02,
                           const int            s03,
                           const int            s1,
                           const int            s2,
                           const int            s3,
                           const int            n_dims,
                           const int            n_offs,
                           const int            nr,
                           const int32_t *      pos,
                           const float          freq_scale,
                           const float          freq_base,
                           const float          ext_factor,
                           const float          attn_factor,
                           const rope_corr_dims corr_dims,
                           const float *        freq_factors,
                           const int64_t *      row_indices,
                           const int            set_rows_stride,
                           const bool           inplace,
                           cudaStream_t         stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    if (freq_factors == nullptr) {
        rope_norm<forward, false><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride, inplace);
    } else {
        rope_norm<forward, true><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride, inplace);
    }
}

template <bool forward, typename T, typename D>
static void rope_neox_cuda(const T *            x,
                           D *                  dst,
                           const int            ne00,
                           const int            ne01,
                           const int            ne02,
                           const int            s01,
                           const int            s02,
                           const int            s03,
                           const int            s1,
                           const int            s2,
                           const int            s3,
                           const int            n_dims,
                           const int            n_offs,
                           const int            nr,
                           const int32_t *      pos,
                           const float          freq_scale,
                           const float          freq_base,
                           const float          ext_factor,
                           const float          attn_factor,
                           const rope_corr_dims corr_dims,
                           const float *        freq_factors,
                           const int64_t *      row_indices,
                           const int            set_rows_stride,
                           const bool           inplace,
                           cudaStream_t         stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);
    const ggml_cuda_kernel_launch_params launch_params = {block_nums, block_dims, 0, stream};

    if (freq_factors == nullptr) {
        ggml_cuda_kernel_launch(rope_neox<forward, false, T, D>, launch_params,
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride, inplace);
    } else {
        ggml_cuda_kernel_launch(rope_neox<forward, true, T, D>, launch_params,
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride, inplace);
    }
}

template <bool forward, typename T, typename D>
static void rope_multi_cuda(const T *            x,
                            D *                  dst,
                            const int            ne00,
                            const int            ne01,
                            const int            ne02,
                            const int            s01,
                            const int            s02,
                            const int            s03,
                            const int            s1,
                            const int            s2,
                            const int            s3,
                            const int            n_dims,
                            const int            n_offs,
                            const int            nr,
                            const int32_t *      pos,
                            const float          freq_scale,
                            const float          freq_base,
                            const float          ext_factor,
                            const float          attn_factor,
                            const rope_corr_dims corr_dims,
                            const float *        freq_factors,
                            const mrope_sections sections,
                            const bool           is_imrope,
                            const int64_t *      row_indices,
                            const int            set_rows_stride,
                            const bool           inplace,
                            cudaStream_t         stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    if (freq_factors == nullptr) {
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        ggml_cuda_kernel_launch(rope_multi<forward, false, T, D>, launch_params,
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections, is_imrope, row_indices, set_rows_stride, inplace);
    } else {
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        ggml_cuda_kernel_launch(rope_multi<forward, true, T, D>, launch_params,
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections, is_imrope, row_indices, set_rows_stride, inplace);
    }
}

template <bool forward, typename T>
static void rope_vision_cuda(const T *            x,
                             T *                  dst,
                             const int            ne00,
                             const int            ne01,
                             const int            ne02,
                             const int            s01,
                             const int            s02,
                             const int            s03,
                             const int            s1,
                             const int            s2,
                             const int            s3,
                             const int            n_dims,
                             const int            nr,
                             const int32_t *      pos,
                             const float          freq_scale,
                             const float          freq_base,
                             const float          ext_factor,
                             const float          attn_factor,
                             const rope_corr_dims corr_dims,
                             const float *        freq_factors,
                             const mrope_sections sections,
                             cudaStream_t         stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);
    // break down (head_dim, heads, seq) into (CUDA_ROPE_BLOCK_SIZE, x, heads * seq)
    // where x ~= ceil(head_dim / CUDA_ROPE_BLOCK_SIZE);

    const float theta_scale = powf(freq_base, -2.0f/n_dims);

    if (freq_factors == nullptr) {
        rope_vision<forward, false, T><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections);
    } else {
        rope_vision<forward, true, T><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections);
    }
}

template <bool forward>
void ggml_cuda_op_rope_impl(ggml_backend_cuda_context & ctx,
                            ggml_tensor *               dst,
                            const ggml_tensor *         fused_out = nullptr) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    const float * src0_d = (const float *)src0->data;
    const float * src1_d = (const float *)src1->data;

    void *          dst_d           = dst->data;
    const int64_t * row_indices     = nullptr;
    ggml_type       dst_type        = dst->type;
    int             set_rows_stride = 0;

    // fused_out is the SET_ROWS (ROPE+VIEW+SET_ROWS) or the CPY (ROPE+CPY) that takes the rope result, it is written instead of dst
    if (fused_out != nullptr) {
        GGML_ASSERT(forward);
        dst_d    = fused_out->data;
        dst_type = fused_out->type;
        if (fused_out->op == GGML_OP_SET_ROWS) {
            row_indices     = (const int64_t *) fused_out->src[1]->data;
            set_rows_stride = fused_out->nb[1] / ggml_type_size(fused_out->type);
        }
    }
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_F16 ||  dst->type == GGML_TYPE_BF16);
    // When not fused, src0 and dst types must match
    // When fused (ROPE+VIEW+SET_ROWS or ROPE+CPY), the fused output can have another type (dst_type), the dispatch below checks the type pairs
    GGML_ASSERT(src0->type == dst->type || (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16));

    const int64_t ne00 = src0->ne[0]; // head dims
    const int64_t ne01 = src0->ne[1]; // num heads
    const int64_t ne02 = src0->ne[2]; // num heads
    const int64_t nr = ggml_nrows(src0);

    const size_t s01 = src0->nb[1] / ggml_type_size(src0->type);
    const size_t s02 = src0->nb[2] / ggml_type_size(src0->type);
    const size_t s03 = src0->nb[3] / ggml_type_size(src0->type);

    const size_t s1 = dst->nb[1] / ggml_type_size(dst->type);
    const size_t s2 = dst->nb[2] / ggml_type_size(dst->type);
    const size_t s3 = dst->nb[3] / ggml_type_size(dst->type);

    //const int n_past     = ((int32_t *) dst->op_params)[0];
    const int n_dims     = ((int32_t *) dst->op_params)[1];
    const int mode       = ((int32_t *) dst->op_params)[2];
    const int n_ctx_orig = ((int32_t *) dst->op_params)[4];
    const int n_offs     = ((int32_t *) dst->op_params)[15];
    mrope_sections sections;

    // when dst aliases src0, the channels outside the rotated window already hold the correct data
    const bool inplace = dst_d == src0->data;

    // RoPE alteration for extended context
    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;

    memcpy(&freq_base,   (int32_t *) dst->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (int32_t *) dst->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (int32_t *) dst->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (int32_t *) dst->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (int32_t *) dst->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (int32_t *) dst->op_params + 10, sizeof(float));
    memcpy(&sections.v,  (int32_t *) dst->op_params + 11, sizeof(int)*4);

    const bool is_neox = mode & GGML_ROPE_TYPE_NEOX;
    const bool is_mrope = mode & GGML_ROPE_TYPE_MROPE;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;
    const bool is_vision = mode == GGML_ROPE_TYPE_VISION;

    if (is_mrope) {
        GGML_ASSERT(sections.v[0] > 0 || sections.v[1] > 0 || sections.v[2] > 0);
    }

    if (is_vision) {
        GGML_ASSERT(n_dims == ne00/2);
        GGML_ASSERT(n_offs == 0); // offset not supported for vision, as the rotated pairs span the whole row
    }

    const int32_t * pos = (const int32_t *) src1_d;

    const float * freq_factors = nullptr;
    if (src2 != nullptr) {
        freq_factors = (const float *) src2->data;
    }

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(dst), corr_dims.v);

    // compute
    if (is_neox) {
        if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32) {
            rope_neox_cuda<forward, float, float>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02,
                                                  s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                  ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                  set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
            rope_neox_cuda<forward, float, half>((const float *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                 s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                 ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                 set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F16 && dst_type == GGML_TYPE_F16) {
            rope_neox_cuda<forward, half, half>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_BF16) {
            rope_neox_cuda<forward, nv_bfloat16, nv_bfloat16>((const nv_bfloat16 *) src0_d, (nv_bfloat16 *) dst_d, ne00, ne01, ne02, s01, s02,
                                                              s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                              ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                              set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F16) {
            rope_neox_cuda<forward, nv_bfloat16, half>((const nv_bfloat16 *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                       s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                       ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                       set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F32) {
            rope_neox_cuda<forward, nv_bfloat16, float>((const nv_bfloat16 *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02,
                                                        s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                        ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                        set_rows_stride, inplace, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    } else if (is_mrope && !is_vision) {
        if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32) {
            rope_multi_cuda<forward, float, float>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02,
                                                   s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                   ext_factor, attn_factor, corr_dims, freq_factors, sections, is_imrope,
                                                   row_indices, set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
            rope_multi_cuda<forward, float, half>((const float *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                  s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                  ext_factor, attn_factor, corr_dims, freq_factors, sections, is_imrope,
                                                  row_indices, set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F16 && dst_type == GGML_TYPE_F16) {
            rope_multi_cuda<forward, half, half>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                 s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                 ext_factor, attn_factor, corr_dims, freq_factors, sections, is_imrope,
                                                 row_indices, set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_BF16) {
            rope_multi_cuda<forward, nv_bfloat16, nv_bfloat16>((const nv_bfloat16 *) src0_d, (nv_bfloat16 *) dst_d, ne00, ne01, ne02, s01, s02,
                                                               s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                               ext_factor, attn_factor, corr_dims, freq_factors, sections, is_imrope,
                                                               row_indices, set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F16) {
            rope_multi_cuda<forward, nv_bfloat16, half>((const nv_bfloat16 *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                        s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                        ext_factor, attn_factor, corr_dims, freq_factors, sections, is_imrope,
                                                        row_indices, set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F32) {
            rope_multi_cuda<forward, nv_bfloat16, float>((const nv_bfloat16 *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02,
                                                         s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                         ext_factor, attn_factor, corr_dims, freq_factors, sections, is_imrope,
                                                         row_indices, set_rows_stride, inplace, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    } else if (is_vision) {
        if (src0->type == GGML_TYPE_F32) {
            rope_vision_cuda<forward>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02, s03, s1,
                                      s2, s3, n_dims, nr, pos, freq_scale, freq_base, ext_factor, attn_factor,
                                      corr_dims, freq_factors, sections, stream);
        } else if (src0->type == GGML_TYPE_F16) {
            rope_vision_cuda<forward>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02, s03, s1,
                                      s2, s3, n_dims, nr, pos, freq_scale, freq_base, ext_factor, attn_factor,
                                      corr_dims, freq_factors, sections, stream);
        } else if (src0->type == GGML_TYPE_BF16) {
            rope_vision_cuda<forward>((const nv_bfloat16 *) src0_d, (nv_bfloat16 *) dst_d, ne00, ne01, ne02, s01, s02, s03, s1,
                                      s2, s3, n_dims, nr, pos, freq_scale, freq_base, ext_factor, attn_factor,
                                      corr_dims, freq_factors, sections, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    } else {
        if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32) {
            rope_norm_cuda<forward, float, float>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02,
                                                  s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                  ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                  set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
            rope_norm_cuda<forward, float, half>((const float *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                 s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                 ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                 set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F16 && dst_type == GGML_TYPE_F16) {
            rope_norm_cuda<forward, half, half>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_BF16) {
            rope_norm_cuda<forward, nv_bfloat16, nv_bfloat16>((const nv_bfloat16 *) src0_d, (nv_bfloat16 *) dst_d, ne00, ne01, ne02, s01, s02,
                                                              s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                              ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                              set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F16) {
            rope_norm_cuda<forward, nv_bfloat16, half>((const nv_bfloat16 *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                       s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                       ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                       set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F32) {
            rope_norm_cuda<forward, nv_bfloat16, float>((const nv_bfloat16 *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02,
                                                        s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                        ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                        set_rows_stride, inplace, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    }
}

void ggml_cuda_op_rope(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_rope_impl<true>(ctx, dst);
}

void ggml_cuda_op_rope_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_rope_impl<false>(ctx, dst);
}

void ggml_cuda_op_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * rope, ggml_tensor * out) {
    ggml_cuda_op_rope_impl<true>(ctx, rope, out);
}

// fused RMS_NORM + MUL + ROPE (+ VIEW + SET_ROWS or + CPY)
// one block per row: block_reduce gives the norm scale, then each thread applies mul and rope to the elements it owns
template <int block_size, bool has_ff, typename T, typename D, bool supports_mrope>
static __global__ void rms_norm_mul_rope(
        const T * x, D * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t s1, const int64_t s2, const int64_t s3,
        const float eps,
        const float * mul,
        const int64_t mul_s01, const int64_t mul_s02, const int64_t mul_s03,
        const uint3 mul_ncols_packed, const uint3 mul_nrows_packed,
        const uint3 mul_nchannels_packed, const uint3 mul_nsamples_packed,
        const int n_dims, const int32_t * pos,
        const float freq_scale, const float ext_factor, const float attn_factor,
        const rope_corr_dims corr_dims, const float theta_scale,
        const float * freq_factors,
        const mrope_sections sections,
        const int64_t * row_indices, const int set_rows_stride,
        const bool is_neox, const bool is_mrope, const bool is_imrope) {
    ggml_cuda_pdl_lc();
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const T * xc = x + sample*s03 + channel*s02 + row*s01;

            const uint32_t mul_row     = fastmodulo(row,     mul_nrows_packed);
            const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
            const uint32_t mul_sample  = fastmodulo(sample,  mul_nsamples_packed);
            const float * mulc = mul + mul_sample*mul_s03 + mul_channel*mul_s02 + mul_row*mul_s01;

            float tmp = 0.0f;

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = ggml_cuda_cast<float>(xc[col]);
                tmp += xi * xi;
            }

            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            const float scale = rsqrtf(tmp/ncols + eps);

            int64_t idst = sample*s3 + channel*s2 + row*s1;
            if (set_rows_stride != 0) {
                idst = row*s1 + row_indices[channel]*set_rows_stride;
            }
            D * dstc = dst + idst;

            for (int i0 = 2*tid; i0 < ncols; i0 += 2*block_size) {
                int ix0;
                int ix1;
                if ((is_neox || (supports_mrope && is_mrope)) && i0 < n_dims) {
                    ix0 = i0/2;
                    ix1 = i0/2 + n_dims/2;
                } else {
                    ix0 = i0 + 0;
                    ix1 = i0 + 1;
                }

                const float x0 = scale * ggml_cuda_cast<float>(xc[ix0]) * mulc[fastmodulo(ix0, mul_ncols_packed)];
                const float x1 = scale * ggml_cuda_cast<float>(xc[ix1]) * mulc[fastmodulo(ix1, mul_ncols_packed)];

                if (i0 >= n_dims) {
                    dstc[ix0] = ggml_cuda_cast<D>(x0);
                    dstc[ix1] = ggml_cuda_cast<D>(x1);
                    continue;
                }

                const int pos_idx = supports_mrope && is_mrope ? rope_mrope_pos_idx(i0, channel, nchannels, sections, is_imrope) : channel;

                const float theta_base  = pos[pos_idx]*powf(theta_scale, i0/2.0f);
                const float freq_factor = has_ff ? freq_factors[i0/2] : 1.0f;

                float cos_theta;
                float sin_theta;
                rope_yarn<true>(theta_base/freq_factor, freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);

                dstc[ix0] = ggml_cuda_cast<D>(x0*cos_theta - x1*sin_theta);
                dstc[ix1] = ggml_cuda_cast<D>(x0*sin_theta + x1*cos_theta);
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

// GGML_CUDA_NORM_ROPE_BS: unset or 0, 256 threads a row below 1,024 columns and 1,024 from there, as in b12674 and every
// measured run (each row's sum of squares in that order, the same for one token and for several); 1, upstream #32500's
// sizes, 32 to 256 threads by the row length and whether the launch has more than one token
static bool rms_norm_mul_rope_upstream_bs() {
    static const bool upstream_bs = [] {
        const char * env = getenv("GGML_CUDA_NORM_ROPE_BS");
        return env != nullptr && atoi(env) == 1;
    }();
    return upstream_bs;
}

template <typename T, typename D>
static void rms_norm_mul_rope_cuda(
        const T * x, D * dst,
        const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t s1, const int64_t s2, const int64_t s3,
        const float eps,
        const float * mul,
        const int64_t mul_s01, const int64_t mul_s02, const int64_t mul_s03,
        const uint32_t mul_ncols, const uint32_t mul_nrows,
        const uint32_t mul_nchannels, const uint32_t mul_nsamples,
        const int n_dims, const int32_t * pos,
        const float freq_scale, const float freq_base, const float ext_factor, const float attn_factor,
        const rope_corr_dims corr_dims,
        const float * freq_factors,
        const mrope_sections sections,
        const int64_t * row_indices, const int set_rows_stride,
        const bool is_neox, const bool is_mrope, const bool is_imrope, cudaStream_t stream) {
    GGML_ASSERT(ncols % 2 == 0);

    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));

    const float theta_scale = powf(freq_base, -2.0f/n_dims);

    const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
    const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
    const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
    const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);

    auto launch_block = [&](auto bs_tag, auto mrope_tag) {
        constexpr int block_size = decltype(bs_tag)::value;
        constexpr bool supports_mrope = decltype(mrope_tag)::value;
        const dim3 block_dims(block_size, 1, 1);
        const size_t shmem = block_size > WARP_SIZE ? 32 * sizeof(float) : 0;
        const ggml_cuda_kernel_launch_params launch_params = {blocks_num, block_dims, shmem, stream};
        if (freq_factors == nullptr) {
            ggml_cuda_kernel_launch(rms_norm_mul_rope<block_size, false, T, D, supports_mrope>, launch_params,
                x, dst, ncols, nchannels, nsamples, s01, s02, s03, s1, s2, s3, eps, mul, mul_s01, mul_s02, mul_s03,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                n_dims, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale,
                freq_factors, sections, row_indices, set_rows_stride, is_neox, is_mrope, is_imrope);
        } else {
            ggml_cuda_kernel_launch(rms_norm_mul_rope<block_size, true, T, D, supports_mrope>, launch_params,
                x, dst, ncols, nchannels, nsamples, s01, s02, s03, s1, s2, s3, eps, mul, mul_s01, mul_s02, mul_s03,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                n_dims, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale,
                freq_factors, sections, row_indices, set_rows_stride, is_neox, is_mrope, is_imrope);
        }
    };

    // the fork's block sizes unless GGML_CUDA_NORM_ROPE_BS=1 (rms_norm_mul_rope_upstream_bs)
    if (!rms_norm_mul_rope_upstream_bs()) {
        if (ncols < 1024) {
            if (!is_mrope) {
                launch_block(std::integral_constant<int, 256>{}, std::false_type{});
            } else {
                launch_block(std::integral_constant<int, 256>{}, std::true_type{});
            }
        } else {
            if (!is_mrope) {
                launch_block(std::integral_constant<int, 1024>{}, std::false_type{});
            } else {
                launch_block(std::integral_constant<int, 1024>{}, std::true_type{});
            }
        }
        return;
    }

    // Keep the wider launch and compile out multi-axis indexing for single-token NEOX.
    if (is_neox && !is_mrope && nchannels == 1 && nsamples == 1 && ncols <= 8 * WARP_SIZE) {
        launch_block(std::integral_constant<int, 256>{}, std::false_type{});
    } else if (ncols <= 2 * WARP_SIZE) {
        launch_block(std::integral_constant<int, WARP_SIZE>{}, std::true_type{});
    } else if (ncols <= 4 * WARP_SIZE) {
        launch_block(std::integral_constant<int, 2 * WARP_SIZE>{}, std::true_type{});
    } else if (ncols <= 8 * WARP_SIZE) {
        if (nchannels == 1 && nsamples == 1) {
            launch_block(std::integral_constant<int, 256>{}, std::true_type{});
        } else {
            launch_block(std::integral_constant<int, 2 * WARP_SIZE>{}, std::true_type{});
        }
    } else if (ncols < 1024) {
        launch_block(std::integral_constant<int, 256>{}, std::true_type{});
    } else {
        launch_block(std::integral_constant<int, 1024>{}, std::true_type{});
    }
}

// the arguments of rms_norm_mul_rope_cuda for RMS_NORM + MUL + ROPE (+ VIEW + SET_ROWS or + CPY)
struct rms_norm_mul_rope_params {
    const void    * x;         // F32 or BF16 (x_type)
    ggml_type       x_type;
    void          * dst;
    ggml_type       dst_type;
    int64_t         ne[4];
    int64_t         s01, s02, s03, s1, s2, s3;
    float           eps;
    const float   * mul;
    int64_t         mul_s01, mul_s02, mul_s03;
    int64_t         mul_ne[4];
    int             n_dims;
    const int32_t * pos;
    float           freq_scale, freq_base, ext_factor, attn_factor;
    rope_corr_dims  corr_dims;
    const float   * freq_factors;
    const int64_t * row_indices;
    int             set_rows_stride;
    bool            is_neox;
    bool            is_mrope;   // M-RoPE and IMROPE (upstream #32500): only with GGML_CUDA_NORM_ROPE_MROPE=1
    bool            is_imrope;
    mrope_sections  sections;
};

static rms_norm_mul_rope_params rms_norm_mul_rope_get_params(
        const ggml_tensor * rms_norm, const ggml_tensor * mul, const ggml_tensor * rope, const ggml_tensor * out) {
    rms_norm_mul_rope_params p;

    const ggml_tensor * x = rms_norm->src[0];
    const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    GGML_ASSERT(x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_BF16);
    GGML_ASSERT(mul_src->type == GGML_TYPE_F32);
    GGML_ASSERT(rope->type == x->type);

    p.dst             = rope->data;
    p.dst_type        = rope->type;
    p.row_indices     = nullptr;
    p.set_rows_stride = 0;

    // out is the SET_ROWS or the CPY that takes the rope result, it is written instead of rope
    if (out != nullptr) {
        p.dst      = out->data;
        p.dst_type = out->type;
        if (out->op == GGML_OP_SET_ROWS) {
            p.row_indices     = (const int64_t *) out->src[1]->data;
            p.set_rows_stride = out->nb[1] / ggml_type_size(out->type);
        }
    }

    p.n_dims             = ((const int32_t *) rope->op_params)[1];
    const int mode       = ((const int32_t *) rope->op_params)[2];
    const int n_ctx_orig = ((const int32_t *) rope->op_params)[4];

    float beta_fast;
    float beta_slow;
    mrope_sections sections;

    memcpy(&p.freq_base,   (const int32_t *) rope->op_params +  5, sizeof(float));
    memcpy(&p.freq_scale,  (const int32_t *) rope->op_params +  6, sizeof(float));
    memcpy(&p.ext_factor,  (const int32_t *) rope->op_params +  7, sizeof(float));
    memcpy(&p.attn_factor, (const int32_t *) rope->op_params +  8, sizeof(float));
    memcpy(&beta_fast,     (const int32_t *) rope->op_params +  9, sizeof(float));
    memcpy(&beta_slow,     (const int32_t *) rope->op_params + 10, sizeof(float));
    memcpy(&sections.v,    (const int32_t *) rope->op_params + 11, sizeof(int) * 4);

    p.is_neox   = mode & GGML_ROPE_TYPE_NEOX;
    p.is_mrope  = (mode & GGML_ROPE_TYPE_MROPE) != 0;
    p.is_imrope = mode == GGML_ROPE_TYPE_IMROPE;
    p.sections  = sections;

    p.pos = (const int32_t *) rope->src[1]->data;

    p.freq_factors = rope->src[2] != nullptr ? (const float *) rope->src[2]->data : nullptr;

    ggml_rope_yarn_corr_dims(p.n_dims, n_ctx_orig, p.freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(rope), p.corr_dims.v);

    const size_t ts0 = ggml_type_size(x->type);
    GGML_ASSERT(x->nb[0] == ts0);
    p.s01 = x->nb[1] / ts0;
    p.s02 = x->nb[2] / ts0;
    p.s03 = x->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    p.mul_s01 = mul_src->nb[1] / ts_mul;
    p.mul_s02 = mul_src->nb[2] / ts_mul;
    p.mul_s03 = mul_src->nb[3] / ts_mul;

    const size_t ts_dst = ggml_type_size(rope->type);
    p.s1 = rope->nb[1] / ts_dst;
    p.s2 = rope->nb[2] / ts_dst;
    p.s3 = rope->nb[3] / ts_dst;

    p.x      = x->data;
    p.x_type = x->type;
    p.mul = (const float *) mul_src->data;
    for (int i = 0; i < 4; ++i) {
        p.ne[i]     = x->ne[i];
        p.mul_ne[i] = mul_src->ne[i];
    }
    p.eps = eps;
    return p;
}

void ggml_cuda_op_rms_norm_mul_rope_fused(ggml_backend_cuda_context & ctx,
        ggml_tensor * rms_norm, ggml_tensor * mul, ggml_tensor * rope, ggml_tensor * out) {
    const rms_norm_mul_rope_params p = rms_norm_mul_rope_get_params(rms_norm, mul, rope, out);

    cudaStream_t stream = ctx.stream();

    auto launch = [&](const auto * x_d, auto * dst_t) {
        rms_norm_mul_rope_cuda(x_d, dst_t,
            p.ne[0], p.ne[1], p.ne[2], p.ne[3], p.s01, p.s02, p.s03, p.s1, p.s2, p.s3, p.eps,
            p.mul, p.mul_s01, p.mul_s02, p.mul_s03,
            p.mul_ne[0], p.mul_ne[1], p.mul_ne[2], p.mul_ne[3],
            p.n_dims, p.pos, p.freq_scale, p.freq_base, p.ext_factor, p.attn_factor, p.corr_dims,
            p.freq_factors, p.sections, p.row_indices, p.set_rows_stride, p.is_neox, p.is_mrope, p.is_imrope, stream);
    };

    if (p.x_type == GGML_TYPE_F32 && p.dst_type == GGML_TYPE_F32) {
        launch((const float *) p.x, (float *) p.dst);
    } else if (p.x_type == GGML_TYPE_F32 && p.dst_type == GGML_TYPE_F16) {
        launch((const float *) p.x, (half *) p.dst);
    } else if (p.x_type == GGML_TYPE_BF16 && p.dst_type == GGML_TYPE_F32) {
        launch((const nv_bfloat16 *) p.x, (float *) p.dst);
    } else if (p.x_type == GGML_TYPE_BF16 && p.dst_type == GGML_TYPE_F16) {
        launch((const nv_bfloat16 *) p.x, (half *) p.dst);
    } else if (p.x_type == GGML_TYPE_BF16 && p.dst_type == GGML_TYPE_BF16) {
        launch((const nv_bfloat16 *) p.x, (nv_bfloat16 *) p.dst);
    } else {
        GGML_ABORT("fatal error");
    }
}

// One token of an attention block after its Q/K/V products: Q's RMS_NORM + MUL + ROPE, K's RMS_NORM + MUL + ROPE + VIEW
// + SET_ROWS and V's VIEW + SET_ROWS in one launch. Blocks [0, q.nrows) are Q's rows (heads), the next k.nrows K's, the
// last one writes V; every value is computed as rms_norm_mul_rope (256 threads per row) and k_set_rows compute it
// (attn_epilogue_row is rms_norm_mul_rope's body for one row; the kernel itself stays as it is).
struct attn_epilogue_rows {
    const float   * x;
    void          * dst;
    int             ncols;
    int             nrows;
    int64_t         s01, s02, s03, s1, s2, s3;
    float           eps;
    const float   * mul;
    int64_t         mul_s01, mul_s02, mul_s03;
    uint3           mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed;
    int             n_dims;
    const int32_t * pos;
    float           freq_scale, ext_factor, attn_factor;
    rope_corr_dims  corr_dims;
    float           theta_scale;
    const float   * freq_factors;
    const int64_t * row_indices;
    int             set_rows_stride;
    bool            is_neox;
};

struct attn_epilogue_args {
    attn_epilogue_rows q; // F32 result
    attn_epilogue_rows k; // F16, into the K cache
    const float   * v;    // the token's V row, nv values, into row v_idx[0] of the V cache as F16
    half          * v_dst;
    const int64_t * v_idx;
    int64_t         v_row_stride;
    int             nv;
};

static attn_epilogue_rows attn_epilogue_get_rows(const rms_norm_mul_rope_params & p) {
    attn_epilogue_rows r;
    GGML_ASSERT(p.x_type == GGML_TYPE_F32);
    r.x                    = (const float *) p.x;
    r.dst                  = p.dst;
    r.ncols                = (int) p.ne[0];
    r.nrows                = (int) p.ne[1];
    r.s01                  = p.s01;
    r.s02                  = p.s02;
    r.s03                  = p.s03;
    r.s1                   = p.s1;
    r.s2                   = p.s2;
    r.s3                   = p.s3;
    r.eps                  = p.eps;
    r.mul                  = p.mul;
    r.mul_s01              = p.mul_s01;
    r.mul_s02              = p.mul_s02;
    r.mul_s03              = p.mul_s03;
    r.mul_ncols_packed     = init_fastdiv_values((uint32_t) p.mul_ne[0]);
    r.mul_nrows_packed     = init_fastdiv_values((uint32_t) p.mul_ne[1]);
    r.mul_nchannels_packed = init_fastdiv_values((uint32_t) p.mul_ne[2]);
    r.mul_nsamples_packed  = init_fastdiv_values((uint32_t) p.mul_ne[3]);
    r.n_dims               = p.n_dims;
    r.pos                  = p.pos;
    r.freq_scale           = p.freq_scale;
    r.ext_factor           = p.ext_factor;
    r.attn_factor          = p.attn_factor;
    r.corr_dims            = p.corr_dims;
    r.theta_scale          = powf(p.freq_base, -2.0f/p.n_dims);
    r.freq_factors         = p.freq_factors;
    r.row_indices          = p.row_indices;
    r.set_rows_stride      = p.set_rows_stride;
    r.is_neox              = p.is_neox;
    return r;
}

// one row (head) of channel 0 and sample 0 with 256 threads, as rms_norm_mul_rope<256> computes it (the same code)
template <bool has_ff, typename D>
static __device__ __forceinline__ void attn_epilogue_row(const attn_epilogue_rows & r, const int row) {
    constexpr int block_size = 256;
    const int tid     = threadIdx.x;
    const int channel = 0;
    const int sample  = 0;

    extern __shared__ float s_sum[];

    const float * xc = r.x + sample*r.s03 + channel*r.s02 + row*r.s01;

    const uint32_t mul_row     = fastmodulo(row,     r.mul_nrows_packed);
    const uint32_t mul_channel = fastmodulo(channel, r.mul_nchannels_packed);
    const uint32_t mul_sample  = fastmodulo(sample,  r.mul_nsamples_packed);
    const float * mulc = r.mul + mul_sample*r.mul_s03 + mul_channel*r.mul_s02 + mul_row*r.mul_s01;

    float tmp = 0.0f;

    for (int col = tid; col < r.ncols; col += block_size) {
        const float xi = xc[col];
        tmp += xi * xi;
    }

    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float scale = rsqrtf(tmp/r.ncols + r.eps);

    int64_t idst = sample*r.s3 + channel*r.s2 + row*r.s1;
    if (r.set_rows_stride != 0) {
        idst = row*r.s1 + r.row_indices[channel]*r.set_rows_stride;
    }
    D * dstc = (D *) r.dst + idst;

    for (int i0 = 2*tid; i0 < r.ncols; i0 += 2*block_size) {
        int ix0;
        int ix1;
        if (r.is_neox && i0 < r.n_dims) {
            ix0 = i0/2;
            ix1 = i0/2 + r.n_dims/2;
        } else {
            ix0 = i0 + 0;
            ix1 = i0 + 1;
        }

        const float x0 = scale * xc[ix0] * mulc[fastmodulo(ix0, r.mul_ncols_packed)];
        const float x1 = scale * xc[ix1] * mulc[fastmodulo(ix1, r.mul_ncols_packed)];

        if (i0 >= r.n_dims) {
            dstc[ix0] = ggml_cuda_cast<D>(x0);
            dstc[ix1] = ggml_cuda_cast<D>(x1);
            continue;
        }

        const float theta_base  = r.pos[channel]*powf(r.theta_scale, i0/2.0f);
        const float freq_factor = has_ff ? r.freq_factors[i0/2] : 1.0f;

        float cos_theta;
        float sin_theta;
        rope_yarn<true>(theta_base/freq_factor, r.freq_scale, r.corr_dims, i0, r.ext_factor, r.attn_factor, cos_theta, sin_theta);

        dstc[ix0] = ggml_cuda_cast<D>(x0*cos_theta - x1*sin_theta);
        dstc[ix1] = ggml_cuda_cast<D>(x0*sin_theta + x1*cos_theta);
    }
}

template <bool has_ff>
__launch_bounds__(256, 1)
static __global__ void attn_epilogue_f32(const attn_epilogue_args a) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int b = blockIdx.x;
    if (b < a.q.nrows) {
        attn_epilogue_row<has_ff, float>(a.q, b);
    } else if (b < a.q.nrows + a.k.nrows) {
        attn_epilogue_row<has_ff, half>(a.k, b - a.q.nrows);
    } else {
        half * dst = a.v_dst + a.v_idx[0]*a.v_row_stride;
        for (int i = threadIdx.x; i < a.nv; i += blockDim.x) {
            dst[i] = ggml_cuda_cast<half>(a.v[i]);
        }
    }
}

// the epilogue's arguments for these nodes, if it covers them
static bool attn_epilogue_prepare(
        const ggml_tensor * q_norm, const ggml_tensor * q_mul, const ggml_tensor * q_rope,
        const ggml_tensor * k_norm, const ggml_tensor * k_mul, const ggml_tensor * k_rope, const ggml_tensor * k_set_rows,
        const ggml_tensor * v_set_rows, attn_epilogue_args & a) {
    const rms_norm_mul_rope_params pq = rms_norm_mul_rope_get_params(q_norm, q_mul, q_rope, nullptr);
    const rms_norm_mul_rope_params pk = rms_norm_mul_rope_get_params(k_norm, k_mul, k_rope, k_set_rows);

    // one token; contiguous rows of fewer than 1024 values, which rms_norm_mul_rope_cuda gives 256 threads; F16 caches
    for (const rms_norm_mul_rope_params * p : { &pq, &pk }) {
        if (p->ne[0] >= 1024 || p->ne[0] % 2 != 0 || p->ne[2] != 1 || p->ne[3] != 1 || p->s01 != p->ne[0]) {
            return false;
        }
        // the epilogue's rows have no M-RoPE sections (upstream #32500 lets the fused path take M-RoPE and IMROPE)
        if (p->is_mrope) {
            return false;
        }
        // with upstream #32500's block sizes a one-token row of up to 128 values without NEOX gets 32 or 64 threads
        if (rms_norm_mul_rope_upstream_bs() && !p->is_neox && p->ne[0] <= 128) {
            return false;
        }
    }
    if (pq.dst_type != GGML_TYPE_F32 || pk.dst_type != GGML_TYPE_F16 ||
            (pq.freq_factors == nullptr) != (pk.freq_factors == nullptr)) {
        return false;
    }
    const ggml_tensor * v     = v_set_rows->src[0];
    const ggml_tensor * v_idx = v_set_rows->src[1];
    if (v->type != GGML_TYPE_F32 || !ggml_is_contiguous(v) || ggml_nrows(v) != 1 || v_idx->type != GGML_TYPE_I64 ||
            ggml_nelements(v_idx) != 1 || v_set_rows->type != GGML_TYPE_F16 || v->ne[0] != v_set_rows->ne[0]) {
        return false;
    }

    a.q            = attn_epilogue_get_rows(pq);
    a.k            = attn_epilogue_get_rows(pk);
    a.v            = (const float *) v->data;
    a.v_dst        = (half *) v_set_rows->data;
    a.v_idx        = (const int64_t *) v_idx->data;
    a.v_row_stride = v_set_rows->nb[1] / ggml_type_size(v_set_rows->type);
    a.nv           = (int) v->ne[0];
    return true;
}

bool ggml_cuda_attn_epilogue_supported(
        const ggml_tensor * q_norm, const ggml_tensor * q_mul, const ggml_tensor * q_rope,
        const ggml_tensor * k_norm, const ggml_tensor * k_mul, const ggml_tensor * k_rope, const ggml_tensor * k_set_rows,
        const ggml_tensor * v_set_rows) {
    attn_epilogue_args a;
    return attn_epilogue_prepare(q_norm, q_mul, q_rope, k_norm, k_mul, k_rope, k_set_rows, v_set_rows, a);
}

void ggml_cuda_op_attn_epilogue(ggml_backend_cuda_context & ctx,
        const ggml_tensor * q_norm, const ggml_tensor * q_mul, const ggml_tensor * q_rope,
        const ggml_tensor * k_norm, const ggml_tensor * k_mul, const ggml_tensor * k_rope, const ggml_tensor * k_set_rows,
        const ggml_tensor * v_set_rows, const float * q, const float * k, const float * v) {
    attn_epilogue_args a;
    GGML_ASSERT(attn_epilogue_prepare(q_norm, q_mul, q_rope, k_norm, k_mul, k_rope, k_set_rows, v_set_rows, a));
    // Q, K and V as their products laid out contiguously (one row per head) somewhere else
    a.q.x = q;
    a.k.x = k;
    a.v   = v;

    const dim3 blocks(a.q.nrows + a.k.nrows + 1, 1, 1);
    const dim3 threads(256, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = {blocks, threads, 32*sizeof(float), ctx.stream()};
    if (a.q.freq_factors == nullptr) {
        ggml_cuda_kernel_launch(attn_epilogue_f32<false>, launch_params, a);
    } else {
        ggml_cuda_kernel_launch(attn_epilogue_f32<true>, launch_params, a);
    }
}
