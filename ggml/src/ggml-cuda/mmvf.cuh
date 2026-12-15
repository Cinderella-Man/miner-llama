#include "common-context.cuh"
#include "mm.cuh"

#define MMVF_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVF kernels.

void ggml_cuda_mul_mat_vec_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

void ggml_cuda_op_mul_mat_vec_f(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

bool ggml_cuda_should_use_mmvf(const ggml_tensor * src0, ggml_type type_src1, ggml_type type_dst, int cc, int warp_size, int64_t ne11,
    bool mul_mat_id, int64_t nchannels_y = 1);

// GGML_CUDA_MMVF_F32_MT=1 (off by default): an F32 weight matrix of at most GGML_CUDA_MMVF_F32_MT_ROWS rows (default 32;
// 0: any; auto or a list: a limit per token count, mmvf-f32-rows.h) times 4 to 8 tokens on mul_mat_vec_f on compute
// 6.1, as at one token, instead of cuBLAS; 2: on any NVIDIA GPU (tests). True if it ran the product.
bool ggml_cuda_mul_mat_vec_f_f32_mt(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
