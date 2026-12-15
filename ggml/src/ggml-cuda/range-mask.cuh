#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "common-float.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "quantize-types.cuh"

#define CUDA_RANGE_MASK_BLOCK_SIZE 256

void ggml_cuda_op_range_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
