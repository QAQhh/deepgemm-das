#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "hip/hip_bf16.h"
#include <torch/all.h>
#include <ATen/hip/HIPContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_hcc.h>
#include <vector>

#include "hip_common.h"
#include "asm_m_grouped_w16a16_gemm_nt_contiguous.h"

using half_t  = __half;
using bhalf_t = __hip_bfloat16;

#define DIVIDE(x, size) (((x) + (size) - 1) / (size))


namespace deepgemm {

    
    torch::Tensor m_grouped_w16a16_gemm_nt_contiguous(
      torch::Tensor input,
      torch::Tensor b_qweight,
      torch::Tensor output,
      torch::Tensor a_scale,
      torch::Tensor b_scale,
      torch::Tensor m_indices,
      int mode) {
      
        const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
    
        uint32_t experts_num = b_qweight.sizes()[0];
        if (mode == 1000) {
        } else {
            TORCH_CHECK(false, mode, " mode error.");
        }
      return output;
    }
    
}
    
