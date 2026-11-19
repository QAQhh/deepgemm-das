#include <torch/extension.h>

#include "bm256_bn256_nloop4.inc.cuh"

namespace gfx938::m_grouped_fp8_gemm_nt_contiguous_wasp_pair32_v2 {

torch::Tensor m_grouped_fp8_gemm_nt_contiguous_wasp_pair32_v2 (torch::Tensor input,
                                                torch::Tensor b_qweight,
                                                torch::Tensor output,
                                                torch::Tensor a_scale,
                                                torch::Tensor b_scale,
                                                torch::Tensor m_indices,
                                                int64_t mode) {
  if (mode == 1001) {
    return m_grouped_fp8_gemm_nt_contiguous_wasp_pair32_bm256_bn256_nloop4_v2::run(
        input, b_qweight, output, a_scale, b_scale, m_indices, 256, 256, 4, true);
  }
  if (true) {
    return m_grouped_fp8_gemm_nt_contiguous_wasp_pair32_bm256_bn256_nloop4_v2::run(
        input, b_qweight, output, a_scale, b_scale, m_indices, 256, 256, 4);    
  }

  TORCH_CHECK(false, "unsupported mode=", mode);        
}

}  // namespace m_grouped_fp8_gemm_nt_contiguous_wasp_pair32_v2
