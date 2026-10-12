#include <torch/extension.h>

#include "bm256_bn256_nloop4.inc.cuh"

namespace m_grouped_int8_gemm_nt_masked_pair32 {

torch::Tensor m_grouped_int8_gemm_nt_masked_pair32(torch::Tensor input,
                                                torch::Tensor b_qweight,
                                                torch::Tensor a_scale,
                                                torch::Tensor b_scale,
                                                torch::Tensor masked_m,
                                                torch::Tensor output,
                                                int64_t mode) {
  if (true) {
    m_grouped_int8_gemm_nt_masked_pair32_bm64_bn256_bk128::run(
        input, b_qweight, a_scale, b_scale, masked_m, output);
    return output;
  }

  TORCH_CHECK(false, "unsupported mode=", mode);        
}

}  // namespace m_grouped_fp8_contiguous
