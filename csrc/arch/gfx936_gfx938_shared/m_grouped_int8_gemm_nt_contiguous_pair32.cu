#include <torch/extension.h>

#include "m_grouped_int8_gemm_nt_contiguous_wasp_pair32/dispatch.inc.cuh"

TORCH_LIBRARY_FRAGMENT(deep_gemm, m) {
  m.def("m_grouped_int8_gemm_nt_contiguous_wasp_pair32(Tensor input, Tensor b_qweight, "
        "Tensor output, Tensor a_scale, Tensor b_scale, Tensor m_indices, int mode"
        ") -> Tensor");
  m.impl("m_grouped_int8_gemm_nt_contiguous_wasp_pair32", torch::kCUDA,
         &m_grouped_int8_gemm_nt_contiguous_wasp_pair32::m_grouped_int8_gemm_nt_contiguous_wasp_pair32);
}
