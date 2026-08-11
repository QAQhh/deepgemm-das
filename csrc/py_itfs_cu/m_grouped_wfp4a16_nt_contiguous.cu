#include <c10/cuda/CUDAGuard.h>

#include "moe_marlin/wfp4a16_contiguous.h"

torch::Tensor group_gemm_wfp4a16_contiguous(
    const torch::Tensor &matrix_a,
    const torch::Tensor &matrix_b,
    torch::Tensor &matrix_c,
    const torch::Tensor &matrixb_scale,
    const torch::Tensor &m_indices)
{
  const at::cuda::OptionalCUDAGuard device_guard(device_of(matrix_a));
  TORCH_CHECK(matrix_b.device() == matrix_a.device(), "matrix_b must be on the same device as matrix_a");
  TORCH_CHECK(
      matrixb_scale.device() == matrix_a.device(),
      "matrix_b_scale must be on the same device as matrix_a");
  TORCH_CHECK(
      m_indices.device() == matrix_a.device(),
      "m_indices must be on the same device as matrix_a");
  TORCH_CHECK(matrix_c.device() == matrix_a.device(), "matrix_c must be on the same device as matrix_a");
  deepgemm_wfp4a16_contiguous::contiguous_wfp4a16_gemm(
      matrix_a, matrix_b, matrixb_scale, m_indices, matrix_c);
  return matrix_c;
}

TORCH_LIBRARY_FRAGMENT(deep_gemm, m)
{
  m.def(
      "m_grouped_wfp4a16_gemm_nt_contiguous("
      "Tensor matrix_a, "
      "Tensor matrix_b, "
      "Tensor matrix_c, "
      "Tensor matrix_b_scale, "
      "Tensor m_indices "
      ") -> (Tensor)"
  );
  m.impl("m_grouped_wfp4a16_gemm_nt_contiguous", torch::kCUDA, &group_gemm_wfp4a16_contiguous);
}
