#include "arch_dispatch.h"

#include "tf32_hc_pernorm_gemm.h"

namespace deepgemm {
namespace dispatch {

void tf32_hc_pernorm_gemm(const torch::Tensor& A, const torch::Tensor& B,
                          const torch::Tensor& D, const torch::Tensor& sqr_sum,
                          const std::optional<int>& num_splits) {
  const auto dg_arch = ::deepgemm::arch::current();
#if defined(DEEPGEMM_ENABLE_GFX938)
  if (dg_arch == ::deepgemm::arch::Arch::kGfx938) {
    return ::deepgemm::tf32_hc_pernorm_gemm(A, B, D, sqr_sum, num_splits);
  }
#endif
  ::deepgemm::arch::unsupported("tf32_hc_pernorm_gemm");
}

}  // namespace dispatch
}  // namespace deepgemm
