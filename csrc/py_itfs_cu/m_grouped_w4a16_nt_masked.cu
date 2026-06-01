#include "moe_marlin/w4a16_masked.h"

torch::Tensor group_gemm_w4a16_masked(
    const torch::Tensor &matrix_a,
    const torch::Tensor &matrix_b,
    const torch::Tensor &matrixb_scale,
    const torch::Tensor &actual_tokens,
    torch::Tensor &matrix_c,
    int64_t max_tokens,
    int64_t experts,
    bool b_overlap,
    const c10::optional<torch::Tensor> &signal)
{
  masked_w4a16_gemm(matrix_a, matrix_b, matrixb_scale, actual_tokens, matrix_c, max_tokens, experts, b_overlap, signal);
  return matrix_c;
}

TORCH_LIBRARY_FRAGMENT(deep_gemm, m)
{
  m.def(
      "low_latency_w4a16_gemm("
      "Tensor matrix_a, "       // 1. input (torch::Tensor)
      "Tensor matrix_b, "       // 2. weight (torch::Tensor)
      "Tensor matrix_b_scale, " // 4. weight scale (torch::Tensor)
      "Tensor actual_tokens, "  // 5. actual tokens per expert (torch::Tensor)
      "Tensor! matrix_c, "      // 6. output (torch::Tensor)
      "int max_tokens, "        // 7. max tokens (torch::Tensor)
      "int experts, "           // 8. num experts (torch::Tensor)
      "bool b_overlap, "
      "Tensor? signal"
      ") -> (Tensor)" // 返回值：torch::Tensor，schema 写 -> (Tensor)
  );
  m.impl("low_latency_w4a16_gemm", torch::kCUDA, &group_gemm_w4a16_masked);
}
