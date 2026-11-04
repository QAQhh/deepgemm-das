// SPDX-License-Identifier: MIT
// Single TORCH_LIBRARY root for namespace ``deep_gemm``.
//
// The DeepGEMM extension is split into one main library (this file +
// deepgemm_ops.cpp) and per-arch kernel libraries (gfx92a / gfx936 / gfx938)
// loaded via dlopen(RTLD_GLOBAL) before the main library is imported. All
// operator schemas and CUDA implementations are registered HERE, in the main
// library; the impl symbols resolve at load time against whichever kernel
// library was preloaded for the current GPU architecture. Arch sources must
// NOT use TORCH_LIBRARY_FRAGMENT (double registration otherwise).
#include <torch/extension.h>

#include "m_grouped_gemm_nt_masked.h"
#include "kernel_registry_decls.h"

#if !defined(DEEPGEMM_BUILD_ONLY_W8A16) && !defined(DEEPGEMM_BUILD_ONLY_W4A8_MASKED)
TORCH_LIBRARY(deep_gemm, m) {
  // --- low latency grouped GEMM (shared: gfx92a / gfx936 / gfx938) ---
  m.def(
      "low_latency_grouped_gemm("
      "Tensor matrix_a, "
      "Tensor matrix_b, "
      "Tensor matrix_a_scale, "
      "Tensor matrix_b_scale, "
      "Tensor actual_tokens, "
      "Tensor! matrix_c, "
      "int max_tokens, "
      "int experts, "
      "int cu_s, "
      "bool block_wise, "
      "bool b_overlap, "
      "Tensor? signal, "
      "int mode"
      ") -> (Tensor)");
  m.impl("low_latency_grouped_gemm", torch::kCUDA, &deepgemm::group_gemm_fp8_masked);

  m.def(
      "m_grouped_w8a8_gemm_nt_masked_gfx936("
      "Tensor matrix_a, "
      "Tensor matrix_b, "
      "Tensor matrix_a_scale, "
      "Tensor matrix_b_scale, "
      "Tensor actual_tokens, "
      "Tensor! matrix_c, "
      "int max_tokens, "
      "int experts, "
      "int cu_s, "
      "bool block_wise, "
      "bool b_overlap, "
      "Tensor? signal, "
      "int mode"
      ") -> (Tensor)");
  m.impl("m_grouped_w8a8_gemm_nt_masked_gfx936", torch::kCUDA, &deepgemm::group_gemm_fp8_masked);

  // --- fp8 pair32 (gfx92a + gfx938) ---
  m.def("m_grouped_fp8_gemm_nt_masked_pair32(Tensor input, Tensor b_qweight, "
        "Tensor a_scale, Tensor b_scale, Tensor masked_m, Tensor output, bool enable_overlap, Tensor signal, int mode"
        ") -> (int, int)");
  m.impl("m_grouped_fp8_gemm_nt_masked_pair32", torch::kCUDA,
         &m_grouped_fp8_gemm_nt_masked_pair32::m_grouped_fp8_gemm_nt_masked_pair32);

  m.def("m_grouped_fp8_gemm_nt_contiguous_wasp_pair32(Tensor input, Tensor b_qweight, Tensor output, "
        "Tensor a_scale, Tensor b_scale, Tensor m_indices, int mode "
        ") -> Tensor");
  m.impl("m_grouped_fp8_gemm_nt_contiguous_wasp_pair32", torch::kCUDA,
         &m_grouped_fp8_gemm_nt_contiguous_wasp_pair32::m_grouped_fp8_gemm_nt_contiguous_wasp_pair32);

  // --- int8 pair32 (shared: gfx936 / gfx938) ---
  m.def("m_grouped_int8_gemm_nt_masked_pair32(Tensor input, Tensor b_qweight, "
        "Tensor a_scale, Tensor b_scale, Tensor masked_m, Tensor output, int mode"
        ") -> Tensor");
  m.impl("m_grouped_int8_gemm_nt_masked_pair32", torch::kCUDA,
         &m_grouped_int8_gemm_nt_masked_pair32::m_grouped_int8_gemm_nt_masked_pair32);

  m.def("m_grouped_int8_gemm_nt_contiguous_wasp_pair32(Tensor input, Tensor b_qweight, "
        "Tensor output, Tensor a_scale, Tensor b_scale, Tensor m_indices, int mode"
        ") -> Tensor");
  m.impl("m_grouped_int8_gemm_nt_contiguous_wasp_pair32", torch::kCUDA,
         &m_grouped_int8_gemm_nt_contiguous_wasp_pair32::m_grouped_int8_gemm_nt_contiguous_wasp_pair32);

  // --- fp8 contiguous (gfx92a + gfx938) ---
  m.def("m_grouped_fp8_gemm_nt_contiguous("
      "Tensor input, "
      "Tensor b_qweight, "
      "Tensor output, "
      "Tensor a_scale, "
      "Tensor b_scale, "
      "Tensor m_indices, "
      "int block_m, "
      "int block_n, int n_loop_num) -> Tensor");
  m.impl("m_grouped_fp8_gemm_nt_contiguous", torch::kCUDA,
         &m_grouped_fp8_contiguous::m_grouped_fp8_gemm_nt_contiguous);

  // --- fp8 contiguous marlin (gfx938) ---
  m.def(
      "m_grouped_fp8_gemm_nt_contiguous_marlin("
      "Tensor input, "
      "Tensor b_qweight, "
      "Tensor output, "
      "Tensor a_scale, "
      "Tensor b_scale, "
      "Tensor m_indices, "
      "int mode, "
      "int n_loop_num"
      ") -> Tensor");
  m.impl(
      "m_grouped_fp8_gemm_nt_contiguous_marlin",
      torch::kCUDA,
      &m_grouped_fp8_contig::m_grouped_fp8_gemm_nt_contiguous_marlin);

  // --- int8 contiguous (gfx938) ---
  m.def("m_grouped_i8_gemm_nt_contiguous(Tensor input, Tensor b_qweight, Tensor output, Tensor a_scale, Tensor b_scale, Tensor m_indices, int block_m, int block_n, int n_loop_num) -> Tensor");
  m.impl("m_grouped_i8_gemm_nt_contiguous", torch::kCUDA,
         &m_grouped_i8_contiguous::m_grouped_i8_gemm_nt_contiguous);

  // --- MoE marlin prefill-down fp8 (gfx938) ---
  m.def(
      "moe_w8a8_marlin_prefill_down_fp8("
      "Tensor input, "
      "Tensor b_qweight, "
      "Tensor output, "
      "Tensor a_scale, "
      "Tensor b_scale, "
      "Tensor topk_weights, "
      "Tensor sorted_token_ids, "
      "Tensor expert_ids, "
      "Tensor num_tokens_post_pad, "
      "int top_k, "
      "int real_topk"
      ") -> Tensor");
  m.impl(
      "moe_w8a8_marlin_prefill_down_fp8",
      torch::kCUDA,
      &moe_marlin::moe_marlin_w8a8_gemm2_prefill_down_fp8);

  // --- wfp4a16 / w4a16 (shared: gfx936 / gfx938) ---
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

  m.def(
      "low_latency_wfp4a16_gemm("
      "Tensor matrix_a, "
      "Tensor matrix_b, "
      "Tensor matrix_b_scale, "
      "Tensor actual_tokens, "
      "Tensor! matrix_c, "
      "int max_tokens, "
      "int experts "
      ") -> (Tensor)"
  );
  m.impl("low_latency_wfp4a16_gemm", torch::kCUDA, &group_gemm_wfp4a16_masked);

  m.def(
      "low_latency_w4a16_gemm("
      "Tensor matrix_a, "
      "Tensor matrix_b, "
      "Tensor matrix_b_scale, "
      "Tensor actual_tokens, "
      "Tensor! matrix_c, "
      "int max_tokens, "
      "int experts "
      ") -> (Tensor)"
  );
  m.impl("low_latency_w4a16_gemm", torch::kCUDA, &group_gemm_w4a16_masked);

  // --- int8 contiguous LL (gfx92a / gfx936) ---
  m.def("m_grouped_w8a8_gemm_nt_contiguous_gfx936("
        "Tensor input, Tensor b_qweight, Tensor output, Tensor a_scale, "
        "Tensor b_scale, Tensor m_indices, int block_m, int block_n, "
        "int n_loop_num) -> Tensor");
  m.impl("m_grouped_w8a8_gemm_nt_contiguous_gfx936", torch::kCUDA,
         &i8_contig_ll_v92::i8_contig_ll);
}
#else
TORCH_LIBRARY(deep_gemm, m) {
  // Build-only modes (DEEPGEMM_BUILD_ONLY_W8A16 / DEEPGEMM_BUILD_ONLY_W4A8_MASKED)
  // register no torch schemas; ops are exposed via the pybind module only.
}
#endif
