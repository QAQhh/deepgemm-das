#pragma once

#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>
#include <torch/extension.h>
#include <optional>

namespace deepgemm {

torch::Tensor paged_mqa_logits_native(const torch::Tensor& q,
                                      const torch::Tensor& fused_kv_cache,
                                      const torch::Tensor& weights,
                                      const torch::Tensor& context_lens,
                                      const torch::Tensor& block_table,
                                      const int& max_context_len,
                                      const bool& clean_logits,
                                      std::optional<torch::Tensor> supplied_output = std::nullopt);

void launch_paged_mqa_logits_fp8(const torch::Tensor& q, const torch::Tensor& kv_cache,
                                 const torch::Tensor& kv_cache_scales, const torch::Tensor& weights,
                                 const torch::Tensor& context_lens, const torch::Tensor& block_table,
                                 torch::Tensor& logits, int64_t aligned_max_context_len,
                                 int64_t launch_tokens, bool clean_logits);

} // namespace deepgemm
