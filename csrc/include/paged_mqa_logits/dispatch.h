// SPDX-License-Identifier: MIT
#pragma once

#include <torch/extension.h>

#include <cstdint>
#include <optional>
#include <string>

namespace deepgemm {

torch::Tensor paged_mqa_logits(const torch::Tensor& q,
                               const torch::Tensor& fused_kv_cache,
                               const torch::Tensor& weights,
                               const torch::Tensor& context_lens,
                               const torch::Tensor& block_table,
                               int64_t max_model_len,
                               std::optional<torch::Tensor> out,
                               bool clean_logits,
                               const std::string& implementation,
                               int64_t kernel_id);

}  // namespace deepgemm
