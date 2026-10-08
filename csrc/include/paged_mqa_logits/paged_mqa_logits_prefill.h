#pragma once

#include "paged_mqa_logits.h"

namespace deepgemm {

torch::Tensor paged_mqa_logits_prefill_native(
    const torch::Tensor& q, const torch::Tensor& fused_kv_cache,
    const torch::Tensor& weights, const torch::Tensor& context_lens,
    const torch::Tensor& block_table,
    int64_t max_context_len, bool clean_logits);

}  // namespace deepgemm
