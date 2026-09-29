"""Dense decode paged MQA logits on gfx936/gfx938."""

from typing import Optional

import torch

from . import op


def paged_mqa_logits(
    q: torch.Tensor,
    fused_kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    max_model_len: int,
    *,
    out: Optional[torch.Tensor] = None,
    clean_logits: bool = True,
) -> torch.Tensor:
    """Return FP32 ``[B*R, max_model_len]`` logits with causal/tail masking."""
    return op.paged_mqa_logits(
        q, fused_kv_cache, weights, context_lens, block_table, max_model_len,
        out, clean_logits,
    )
