"""Dense and sparse paged MQA logits on gfx936/gfx938."""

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
    is_prefill: bool = False,
) -> torch.Tensor:
    """Return FP32 logits with causal masking.

    For decode, ``clean_logits=False`` leaves positions at or beyond each
    context length unspecified. Valid logits and causal masking inside the
    context are identical to the clean path. Launch geometry depends only on
    tensor metadata, so device context lengths may change during graph replay.

    Prefix prefill on gfx938 supports native E4M3FN FP8 Q and FP8 KV bytes
    in a packed uint8 cache. INT8 Q and packed INT8 KV remain available on
    gfx936/gfx938. The shared native entry dispatches by Q/cache dtype.
    Both paths take one context length per query and a shared block table;
    Q scales must be folded into weights. Launch parameters depend only on
    tensor metadata and remain fixed during Graph replay. Supplied ``out``
    is supported only for decode.
    """
    return op.paged_mqa_logits(
        q, fused_kv_cache, weights, context_lens, block_table, max_model_len,
        out, clean_logits, is_prefill=is_prefill,
    )


def page_mqa_logits_sparse_mask(
    q: torch.Tensor,
    fused_kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    max_model_len: int,
    *,
    clean_logits: bool = True,
    num_warps: int = 4,
    persistent_ctas: int = 0,
):
    """Return FP32 sparse values and a packed INT16 mask for independent rows.

    Only values with a set mask bit within the row's context are initialized.
    Each mask element covers 16 tokens; this is not a dense logits output.
    """
    return op.page_mqa_logits_sparse_mask(
        q, fused_kv_cache, weights, context_lens, block_table, max_model_len,
        clean_logits, num_warps, persistent_ctas,
    )


def page_mqa_logits_sparse_mask_grouped(
    q: torch.Tensor,
    fused_kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    max_model_len: int,
    *,
    clean_logits: bool = True,
    num_warps: int = 4,
    persistent_ctas: int = 0,
    group_size: int = 5,
):
    """Sparse MQA with independent rows (1) or groups of 3/4/5/6 rows.

    Rows in a group must have identical block-table contents. Q scales must
    be folded into weights. The sparse output contract matches the ungrouped API.
    """
    return op.page_mqa_logits_sparse_mask_grouped(
        q, fused_kv_cache, weights, context_lens, block_table, max_model_len,
        clean_logits, num_warps, persistent_ctas, group_size,
    )


def page_mqa_logits_sparse_mask_grouped_int8(
    q: torch.Tensor,
    packed_kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    max_model_len: int,
    *,
    clean_logits: bool = True,
    num_warps: int = 4,
    persistent_ctas: int = 0,
    group_size: int = 5,
):
    """Grouped sparse MQA with packed INT8 KV bytes and FP32 scales in uint8 storage."""
    return op.page_mqa_logits_sparse_mask_grouped_int8(
        q, packed_kv_cache, weights, context_lens, block_table, max_model_len,
        clean_logits, num_warps, persistent_ctas, group_size,
    )
