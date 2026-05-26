import torch
from typing import Optional, Dict, Any
from . import op

_MARLIN_PREFILL_DOWN_BLOCK_M = 32


def _build_contiguous_routing_from_m_indices(m_indices: torch.Tensor, block_m: int):
    if m_indices.dim() != 1:
        raise ValueError(f"m_indices must be 1-D [M], got shape {tuple(m_indices.shape)}")
    if m_indices.dtype != torch.int32:
        m_indices = m_indices.to(torch.int32)
    M = int(m_indices.shape[0])
    if M % block_m != 0:
        raise ValueError(
            f"M ({M}) must be a multiple of BLOCK_M ({block_m}); the contiguous "
            f"caller is responsible for padding (test aligns to 256, divisible by 16)."
        )
    device = m_indices.device
    rows = torch.arange(M, device=device, dtype=torch.int32)
    pad_marker = (m_indices < 0).to(torch.int32) << 24
    sorted_token_ids = (pad_marker | rows).contiguous()
    expert_ids = m_indices[::block_m].contiguous()
    num_tokens_post_pad = torch.tensor([M], device=device, dtype=torch.int32)
    topk_weights = torch.ones(M, device=device, dtype=torch.float32)
    return sorted_token_ids, expert_ids, num_tokens_post_pad, topk_weights


def m_grouped_i8_gemm_nt_contiguous(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    output: torch.Tensor,
    m_indices: torch.Tensor,
    config: Optional[Dict[str, Any]] = {"MODE": 1000},
) -> torch.Tensor:
    mode = config["MODE"]
    input, a_scale = a
    b_qweight, b_scale = b
    return op.m_grouped_w8a8_gemm_nt_contiguous(
        input, b_qweight, output, a_scale, b_scale, m_indices, mode
    )


def m_grouped_i8_gemm_nt_contiguous_nopad(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    output: torch.Tensor,
    m_indices: torch.Tensor,
    token_per_expert: torch.Tensor,
) -> torch.Tensor:
    input, a_scale = a
    b_qweight, b_scale = b
    return op.m_grouped_w8a8_gemm_nt_nopad_contiguous(
        input, b_qweight, output, a_scale, b_scale, m_indices, token_per_expert
    )


def m_grouped_fp8_gemm_nt_contiguous(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    output: torch.Tensor,
    m_indices: torch.Tensor,
    config: Optional[Dict[str, Any]] = {"MODE": 1000},
) -> torch.Tensor:
    input, a_scale = a
    b_qweight, b_scale = b
    (
        sorted_token_ids,
        expert_ids,
        num_tokens_post_pad,
        topk_weights,
    ) = _build_contiguous_routing_from_m_indices(m_indices, _MARLIN_PREFILL_DOWN_BLOCK_M)
    torch.ops.deep_gemm.moe_w8a8_marlin_prefill_down_fp8(
        input,
        b_qweight,
        output,
        a_scale,
        b_scale,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_pad,
        1,
        1,
    )
    return output


def m_grouped_bf16_gemm_nt_contiguous(
    a: torch.Tensor,
    b: torch.Tensor,
    output: torch.Tensor,
    m_indices: torch.Tensor,
    config: Optional[Dict[str, Any]] = {"MODE": 1000},
) -> torch.Tensor:
    mode = config["MODE"]
    M = a.shape[0]
    E, N = b.shape[0], b.shape[1]
    a_scale = torch.ones(M, dtype=torch.float32, device=a.device)
    b_scale = torch.ones((E, N), dtype=torch.float32, device=b.device)
    return op.m_grouped_w16a16_gemm_nt_contiguous(
        a, b, output, a_scale, b_scale, m_indices, mode
    )

