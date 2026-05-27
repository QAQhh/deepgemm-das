import torch
from typing import Optional, Dict, Any
from . import op

_MARLIN_PREFILL_DOWN_BLOCK_M = 32
_MARLIN_CONTIG_BLOCK_N = 128
_DEFAULT_FP8_CONTIG_CONFIG = {"MODE": 64, "N_LOOP_NUM": 2}


def _resolve_n_loop_num(size_n: int, requested: int) -> int:
    """Resolve n_loop_num for marlin contig FP8 GEMM.

    ``N_LOOP_NUM=0`` delegates to the C++ auto picker (largest in {4,2,1}).
    Otherwise use ``requested`` when ``N % (128 * requested) == 0``; if not,
    fall back to the largest valid value not exceeding ``requested``, then any
    valid value (e.g. default 2 -> 1 when N=128).
    """
    if requested == 0:
        return 0
    if requested not in (1, 2, 4):
        raise ValueError(f"N_LOOP_NUM must be 0 (auto), 1, 2, or 4; got {requested}")
    block_n = _MARLIN_CONTIG_BLOCK_N
    if size_n % (block_n * requested) == 0:
        return requested
    for candidate in (4, 2, 1):
        if candidate <= requested and size_n % (block_n * candidate) == 0:
            return candidate
    for candidate in (1, 2, 4):
        if size_n % (block_n * candidate) == 0:
            return candidate
    raise ValueError(
        f"size_n={size_n} is not divisible by any of "
        f"{block_n * 4}, {block_n * 2}, or {block_n}"
    )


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
    config: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    if config is None:
        config = _DEFAULT_FP8_CONTIG_CONFIG
    mode = config["MODE"]
    # N_LOOP_NUM: 0 = auto-pick largest valid in {4, 2, 1}; else force 4/2/1.
    requested_n_loop = int(config.get("N_LOOP_NUM", _DEFAULT_FP8_CONTIG_CONFIG["N_LOOP_NUM"]))
    size_n = int(output.size(-1))
    n_loop_num = _resolve_n_loop_num(size_n, requested_n_loop)
    input, a_scale = a
    b_qweight, b_scale = b
    if m_indices.dtype != torch.int32:
        m_indices = m_indices.to(torch.int32)
    torch.ops.deep_gemm.m_grouped_fp8_gemm_nt_contiguous_marlin(
        input,
        b_qweight,
        output,
        a_scale,
        b_scale,
        m_indices,
        mode,
        n_loop_num,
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