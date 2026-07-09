import torch
from typing import Optional, Dict, Any
from . import op
from .print_size import PRINT_SIZE_ENABLED, print_contiguous_size
from .configs.w8a8_fp8_contiguous import (
    DEFAULT_FP8_CONTIG_CONFIG,
    FP8_CONTIG_NLOOP4_M_THRESHOLD,
    LARGE_M_FP8_CONTIG_CONFIG,
    MARLIN_CONTIG_BLOCK_N,
    VALID_FP8_CONTIG_BLOCK_M,
    select_fp8_contig_hipc_config,
)


def _resolve_n_loop_num(size_n: int, requested: int) -> int:
    """Resolve n_loop_num for marlin contig FP8 GEMM.

    ``N_LOOP_NUM=0`` picks the largest valid value in {4,2,1}. Otherwise use
    ``requested`` when ``N % (128 * requested) == 0``; if not, fall back to the
    largest valid value not exceeding ``requested``, then any valid value
    (e.g. default 2 -> 1 when N=128).
    """
    if requested not in (1, 2, 4):
        if requested != 0:
            raise ValueError(f"N_LOOP_NUM must be 0 (auto), 1, 2, or 4; got {requested}")
    block_n = MARLIN_CONTIG_BLOCK_N
    if requested == 0:
        for candidate in (4, 2, 1):
            if size_n % (block_n * candidate) == 0:
                return candidate
    elif size_n % (block_n * requested) == 0:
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


def _normalize_fp8_contig_mode(mode: Any) -> int:
    if isinstance(mode, str):
        if mode.lower() != "auto":
            raise ValueError(f"MODE must be 0/auto, 1000/32, 64, or 128; got {mode}")
        return 0
    return int(mode)


def _resolve_block_m(size_m: int, requested: Any) -> int:
    mode = _normalize_fp8_contig_mode(requested)
    if mode == 0:
        if size_m % 64 == 0:
            return 64
        if size_m % 32 == 0:
            return 32
        raise ValueError(f"size_m={size_m} is not divisible by 32/64/128")
    if mode == 1000:
        return 32
    if mode in VALID_FP8_CONTIG_BLOCK_M:
        return mode
    raise ValueError(f"MODE must be 0/auto, 1000/32, 64, or 128; got {requested}")


def get_m_grouped_fp8_contiguous_config(size_m: int, size_n: int) -> Dict[str, int]:
    """Return the size-aware marlin contiguous FP8 config used by the wrapper."""
    size_m = int(size_m)
    size_n = int(size_n)
    config = (
        LARGE_M_FP8_CONTIG_CONFIG
        if size_m > FP8_CONTIG_NLOOP4_M_THRESHOLD
        else DEFAULT_FP8_CONTIG_CONFIG
    )
    block_m = _resolve_block_m(size_m, config.get("MODE", DEFAULT_FP8_CONTIG_CONFIG["MODE"]))
    n_loop_num = _resolve_n_loop_num(
        size_n, int(config.get("N_LOOP_NUM", DEFAULT_FP8_CONTIG_CONFIG["N_LOOP_NUM"]))
    )
    return {"MODE": block_m, "N_LOOP_NUM": n_loop_num}


def m_grouped_i8_gemm_nt_contiguous(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    output: torch.Tensor,
    m_indices: torch.Tensor,
    config: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    input, a_scale = a
    b_qweight, b_scale = b
    if config is None:
        block_m, block_n, n_loop_num = 128, 256, 4
    else:
        block_m = int(config.get("BLOCK_M", config.get("MODE", 128)))
        block_n = int(config.get("BLOCK_N", 256))
        n_loop_num = int(config.get("N_LOOP_NUM", 4))
    if b_qweight.dim() != 6:
        raise ValueError(
            "m_grouped_i8_gemm_nt_contiguous expects W6 packed weight "
            "[E,K/64,N/16,4,16,16] from pack_int8_weight_enk_to_w6_low_latency"
        )
    if m_indices.dtype != torch.int32:
        m_indices = m_indices.to(torch.int32)
    if PRINT_SIZE_ENABLED:
        print_contiguous_size(
            "m_grouped_i8_gemm_nt_contiguous",
            input,
            b_qweight,
            output,
            a_scale,
            b_scale,
            m_indices,
            block_m,
            block_m=block_m,
            block_n=block_n,
            n_loop_num=n_loop_num,
        )
    torch.ops.deep_gemm.m_grouped_i8_gemm_nt_contiguous(
        input,
        b_qweight,
        output,
        a_scale.contiguous(),
        b_scale.contiguous(),
        m_indices.contiguous(),
        block_m,
        block_n,
        n_loop_num,
    )
    return output


def m_grouped_w8a8_gemm_nt_contiguous_gfx936(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    output: torch.Tensor,
    m_indices: torch.Tensor,
    config: Optional[Dict[str, Any]] = None,
    ifb: Optional[bool] = None,
) -> torch.Tensor:
    input, a_scale = a
    b_qweight, b_scale = b
    if ifb is not True:
        mode = int(config.get("MODE", 1000)) if config is not None else 1000
        if b_qweight.dim() != 3:
            raise ValueError(
                "ASM path expects packed weight [E,N/16,K*16]"
            )
        if m_indices.dtype != torch.int32:
            m_indices = m_indices.to(torch.int32)
        return op.m_grouped_w8a8_gemm_nt_contiguous(
            input,
            b_qweight,
            output,
            a_scale,
            b_scale,
            m_indices,
            mode,
        )

    if config is None:
        block_m, block_n, n_loop_num = 128, 256, 4
    else:
        block_m = int(config.get("BLOCK_M", config.get("MODE", 128)))
        block_n = int(config.get("BLOCK_N", 256))
        n_loop_num = int(config.get("N_LOOP_NUM", 4))
    if b_qweight.dim() != 6:
        raise ValueError(
            "HIPC path expects packed weight [E,K/64,N/16,4,16,16]"
        )
    if m_indices.dtype != torch.int32:
        m_indices = m_indices.to(torch.int32)
    torch.ops.deep_gemm.m_grouped_w8a8_gemm_nt_contiguous_gfx936(
        input,
        b_qweight,
        output,
        a_scale.contiguous(),
        b_scale.contiguous(),
        m_indices.contiguous(),
        block_m,
        block_n,
        n_loop_num,
    )
    return output

# Backward-compatible alias for earlier gfx936/gfx92a experiments.
m_grouped_i8_gemm_nt_contiguous_gfx936_pack_permute = m_grouped_w8a8_gemm_nt_contiguous_gfx936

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
    input, a_scale = a
    b_qweight, b_scale = b
    if config is None:
        block_m, block_n, n_loop_num = select_fp8_contig_hipc_config(
            int(input.size(0)),
            size_n=int(output.size(-1)),
            size_k=int(input.size(-1)),
            num_groups=int(b_qweight.size(0)),
        )
    else:
        block_m = int(config.get("BLOCK_M", config.get("MODE", 128)))
        block_n = int(config.get("BLOCK_N", 256))
        n_loop_num = int(config.get("N_LOOP_NUM", 4))
    if m_indices.dtype != torch.int32:
        m_indices = m_indices.to(torch.int32)
    if PRINT_SIZE_ENABLED:
        print_contiguous_size(
            "m_grouped_fp8_gemm_nt_contiguous",
            input,
            b_qweight,
            output,
            a_scale,
            b_scale,
            m_indices,
            block_m,
            block_m=block_m,
            block_n=block_n,
            n_loop_num=n_loop_num,
        )
    torch.ops.deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
        input,
        b_qweight,
        output,
        a_scale.contiguous(),
        b_scale.contiguous(),
        m_indices.contiguous(),
        block_m,
        block_n,
        n_loop_num,
    )
    return output



def m_grouped_fp8_gemm_nt_contiguous_tensor_wise(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    output: torch.Tensor,
    m_indices: torch.Tensor,
    config: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    input, a_scale = a
    b_qweight, b_scale = b
    size_m = int(input.size(0))
    size_n = int(output.size(-1))
    if config is None:
        config = get_m_grouped_fp8_contiguous_config(size_m, size_n)
    mode = _resolve_block_m(size_m, config.get("MODE", DEFAULT_FP8_CONTIG_CONFIG["MODE"]))
    requested_n_loop = int(config.get("N_LOOP_NUM", DEFAULT_FP8_CONTIG_CONFIG["N_LOOP_NUM"]))
    n_loop_num = _resolve_n_loop_num(size_n, requested_n_loop)
    if m_indices.dtype != torch.int32:
        m_indices = m_indices.to(torch.int32)
    if not (b_scale.dim() == 1 or (b_scale.dim() == 2 and b_scale.size(1) == 1)):
        raise ValueError(
            "tensor-wise contiguous B scale must have shape [E] or [E, 1], "
            f"got {tuple(b_scale.shape)}"
        )
    if PRINT_SIZE_ENABLED:
        print_contiguous_size(
            "m_grouped_fp8_gemm_nt_contiguous_marlin_tensor_wise",
            input,
            b_qweight,
            output,
            a_scale,
            b_scale,
            m_indices,
            mode,
            block_m=mode,
            n_loop_num=n_loop_num,
        )
    torch.ops.deep_gemm.m_grouped_fp8_gemm_nt_contiguous_marlin_tensor_wise(
        input,
        b_qweight,
        output,
        a_scale,
        b_scale.contiguous(),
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
