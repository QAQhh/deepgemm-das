import os
from typing import Any, Dict, Optional

import torch

# Low-latency grouped GEMM via ``torch.ops.deep_gemm.low_latency_grouped_gemm``.
# Distinct from ``m_group_gemm_nt_contiguous.m_grouped_i8_gemm_nt_contiguous`` (re-exported at package root).

def load_deep_gemm_library():
    lib_path = os.environ.get("DEEP_GEMM_LIB_PATH")

    if not lib_path:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        checked = [os.path.join(current_dir, "libdeep_gemm.so")]
        for p in checked:
            if os.path.exists(p):
                lib_path = p
                break
    else:
        checked = [lib_path]

    if not lib_path or not os.path.exists(lib_path):
        raise FileNotFoundError(
            f"Could not find libdeep_gemm.so. Checked paths: {checked}"
        )

    torch.ops.load_library(lib_path)


def _ensure_torch_ops_loaded() -> None:
    """Prefer ``deepgemm.op`` (this repo); fall back to standalone libdeep_gemm.so."""
    try:
        import importlib

        importlib.import_module("deepgemm.op")
        return
    except Exception:
        pass
    load_deep_gemm_library()


try:
    _ensure_torch_ops_loaded()
except Exception as e:
    print(f"Warning: Failed to load DeepGEMM native library: {e}")


def m_grouped_gemm_fp8_fp8_bf16_nt_masked(
    lhs: tuple[torch.Tensor, torch.Tensor],
    rhs: tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
    experts: int,
    *,
    block_wise: bool = True,
    cu: int = 128,
    enable_overlap: bool = False,
    signal: torch.Tensor = None,
) -> None:
    matrix_a, matrix_a_scale = lhs
    matrix_b, matrix_b_scale = rhs
    grouped_gemm_fp8_fp8_bf16_nt_masked_entry(
        matrix_a,
        matrix_b,
        matrix_a_scale,
        matrix_b_scale,
        masked_m,
        out,
        expected_m,
        experts,
        cu=cu,
        block_wise=block_wise,
        over_lap=enable_overlap,
        signal=signal,
    )
    BN = 256
    block_m = 16
    return block_m, BN


def m_grouped_w8a8_gemm_nt_masked_ll(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m_per_group: int,
    config: Optional[Dict[str, Any]] = {"MODE": 1002},
    *,
    block_wise: bool = True,
    cu: int = 128,
) -> torch.Tensor:
    """Same Python signature as ``m_grouped_w8a8_gemm_nt_masked`` in ``m_group_gemm_nt_masked.py``,
    but runs the low-latency kernel via :func:`m_grouped_gemm_fp8_fp8_bf16_nt_masked`.

    ``config`` is accepted for drop-in compatibility; the FP8 low-latency path does not use Marlin
    ``MODE`` (it is ignored). ``experts`` is taken as ``a[0].shape[0]`` and must match
    ``masked_m.numel()`` and ``b[0].shape[0]``.

    For int8 activations/weights with per-token and per-output-channel scales (same convention as
    ``test_deepgemm_masked_w8a8``), use ``block_wise=False`` and 2-D scales ``[E, M]`` / ``[E, N]``.

    Note: ``matrix_b`` must already be 6-D (use :func:`pack_int8_weight_enk_to_w6_low_latency`).
    """
    _ = config
    experts = int(a[0].shape[0])
    if int(masked_m.numel()) != experts:
        raise ValueError(
            f"masked_m length {masked_m.numel()} != expert count from a[0] ({experts})"
        )
    if int(b[0].shape[0]) != experts:
        raise ValueError(
            f"b[0].shape[0] ({b[0].shape[0]}) != expert count ({experts})"
        )
    m_grouped_gemm_fp8_fp8_bf16_nt_masked(
        a,
        b,
        d,
        masked_m,
        expected_m_per_group,
        experts,
        block_wise=block_wise,
        cu=cu,
    )
    return d


def grouped_gemm_fp8_fp8_bf16_nt_masked_entry(
    matrix_a: torch.Tensor,
    matrix_b: torch.Tensor,
    matrix_a_scale: torch.Tensor,
    matrix_b_scale: torch.Tensor,
    actual_tokens: torch.Tensor,
    matrix_c: torch.Tensor,
    max_tokens: int,
    experts: int,
    cu: int = 128,
    block_wise: bool = True,
    over_lap: bool = False,
    signal: torch.Tensor = None

):
    assert matrix_a_scale.is_contiguous()
    return torch.ops.deep_gemm.low_latency_grouped_gemm(
        matrix_a, matrix_b, matrix_a_scale, matrix_b_scale,
        actual_tokens, matrix_c, max_tokens, experts, cu, block_wise,over_lap,signal
    )


def m_grouped_gemm_int8_int8_bf16_nt_masked(
    lhs: tuple[torch.Tensor, torch.Tensor],
    rhs: tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
    experts: int,
    enable_overlap: bool = False,
    signal: torch.Tensor = None,
) -> None:
    matrix_a, matrix_a_scale = lhs
    matrix_b, matrix_b_scale = rhs
    grouped_gemm_int8_int8_bf16_nt_masked_entry(
        matrix_a,
        matrix_b,
        matrix_a_scale,
        matrix_b_scale,
        masked_m,
        out,
        expected_m,
        experts,
        over_lap=enable_overlap,
        signal=signal,
    )


def grouped_gemm_int8_int8_bf16_nt_masked_entry(
    matrix_a: torch.Tensor,
    matrix_b: torch.Tensor,
    matrix_a_scale: torch.Tensor,
    matrix_b_scale: torch.Tensor,
    actual_tokens: torch.Tensor,
    matrix_c: torch.Tensor,
    max_tokens: int,
    experts: int,
    cu: int = 128,
    block_wise: bool = False,
    over_lap: bool = False,
    signal: torch.Tensor = None,
):
    if matrix_a.dtype is not torch.int8 or matrix_b.dtype is not torch.int8:
        raise TypeError(
            "grouped_gemm_int8_int8_bf16_nt_masked_entry expects INT8 matrix_a and matrix_b; "
            f"got {matrix_a.dtype}, {matrix_b.dtype}"
        )
    if block_wise:
        raise ValueError(
            "INT8 channel-wise entry uses per-row / per-output-channel scales (2-D). "
            "Use grouped_gemm_fp8_fp8_bf16_nt_masked_entry(..., block_wise=True) for block scales."
        )
    if over_lap or signal is not None:
        raise ValueError(
            "Channel-wise path launches kGroupGemm without overlap signaling; "
            "use over_lap=False and signal=None, or the FP8 block-wise entry for SBO."
        )
    if matrix_a_scale.dim() != 2 or matrix_b_scale.dim() != 2:
        raise ValueError(
            "Channel-wise path requires 2-D scales: matrix_a_scale [E, m_max], "
            f"matrix_b_scale [E, n]; got dims {matrix_a_scale.dim()}, {matrix_b_scale.dim()}"
        )
    if not matrix_a_scale.is_contiguous():
        matrix_a_scale = matrix_a_scale.contiguous()
    if not matrix_b_scale.is_contiguous():
        matrix_b_scale = matrix_b_scale.contiguous()
    return torch.ops.deep_gemm.low_latency_grouped_gemm(
        matrix_a,
        matrix_b,
        matrix_a_scale,
        matrix_b_scale,
        actual_tokens,
        matrix_c,
        max_tokens,
        experts,
        cu,
        block_wise,
        over_lap,
        signal,
    )


_CUSTOMER_N_TILE = 16
_CUSTOMER_K_TILE = 16
_CUSTOMER_K_PACK = _CUSTOMER_K_TILE * 4


def _customer_bank_3d_to_w6(
    weight_bank: torch.Tensor, num_experts: int, n: int, k: int
) -> torch.Tensor:
    e, hb, lc = weight_bank.shape
    if e != num_experts:
        raise ValueError(
            f"weight_bank dim0 expects num_experts={num_experts}, got {e}"
        )
    if hb * _CUSTOMER_N_TILE != n:
        raise ValueError(
            f"weight_bank: N//16*h_w={hb}*{_CUSTOMER_N_TILE} != N={n}"
        )
    if lc != k * _CUSTOMER_N_TILE:
        raise ValueError(
            f"weight_bank last dim expects K*N_TILE={k}*{_CUSTOMER_N_TILE}={k * _CUSTOMER_N_TILE}, got {lc}"
        )
    if k % _CUSTOMER_K_PACK != 0 or n % _CUSTOMER_N_TILE != 0:
        raise ValueError(
            f"N={n}, K={k} must satisfy N%{_CUSTOMER_N_TILE}==0 and "
            f"K%{_CUSTOMER_K_PACK}==0 for kGroupGemm packing"
        )
    w2d = weight_bank.reshape(num_experts, n, k).contiguous()
    return _logical_int8_weight_2d_to_w6(w2d, num_experts, n, k)


def _logical_int8_weight_2d_to_w6(
    w2d: torch.Tensor, num_experts: int, n: int, k: int
) -> torch.Tensor:
    n_in = _CUSTOMER_N_TILE
    n_out_band = n // n_in
    k_in_tile = _CUSTOMER_K_TILE
    k_mid = 4
    k_out_band = k // (k_in_tile * k_mid)
    return (
        w2d.reshape(num_experts, n_out_band, n_in, k_out_band, k_mid, k_in_tile)
        .permute(0, 3, 1, 4, 2, 5)
        .contiguous()
    )


def pack_int8_weight_enk_to_w6_low_latency(weight_enk: torch.Tensor) -> torch.Tensor:
    """Pack logical expert weights ``[E, N, K]`` into the 6-D layout expected by
    ``torch.ops.deep_gemm.low_latency_grouped_gemm`` (same permute as grouped INT8 contiguous).

    ``dtype`` may be ``torch.int8`` or other 1-byte types (e.g. FP8) as long as the tensor
    is reshape-compatible; scales must match the kernel (see ``block_wise``).
    """
    if weight_enk.dim() != 3:
        raise ValueError(
            f"weight_enk must be [E,N,K], got dim {weight_enk.dim()} shape {tuple(weight_enk.shape)}"
        )
    num_experts, n, k = (int(weight_enk.size(0)), int(weight_enk.size(1)), int(weight_enk.size(2)))
    if n % _CUSTOMER_N_TILE != 0 or k % _CUSTOMER_K_PACK != 0:
        raise ValueError(
            f"N={n}, K={k} must satisfy N%{_CUSTOMER_N_TILE}==0 and K%{_CUSTOMER_K_PACK}==0"
        )
    return _logical_int8_weight_2d_to_w6(
        weight_enk.contiguous(), num_experts, n, k
    )


def _pack_sorted_indices_to_masked(
    x: torch.Tensor,
    x_scale_1: torch.Tensor,
    m_indices_sorted: torch.Tensor,
    m_max: int,
    matrix_a: torch.Tensor,
    a_scale_2d: torch.Tensor,
) -> None:
    # 1) 清空目标缓冲区（未写入的 padding 行保持为 0）
    matrix_a.zero_()
    a_scale_2d.zero_()
    m_rows = x.shape[0]
    if m_rows == 0:
        return
    # 2) 按连续相同专家分段，将激活与 scale 拷入 [E, m_max, ...] 布局
    start = 0
    while start < m_rows:
        e_ex = int(m_indices_sorted[start].item())
        end = start + 1
        while end < m_rows and int(m_indices_sorted[end].item()) == e_ex:
            end += 1
        cnt = end - start
        matrix_a[e_ex, :cnt].copy_(x[start:end])
        a_scale_2d[e_ex, :cnt].copy_(x_scale_1[start:end, 0])
        start = end


def m_grouped_i8_gemm_nt_contiguous(
    lhs: tuple[torch.Tensor, torch.Tensor],
    rhs: tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    m_indices: torch.Tensor,
    *,
    cu: int = 128,
) -> None:
    x, x_scale = lhs
    weight_bank, w_scale = rhs
    # 1) 校验 lhs / rhs / out / m_indices 的维度、dtype、device
    if x.dim() != 2 or x_scale.dim() != 2:
        raise ValueError("lhs: expect x [m,K] and x_scale [m,1]")
    if x.dtype != torch.int8:
        raise TypeError(f"x must be int8, got {x.dtype}")
    if x_scale.dtype != torch.float32:
        raise TypeError(f"x_scale must be float32, got {x_scale.dtype}")
    if weight_bank.dim() != 3 or w_scale.dim() != 2:
        raise ValueError("rhs: expect weight_bank [E,N//16,K*16] and w_scale [E,N]")
    if weight_bank.dtype != torch.int8 or w_scale.dtype != torch.float32:
        raise TypeError(
            f"rhs dtypes must be int8 / float32; got {weight_bank.dtype}, {w_scale.dtype}"
        )
    if out.dtype != torch.bfloat16:
        raise TypeError(f"out must be bfloat16, got {out.dtype}")
    if m_indices.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"m_indices must be int32/int64, got {m_indices.dtype}")

    m_rows, k_in = x.shape
    num_experts, n_band, k_pack = weight_bank.shape
    n_out = n_band * _CUSTOMER_N_TILE
    if k_pack != k_in * _CUSTOMER_N_TILE:
        raise ValueError(
            f"x K={k_in} vs weight last dim: expected K*N_TILE="
            f"{k_in * _CUSTOMER_N_TILE}, got {k_pack}"
        )
    if w_scale.shape != (num_experts, n_out):
        raise ValueError(
            f"w_scale shape {tuple(w_scale.shape)} != (E,N)=({num_experts},{n_out})"
        )
    if out.shape != (m_rows, n_out):
        raise ValueError(f"out shape {tuple(out.shape)} != ({m_rows},{n_out})")
    if m_indices.shape != (m_rows,):
        raise ValueError(
            f"m_indices shape {tuple(m_indices.shape)} != ({m_rows},)"
        )

    device = x.device
    if not all(
        t.device == device
        for t in (x_scale, weight_bank, w_scale, out, m_indices)
    ):
        raise ValueError("all tensors must live on the same device as x")

    if m_rows == 0:
        return

    # 2) 按专家 id 稳定排序：perm 为排序下标，inv 用于最后还原原始行序
    perm = torch.argsort(m_indices.long(), dim=0, stable=True)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(m_rows, device=device, dtype=perm.dtype)

    # 3) 重排 x / scale / m_indices，使同一专家的行 contiguous 且专家 id 非降
    x_s = x.index_select(0, perm).contiguous()
    xs_s = x_scale.index_select(0, perm).contiguous()
    mid_s = m_indices.long().index_select(0, perm).contiguous()

    if (mid_s[1:] < mid_s[:-1]).any().item():
        raise ValueError(
            "internal: indices not non-decreasing after stable sort by expert"
        )

    # 4) 每个专家实际 token 数 masked_m，统一 pad 高度 m_max（至少 16）供内核一次性算 E 组
    masked_m = torch.bincount(mid_s, minlength=num_experts).to(torch.int32)
    if masked_m.device != device:
        masked_m = masked_m.to(device)
    peak = int(masked_m.max().item())
    block_m = 16
    m_max = max(peak, block_m)

    # 5) 打包激活到 [E, m_max, K] 与 per-row scale [E, m_max]
    matrix_a = torch.zeros(
        num_experts, m_max, k_in, dtype=torch.int8, device=device
    )
    a_scale_2d = torch.zeros(
        num_experts, m_max, dtype=torch.float32, device=device
    )
    _pack_sorted_indices_to_masked(
        x_s, xs_s, mid_s, m_max, matrix_a, a_scale_2d
    )

    # 6) 权重库转为内核布局；为输出预分配 [E, m_max, N]
    w6 = _customer_bank_3d_to_w6(weight_bank, num_experts, n_out, k_in)
    matrix_c = torch.zeros(
        num_experts, m_max, n_out, dtype=torch.bfloat16, device=device
    )

    # 7) CUDA：分组 INT8 GEMM（NT）→ bf16，有效行由 masked_m 限定
    with torch.inference_mode():
        grouped_gemm_int8_int8_bf16_nt_masked_entry(
            matrix_a,
            w6,
            a_scale_2d,
            w_scale.contiguous(),
            masked_m,
            matrix_c,
            m_max,
            num_experts,
            cu=cu,
        )

    # 8) 按排序后行序从 matrix_c 抄出有效块到 out_sorted
    out_sorted = torch.empty(m_rows, n_out, dtype=torch.bfloat16, device=device)
    start = 0
    while start < m_rows:
        e_ex = int(mid_s[start].item())
        end = start + 1
        while end < m_rows and int(mid_s[end].item()) == e_ex:
            end += 1
        cnt = end - start
        out_sorted[start:end] = matrix_c[e_ex, :cnt]
        start = end

    # 9) 逆置换还原为原始 token 行序写入 out
    out.copy_(out_sorted.index_select(0, inv))

