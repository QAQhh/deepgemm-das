import torch

from .group_gemm_weight_pack import (
    marlin_fp8_contiguous_weight,
    marlin_fp8_masked_weight,
    marlin_i8_contiguous_weight,
    marlin_i8_masked_weight,
    pack_fp8_contiguous_weight,
    pack_fp8_masked_weight,
    pack_i8_contiguous_weight,
    pack_i8_masked_weight,
)
from .m_group_gemm import (
    m_grouped_fp8_gemm_nt_masked_ll,
    m_grouped_fp8_gemm_nt_masked_ll_tensor_wise,
    m_grouped_w8a8_gemm_nt_masked_ll,
    pack_int8_weight_enk_to_w6_low_latency,
)
from .m_group_gemm_nt_masked import (
    m_grouped_fp8_gemm_nt_masked_asm,
    m_grouped_fp8_gemm_nt_masked_impl,
    m_grouped_w8a8_gemm_nt_masked,
    m_grouped_w8a8_gemm_nt_masked_gfx936,
    m_grouped_w8a8_gemm_nt_masked_gfx936_pack_permute,
    m_grouped_w8a8_gemm_nt_masked_impl,
)


def weight8bit_nt_kpack2_marlin(
    weight: torch.Tensor,
    k_tile: int = 16,
    n_tile: int = 16,
) -> torch.Tensor:
    if weight.element_size() != 1:
        raise ValueError("weight must be an 8-bit tensor")
    if weight.dim() == 2:
        size_n, size_k = weight.shape
        if size_n % n_tile != 0 or size_k % k_tile != 0:
            raise ValueError(f"N={size_n}, K={size_k} must satisfy N%{n_tile}==0 and K%{k_tile}==0")
        q = weight.reshape((size_n // n_tile, n_tile, size_k // k_tile, k_tile))
        q = q.permute((0, 2, 1, 3)).contiguous()
        return q.reshape((size_n // k_tile, size_k * k_tile))
    if weight.dim() == 3:
        experts, size_n, size_k = weight.shape
        if size_n % n_tile != 0 or size_k % k_tile != 0:
            raise ValueError(f"N={size_n}, K={size_k} must satisfy N%{n_tile}==0 and K%{k_tile}==0")
        q = weight.reshape((experts, size_n // n_tile, n_tile, size_k // k_tile, k_tile))
        q = q.permute((0, 1, 3, 2, 4)).contiguous()
        return q.reshape((experts, size_n // k_tile, size_k * k_tile))
    raise ValueError(f"weight must be [N,K] or [E,N,K], got dim {weight.dim()}")


def weight8bit_nt_kpack2_marlin2(
    weight: torch.Tensor,
    k_tile: int = 16,
    k_tile1: int = 4,
    n_tile: int = 16,
) -> torch.Tensor:
    if weight.element_size() != 1:
        raise ValueError("weight must be an 8-bit tensor")
    if weight.dim() == 2:
        size_n, size_k = weight.shape
        if size_n % n_tile != 0 or size_k % (k_tile * k_tile1) != 0:
            raise ValueError(
                f"N={size_n}, K={size_k} must satisfy N%{n_tile}==0 and K%{k_tile * k_tile1}==0"
            )
        q = weight.reshape((size_n // n_tile, n_tile, size_k // (k_tile * k_tile1), k_tile1, k_tile))
        return q.permute((2, 0, 3, 1, 4)).contiguous()
    if weight.dim() == 3:
        experts, size_n, size_k = weight.shape
        if size_n % n_tile != 0 or size_k % (k_tile * k_tile1) != 0:
            raise ValueError(
                f"N={size_n}, K={size_k} must satisfy N%{n_tile}==0 and K%{k_tile * k_tile1}==0"
            )
        q = weight.reshape((experts, size_n // n_tile, n_tile, size_k // (k_tile * k_tile1), k_tile1, k_tile))
        return q.permute((0, 3, 1, 4, 2, 5)).contiguous()
    raise ValueError(f"weight must be [N,K] or [E,N,K], got dim {weight.dim()}")


__all__ = [
    "marlin_fp8_contiguous_weight",
    "marlin_fp8_masked_weight",
    "marlin_i8_contiguous_weight",
    "marlin_i8_masked_weight",
    "pack_fp8_contiguous_weight",
    "pack_fp8_masked_weight",
    "pack_i8_contiguous_weight",
    "pack_i8_masked_weight",
    "pack_int8_weight_enk_to_w6_low_latency",
    "m_grouped_fp8_gemm_nt_masked_asm",
    "m_grouped_fp8_gemm_nt_masked_impl",
    "m_grouped_fp8_gemm_nt_masked_ll",
    "m_grouped_fp8_gemm_nt_masked_ll_tensor_wise",
    "m_grouped_w8a8_gemm_nt_masked",
    "m_grouped_w8a8_gemm_nt_masked_gfx936",
    "m_grouped_w8a8_gemm_nt_masked_gfx936_pack_permute",
    "m_grouped_w8a8_gemm_nt_masked_impl",
    "m_grouped_w8a8_gemm_nt_masked_ll",
    "weight8bit_nt_kpack2_marlin",
    "weight8bit_nt_kpack2_marlin2",
]
