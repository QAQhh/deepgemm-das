import torch
from functools import lru_cache
from typing import Any, Optional

from .m_group_gemm import pack_int8_weight_enk_to_w6_low_latency


_CUSTOMER_N_TILE = 16
_CUSTOMER_K_TILE = 16
_CUSTOMER_K_PACK = _CUSTOMER_K_TILE * 4


def _normalize_gfx_arch(arch: Any) -> str:
    arch = str(arch).strip().lower()
    if ";" in arch:
        arch = arch.split(";")[-1]
    return arch.split(":")[0]


@lru_cache(maxsize=1)
def _get_current_gfx_arch() -> str:
    if torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            return _normalize_gfx_arch(getattr(props, "gcnArchName", props.name))
        except Exception:
            pass
    from .utils import gfx
    return _normalize_gfx_arch(gfx)


def _resolve_arch(arch: Optional[str]) -> str:
    return _get_current_gfx_arch() if arch is None else _normalize_gfx_arch(arch)


def _resolve_shuffle_unique(shuffle_unique: int) -> int:
    value = int(shuffle_unique)
    if value not in (0, 1):
        raise ValueError(f"shuffle_unique must be 0 or 1, got {shuffle_unique}")
    return value


def _is_gfx936_contiguous_arch(arch: str) -> bool:
    return arch in ("gfx936", "gfx92a", "gfx928")


def pack_i8_contiguous_weight_gfx936_w6(weight_enk: torch.Tensor) -> torch.Tensor:
    if weight_enk.dim() != 3:
        raise ValueError(
            f"weight_enk must be [E,N,K], got dim {weight_enk.dim()} shape {tuple(weight_enk.shape)}"
        )
    experts = int(weight_enk.size(0))
    n = int(weight_enk.size(1))
    k = int(weight_enk.size(2))
    if n % _CUSTOMER_N_TILE != 0 or k % _CUSTOMER_K_PACK != 0:
        raise ValueError(
            f"N={n}, K={k} must satisfy N%{_CUSTOMER_N_TILE}==0 and K%{_CUSTOMER_K_PACK}==0"
        )
    n_out_band = n // _CUSTOMER_N_TILE
    k_out_band = k // _CUSTOMER_K_PACK
    return (
        weight_enk.contiguous()
        .reshape(experts, n_out_band, 4, 4, k_out_band, 4, _CUSTOMER_K_TILE)
        .permute(0, 4, 1, 5, 3, 2, 6)
        .contiguous()
        .view(experts, k_out_band, n_out_band, 4, _CUSTOMER_N_TILE, _CUSTOMER_K_TILE)
    )


def pack_i8_contiguous_weight_gfx936_asm(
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


def pack_i8_contiguous_weight_gfx936_asm_inplace(
    weight: torch.Tensor,
    k_tile: int = 16,
    n_tile: int = 16,
) -> torch.Tensor:
    """Pack gfx936 contiguous ASM weights expert-by-expert to reduce peak memory.

    This rewrites ``weight`` storage in-place. Callers that still need the
    original [E,N,K] values should pass a clone.
    """
    if weight.element_size() != 1:
        raise ValueError("weight must be an 8-bit tensor")
    if not weight.is_contiguous():
        weight = weight.contiguous()

    if weight.dim() == 2:
        size_n, size_k = weight.shape
        if size_n % n_tile != 0 or size_k % k_tile != 0:
            raise ValueError(f"N={size_n}, K={size_k} must satisfy N%{n_tile}==0 and K%{k_tile}==0")
        stride_n, stride_k = weight.stride()
        packed = torch.as_strided(
            weight,
            size=(size_n // n_tile, size_k // k_tile, n_tile, k_tile),
            stride=(n_tile * stride_n, k_tile * stride_k, stride_n, stride_k),
        ).contiguous()
        weight.view(-1).copy_(packed.view(-1))
        return weight.view(size_n // n_tile, size_k * n_tile)

    if weight.dim() == 3:
        experts, size_n, size_k = weight.shape
        if size_n % n_tile != 0 or size_k % k_tile != 0:
            raise ValueError(f"N={size_n}, K={size_k} must satisfy N%{n_tile}==0 and K%{k_tile}==0")
        stride_n, stride_k = weight.stride()[1:]
        packed_shape = (size_n // n_tile, size_k // k_tile, n_tile, k_tile)
        packed_stride = (n_tile * stride_n, k_tile * stride_k, stride_n, stride_k)
        for expert_idx in range(experts):
            packed = torch.as_strided(
                weight[expert_idx],
                size=packed_shape,
                stride=packed_stride,
            ).contiguous()
            weight[expert_idx].view(-1).copy_(packed.view(-1))
        return weight.view(experts, size_n // n_tile, size_k * n_tile)

    raise ValueError(f"weight must be [N,K] or [E,N,K], got dim {weight.dim()}")


def pack_i8_masked_weight_gfx936_asm(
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
        q = q.permute((2, 0, 3, 1, 4)).contiguous()
        return q.view(size_n // n_tile, size_k * n_tile)
    if weight.dim() == 3:
        experts, size_n, size_k = weight.shape
        if size_n % n_tile != 0 or size_k % (k_tile * k_tile1) != 0:
            raise ValueError(
                f"N={size_n}, K={size_k} must satisfy N%{n_tile}==0 and K%{k_tile * k_tile1}==0"
            )
        q = weight.reshape((experts, size_n // n_tile, n_tile, size_k // (k_tile * k_tile1), k_tile1, k_tile))
        q = q.permute((0, 3, 1, 4, 2, 5)).contiguous()
        return q.view(experts, size_n // n_tile, size_k * n_tile)
    raise ValueError(f"weight must be [N,K] or [E,N,K], got dim {weight.dim()}")


def pack_i8_masked_weight_gfx936_asm_inplace(
    weight: torch.Tensor,
    k_tile: int = 16,
    k_tile1: int = 4,
    n_tile: int = 16,
) -> torch.Tensor:
    """Pack gfx936 masked ASM weights expert-by-expert to reduce peak memory.

    This rewrites ``weight`` storage in-place. Callers that still need the
    original [E,N,K] values should pass a clone.
    """
    if weight.element_size() != 1:
        raise ValueError("weight must be an 8-bit tensor")
    if not weight.is_contiguous():
        weight = weight.contiguous()

    k_pack = k_tile * k_tile1
    if weight.dim() == 2:
        size_n, size_k = weight.shape
        if size_n % n_tile != 0 or size_k % k_pack != 0:
            raise ValueError(
                f"N={size_n}, K={size_k} must satisfy N%{n_tile}==0 and K%{k_pack}==0"
            )
        stride_n, stride_k = weight.stride()
        packed = torch.as_strided(
            weight,
            size=(size_k // k_pack, size_n // n_tile, k_tile1, n_tile, k_tile),
            stride=(k_pack * stride_k, n_tile * stride_n, k_tile * stride_k, stride_n, stride_k),
        ).contiguous()
        weight.view(-1).copy_(packed.view(-1))
        return weight.view(size_n // n_tile, size_k * n_tile)

    if weight.dim() == 3:
        experts, size_n, size_k = weight.shape
        if size_n % n_tile != 0 or size_k % k_pack != 0:
            raise ValueError(
                f"N={size_n}, K={size_k} must satisfy N%{n_tile}==0 and K%{k_pack}==0"
            )
        stride_n, stride_k = weight.stride()[1:]
        packed_shape = (size_k // k_pack, size_n // n_tile, k_tile1, n_tile, k_tile)
        packed_stride = (
            k_pack * stride_k,
            n_tile * stride_n,
            k_tile * stride_k,
            stride_n,
            stride_k,
        )
        for expert_idx in range(experts):
            packed = torch.as_strided(
                weight[expert_idx],
                size=packed_shape,
                stride=packed_stride,
            ).contiguous()
            weight[expert_idx].view(-1).copy_(packed.view(-1))
        return weight.view(experts, size_n // n_tile, size_k * n_tile)

    raise ValueError(f"weight must be [N,K] or [E,N,K], got dim {weight.dim()}")


def marlin_i8_contiguous_weight(
    weight: torch.Tensor,
    *,
    shuffle_unique: int = 1,
    arch: Optional[str] = None,
    low_memory: bool = True,
) -> torch.Tensor:
    arch = _resolve_arch(arch)
    shuffle_unique = _resolve_shuffle_unique(shuffle_unique)
    if arch == "gfx938":
        return pack_int8_weight_enk_to_w6_low_latency(weight)
    if _is_gfx936_contiguous_arch(arch):
        if shuffle_unique == 1:
            return pack_i8_contiguous_weight_gfx936_w6(weight)
        if low_memory:
            return pack_i8_contiguous_weight_gfx936_asm_inplace(weight)
        return pack_i8_contiguous_weight_gfx936_asm(weight)
    raise RuntimeError(
        f"marlin_i8_contiguous_weight does not support GPU arch {arch}; "
        "expected gfx936/gfx92a/gfx928 or gfx938"
    )


def marlin_i8_masked_weight(
    weight: torch.Tensor,
    *,
    shuffle_unique: int = 1,
    arch: Optional[str] = None,
    low_memory: bool = True,
) -> torch.Tensor:
    arch = _resolve_arch(arch)
    shuffle_unique = _resolve_shuffle_unique(shuffle_unique)
    if arch == "gfx938":
        return pack_int8_weight_enk_to_w6_low_latency(weight)
    if _is_gfx936_contiguous_arch(arch):
        if shuffle_unique == 1:
            return pack_i8_contiguous_weight_gfx936_w6(weight)
        if low_memory:
            return pack_i8_masked_weight_gfx936_asm_inplace(weight)
        return pack_i8_masked_weight_gfx936_asm(weight)
    raise RuntimeError(
        f"marlin_i8_masked_weight does not support GPU arch {arch}; "
        "expected gfx936/gfx92a/gfx928 or gfx938"
    )


def marlin_fp8_masked_weight(
    weight: torch.Tensor,
    *,
    arch: Optional[str] = None,
) -> torch.Tensor:
    arch = _resolve_arch(arch)
    if arch == "gfx938":
        return pack_int8_weight_enk_to_w6_low_latency(weight)
    raise RuntimeError(f"marlin_fp8_masked_weight does not support GPU arch {arch}; expected gfx938")


def marlin_fp8_contiguous_weight(
    weight: torch.Tensor,
    *,
    arch: Optional[str] = None,
) -> torch.Tensor:
    arch = _resolve_arch(arch)
    if arch == "gfx938":
        return pack_int8_weight_enk_to_w6_low_latency(weight)
    raise RuntimeError(f"marlin_fp8_contiguous_weight does not support GPU arch {arch}; expected gfx938")


pack_i8_contiguous_weight = marlin_i8_contiguous_weight
pack_i8_masked_weight = marlin_i8_masked_weight
pack_fp8_contiguous_weight = marlin_fp8_contiguous_weight
pack_fp8_masked_weight = marlin_fp8_masked_weight


pack_w8a8_gfx936_weight_to_w6 = pack_i8_contiguous_weight_gfx936_w6
pack_int8_weight_enk_to_w6_gfx936_pack_permute = pack_i8_contiguous_weight_gfx936_w6
