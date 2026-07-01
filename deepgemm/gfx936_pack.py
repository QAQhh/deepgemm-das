import torch

_CUSTOMER_N_TILE = 16
_CUSTOMER_K_TILE = 16
_CUSTOMER_K_PACK = _CUSTOMER_K_TILE * 4


def pack_w8a8_gfx936_weight_to_w6(weight_enk: torch.Tensor) -> torch.Tensor:
    """Pack logical [E, N, K] W8A8 int8 weights for gfx936/gfx92a/gfx928 HIPC kernels.

    The gfx936/gfx92a int8 MMAC consumes the B operand in a different N16 lane order
    from gfx938. This pack-time permutation keeps the kernel load path natural.
    Output layout is [E, K/64, N/16, 4, 16, 16].
    """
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


# Backward-compatible alias for earlier gfx936/gfx92a experiments.
pack_int8_weight_enk_to_w6_gfx936_pack_permute = pack_w8a8_gfx936_weight_to_w6
