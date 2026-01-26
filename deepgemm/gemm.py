import torch
from typing import Optional, Dict, Any, List, NamedTuple, Tuple
import functools
import os
import math
from . import op

def fp8_gemm(a: Tuple[torch.Tensor, torch.Tensor],
                     b: Tuple[torch.Tensor, torch.Tensor],
                     d: torch.Tensor,
                     c: Optional[torch.Tensor] = None,
                     recipe: Optional[Tuple[int, int, int]] = None,
                     compiled_dims: str = "nk",
                     disable_ue8m0_cast: bool = False):
    batch = b[0].shape[0] if b[0].dim() == 3 else 1
    m = a[0].shape[1] if a[0].dim() == 3 else a[0].shape[0]
    n = b[0].shape[2] if b[0].dim() == 3 else b[0].shape[1]
    k = b[0].shape[1] if b[0].dim() == 3 else b[0].shape[0]
    gemm_layout = None
    if b[0].stride(-1) == 1 and a[0].stride(-1) == 1:
        gemm_layout = "NN"
    elif b[0].stride(-1) == 1 and a[0].stride(-1) != 1:
        gemm_layout = "NT"
    else:
        gemm_layout = "TN"
    if a[0].dtype == torch.int8:
        alpha = torch.tensor(1, dtype=torch.int32, device='cpu')
        beta = torch.tensor(0, dtype=torch.int32, device='cpu')
    elif a[0].dtype == torch.float8_e4m3fn:
        alpha = torch.tensor(1, dtype=torch.float32, device='cpu')
        beta = torch.tensor(0, dtype=torch.float32, device='cpu')
    else:
        raise ("不支持类型")
    op.fp8_gemm(b[0], a[0], b[1], a[1], d, n, m, k, batch, gemm_layout, alpha, beta, None)

    