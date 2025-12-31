import torch
from typing import Optional, Dict, Any, List, NamedTuple, Tuple
import functools
import os
import math
from . import op
import lightop


def fp8_gemm_nt(a: Tuple[torch.Tensor, torch.Tensor],
                     b: Tuple[torch.Tensor, torch.Tensor],
                     d: torch.Tensor,
                     c: Optional[torch.Tensor] = None,
                     recipe: Optional[Tuple[int, int, int]] = None,
                     compiled_dims: str = "nk",
                     disable_ue8m0_cast: bool = False) -> None:
    
    status, w8a8_out = lightop.gemm_w8a8_smooth(a[0],b[0],a[1],b[1],c,d.dtype)
    d.copy_(w8a8_out)