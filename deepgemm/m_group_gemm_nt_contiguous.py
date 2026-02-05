import torch
from typing import Optional, Dict, Any, List, NamedTuple
import functools
import os
import math
from . import op

def m_grouped_i8_gemm_nt_contiguous( a: tuple[torch.Tensor, torch.Tensor],
                                       b: tuple[torch.Tensor, torch.Tensor], 
                                       output:torch.Tensor, m_indices:torch.Tensor, 
                                       config: Optional[Dict[str, Any]] = {"MODE": 1000,}) -> torch.Tensor:
    mode = config['MODE']
    input, a_scale = a
    b_qweight, b_scale = b
    return op.m_grouped_w8a8_gemm_nt_contiguous(input, b_qweight, output, a_scale, b_scale, m_indices, mode) 

def m_grouped_i8_gemm_nt_contiguous_nopad( a: tuple[torch.Tensor, torch.Tensor],
                                             b: tuple[torch.Tensor, torch.Tensor],
                                             output:torch.Tensor, m_indices:torch.Tensor,
                                             token_per_expert:torch.Tensor) -> torch.Tensor:
    input, a_scale = a
    b_qweight, b_scale = b
    return op.m_grouped_w8a8_gemm_nt_nopad_contiguous(input, b_qweight, output, a_scale, b_scale, m_indices, token_per_expert)     

def m_grouped_fp8_gemm_nt_contiguous( a: tuple[torch.Tensor, torch.Tensor],
                                             b: tuple[torch.Tensor, torch.Tensor],
                                             output:torch.Tensor, m_indices:torch.Tensor,
                                             config: Optional[Dict[str, Any]] = {"MODE": 1000,}) -> torch.Tensor:
    mode = config['MODE']
    input, a_scale = a
    b_qweight, b_scale = b
    return op.m_grouped_fp8_gemm_nt_contiguous(input, b_qweight, output, a_scale, b_scale, m_indices, mode) 

def m_grouped_bf16_gemm_nt_contiguous( a: tuple[torch.Tensor, torch.Tensor],
                                             b: tuple[torch.Tensor, torch.Tensor],
                                             output:torch.Tensor, m_indices:torch.Tensor,
                                             config: Optional[Dict[str, Any]] = {"MODE": 1000,}) -> torch.Tensor:
    mode = config['MODE']
    M = a.shape[0]
    E, N = b.shape[0],b.shape[1]
    a_scale = torch.ones(M, dtype=torch.float32, device=a.device)
    b_scale = torch.ones((E,N),dtype=torch.float32, device=b.device)
    return op.m_grouped_w16a16_gemm_nt_contiguous(a, b, output, a_scale, b_scale, m_indices, mode)   