import torch
from typing import Optional, Dict, Any, List, NamedTuple
import functools
import os
import math
from . import op
def mqa_logits(Q: torch.Tensor, K: torch.Tensor, Weights: torch.Tensor, ks:torch.Tensor, ke:torch.Tensor, clean_logits: bool = True) -> torch.Tensor:
    q_seq_len, num_heads, head_dim = Q.shape
    kv_seq_len = K.shape[0]
    outs = op.mqa_logits(Q, K, Weights, ks, ke, q_seq_len, kv_seq_len, num_heads, head_dim, clean_logits)
    # outs = torch.nn.functional.linear(Q.view(q_seq_len*num_heads, head_dim), K)
    return outs