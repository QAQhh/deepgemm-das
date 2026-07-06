# deepgemm API 接口文档

## gfx936

### `m_grouped_w8a8_gemm_nt_contiguous_gfx936`

来源：`test_deepgemm_contiguous_w8a8_int8_gfx936.py`

```python
def m_grouped_w8a8_gemm_nt_contiguous_gfx936(
    a: tuple[torch.Tensor, torch.Tensor],       # (q_a, a_scale)，q_a [M, K] int8，a_scale [M] 或 [M, 1]
    b: tuple[torch.Tensor, torch.Tensor],       # (w6_weight, b_scale)，w6_weight [E, K/64, N/16, 4, 16, 16] int8，b_scale [E, N] 或 [E, N, 1]
    output: torch.Tensor,                       # bf16/fp16 输出 [M, N]
    m_indices: torch.Tensor,                    # 行到 expert 的映射 [M]，padding 行为 -1，dtype int32
    config: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """
    gfx936/gfx92a contiguous grouped W8A8 GEMM。

    w6_weight 由 pack_w8a8_gfx936_weight_to_w6(weight) 生成，
    原始 weight 形状为 [E, N, K]，要求 N % 16 == 0 且 K % 64 == 0。

    语义：对 m_indices[i] >= 0 的行，
    output[i] = q_a[i] @ weight[e].T * a_scale[i] * b_scale[e]。
    m_indices[i] == -1 的 padding 行不保证有效。
    """
```

### `m_grouped_w8a8_gemm_nt_masked_gfx936`

来源：`test_deepgemm_masked_w8a8_int8_gfx936.py`

```python
def m_grouped_w8a8_gemm_nt_masked_gfx936(
    a: tuple[torch.Tensor, torch.Tensor],       # (q_a, a_scale)，q_a [E, M_pad, K] int8，a_scale [E, M_pad] 或 [E, M_pad, 1]
    b: tuple[torch.Tensor, torch.Tensor],       # (w6_weight, w_scale)，w6_weight [E, K/64, N/16, 4, 16, 16] int8，w_scale [E, N] 或 [E, N, 1]
    d: torch.Tensor,                            # bf16/fp16 输出 [E, M_pad, N]
    masked_m: torch.Tensor,                     # 每个 expert 有效行数 [E]，dtype int32
    expected_m_per_group: int,                  # kernel launch 使用的 max_tokens，测试中通常取 int(masked_m.max().item())
    *,
    block_wise: bool = False,
    cu: int = 128,
) -> torch.Tensor:
    """
    gfx936/gfx92a masked grouped W8A8 GEMM。

    w6_weight 由 pack_w8a8_gfx936_weight_to_w6(weight) 生成，
    原始 weight 形状为 [E, N, K]，要求 N % 16 == 0 且 K % 64 == 0。

    语义：只保证 d[e, :masked_m[e], :] 有效，
    d[e, masked_m[e]:, :] 不保证有效。
    """
```

### `m_grouped_w4a8_gemm_nt_masked`

来源：`test_deepgemm_masked_w4a8.py`

```python
def m_grouped_w4a8_gemm_nt_masked(
    a: tuple[torch.Tensor, torch.Tensor],   # (q_a, a_scale)，q_a [E, M_pad, K] int8
    b: tuple[torch.Tensor, torch.Tensor],   # (weight_marlin, w_scale)，w_scale [E, N, 1]
    d: torch.Tensor,                        # bf16 输出 [E, M_pad, N]
    masked_m: torch.Tensor,                 # [E] int32
    expected_m_per_group: int,
    config: Optional[Dict[str, Any]] = {"MODE": 1002},
) -> torch.Tensor:
    """
    masked grouped W4A8 GEMM。
    weight 原始形状为 [E, N, K//2]，需要 weight4bit_nt_kpack2_marlin2_qqq_from_packed 预处理。
    """
```

### `m_grouped_bf16_gemm_nt_masked`

来源：`test_deepgemm_masked_w16a16_bf16.py`

```python
def m_grouped_bf16_gemm_nt_masked(
    a: torch.Tensor,                       # bf16 激活 [E, M_pad, K]
    b: torch.Tensor,                       # bf16 权重 [E, N, K]
    d: torch.Tensor,                       # bf16 输出 [E, M_pad, N]
    masked_m: torch.Tensor,                # [E] int32
    expected_m_per_group: int,
    config: Optional[Dict[str, Any]] = {"MODE": 1000},
) -> torch.Tensor:
    """
    masked grouped BF16 GEMM。
    语义：d[e, :masked_m[e], :] = a[e, :masked_m[e], :] @ b[e].T。
    """
```

### `m_grouped_bf16_gemm_nt_contiguous`

来源：`deepgemm/m_group_gemm_nt_contiguous.py`

```python
def m_grouped_bf16_gemm_nt_contiguous(
    a: torch.Tensor,                       # bf16 激活 [M, K]
    b: torch.Tensor,                       # bf16 权重 [E, N, K]
    output: torch.Tensor,                  # bf16 输出 [M, N]
    m_indices: torch.Tensor,               # [M] int32，行到 expert 的映射，padding 行为 -1
    config: Optional[Dict[str, Any]] = {"MODE": 1000},
) -> torch.Tensor:
    """
    contiguous grouped BF16 GEMM。
    语义：对 m_indices[i] >= 0 的行，计算 output[i] = a[i] @ b[e].T。
    b 是普通 contiguous BF16 张量，不需要 pack。
    """
```

## gfx938

### `m_grouped_i8_gemm_nt_contiguous`

来源：`test_deepgemm_contiguous_w8a8_int8.py`

```python
def m_grouped_i8_gemm_nt_contiguous(
    a: tuple[torch.Tensor, torch.Tensor],   # (a_int8, a_scale)，a_int8 [M, K]，a_scale [M]
    b: tuple[torch.Tensor, torch.Tensor],   # (weight_w6, b_scale)，b_scale [E, N]
    output: torch.Tensor,                   # bf16 输出 [M, N]
    m_indices: torch.Tensor,                # [M] int32，行到 expert 的映射，padding 行为 -1
    config: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """
    contiguous grouped W8A8 GEMM。
    weight_w6 由 pack_int8_weight_enk_to_w6_low_latency(weight) 生成。
    """
```

### `m_grouped_w8a8_gemm_nt_masked_ll`

来源：`test_deepgemm_masked_w8a8_int8.py`

```python
def m_grouped_w8a8_gemm_nt_masked_ll(
    a: tuple[torch.Tensor, torch.Tensor],   # (q_a, a_scale)，q_a [E, M_pad, K] int8
    b: tuple[torch.Tensor, torch.Tensor],   # (weight_w6, b_scale)，b_scale [E, N] 或 [E, N, 1]
    d: torch.Tensor,                        # bf16 输出 [E, M_pad, N]
    masked_m: torch.Tensor,                 # [E] int32
    expected_m_per_group: int,
    config: Optional[Dict[str, Any]] = None,
    *,
    block_wise: bool = False,
    cu: int = 128,
) -> torch.Tensor:
    """
    low-latency masked grouped W8A8 GEMM。
    weight_w6 由 pack_int8_weight_enk_to_w6_low_latency(weight) 生成。
    """
```

### `m_grouped_fp8_gemm_nt_contiguous`

来源：`test_deepgemm_contiguous_w8a8_fp8.py`、`test_deepgemm_contiguous_w8a8_fp8_real_scenario.py`

```python
def m_grouped_fp8_gemm_nt_contiguous(
    a: tuple[torch.Tensor, torch.Tensor],   # (a_fp8, a_scale)，a_fp8 [M, K] fp8，a_scale [M]
    b: tuple[torch.Tensor, torch.Tensor],   # (weight_w6, b_scale)，b_scale [E, N]
    output: torch.Tensor,                   # bf16 输出 [M, N]
    m_indices: torch.Tensor,                # [M] int32，padding 行为 -1
    config: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """
    contiguous grouped FP8 GEMM，per-channel weight scale。
    weight_w6 由 pack_int8_weight_enk_to_w6_low_latency(weight_fp8) 生成。
    """
```

### `m_grouped_fp8_gemm_nt_contiguous_tensor_wise`

来源：`test_deepgemm_contiguous_w8a8_fp8_tensor_wise.py`

```python
def m_grouped_fp8_gemm_nt_contiguous_tensor_wise(
    a: tuple[torch.Tensor, torch.Tensor],   # (a_fp8, a_scale)，a_fp8 [M, K]，a_scale [M]
    b: tuple[torch.Tensor, torch.Tensor],   # (weight_w6, b_scale)，b_scale [E] 或 [E, 1]
    output: torch.Tensor,                   # bf16 输出 [M, N]
    m_indices: torch.Tensor,                # [M] int32，padding 行为 -1
    config: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """
    contiguous grouped FP8 GEMM，tensor-wise weight scale。
    """
```

### `m_grouped_bf16_gemm_nt_contiguous`

来源：`deepgemm/m_group_gemm_nt_contiguous.py`

```python
def m_grouped_bf16_gemm_nt_contiguous(
    a: torch.Tensor,                       # bf16 激活 [M, K]
    b: torch.Tensor,                       # bf16 权重 [E, N, K]
    output: torch.Tensor,                  # bf16 输出 [M, N]
    m_indices: torch.Tensor,               # [M] int32，行到 expert 的映射，padding 行为 -1
    config: Optional[Dict[str, Any]] = {"MODE": 1000},
) -> torch.Tensor:
    """
    contiguous grouped BF16 GEMM。
    语义：对 m_indices[i] >= 0 的行，计算 output[i] = a[i] @ b[e].T。
    b 是普通 contiguous BF16 张量，不需要 pack。
    """
```

### `m_grouped_fp8_gemm_nt_masked_ll`

来源：`test_deepgemm_masked_w8a8_fp8.py`

```python
def m_grouped_fp8_gemm_nt_masked_ll(
    a: tuple[torch.Tensor, torch.Tensor],   # (input_fp8, input_scale)，input_fp8 [E, M_pad, K]
    b: tuple[torch.Tensor, torch.Tensor],   # (weight_w6, weight_scale)，weight_scale [E, N, 1]
    d: torch.Tensor,                        # bf16 输出 [E, M_pad, N]
    masked_m: torch.Tensor,                 # [E] int32
    expected_m_per_group: int,
    enable_overlap: bool = False,
    signal: Optional[torch.Tensor] = None,
    config: Optional[Dict[str, Any]] = None,
    *,
    block_wise: bool = False,
    cu: int = 128,
) -> torch.Tensor:
    """
    low-latency masked grouped FP8 GEMM，per-channel weight scale。
    """
```

### `m_grouped_fp8_gemm_nt_masked_ll_tensor_wise`

来源：`test_deepgemm_masked_w8a8_fp8_tensor_wise.py`

```python
def m_grouped_fp8_gemm_nt_masked_ll_tensor_wise(
    a: tuple[torch.Tensor, torch.Tensor],   # (input_fp8, input_scale)，input_fp8 [E, M_pad, K]
    b: tuple[torch.Tensor, torch.Tensor],   # (weight_w6, weight_scale)，weight_scale [E] 或 [E, 1]
    d: torch.Tensor,                        # bf16 输出 [E, M_pad, N]
    masked_m: torch.Tensor,                 # [E] int32
    expected_m_per_group: int,
    enable_overlap: bool = False,
    signal: Optional[torch.Tensor] = None,
    config: Optional[Dict[str, Any]] = None,
    *,
    cu: int = 128,
) -> torch.Tensor:
    """
    low-latency masked grouped FP8 GEMM，tensor-wise weight scale。
    """
```

### `m_grouped_w4a8_gemm_nt_masked`

来源：`test_deepgemm_masked_w4a8.py`

```python
def m_grouped_w4a8_gemm_nt_masked(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m_per_group: int,
    config: Optional[Dict[str, Any]] = {"MODE": 1002},
) -> torch.Tensor:
    """
    masked grouped W4A8 GEMM。
    a = (q_a, a_scale)，b = (weight_marlin, w_scale)。
    """
```

### `m_grouped_bf16_gemm_nt_masked`

来源：`test_deepgemm_masked_w16a16_bf16.py`

```python
def m_grouped_bf16_gemm_nt_masked(
    a: torch.Tensor,                       # [E, M_pad, K] bf16
    b: torch.Tensor,                       # [E, N, K] bf16
    d: torch.Tensor,                       # [E, M_pad, N] bf16
    masked_m: torch.Tensor,                # [E] int32
    expected_m_per_group: int,
    config: Optional[Dict[str, Any]] = {"MODE": 1000},
) -> torch.Tensor:
    """
    masked grouped BF16 GEMM。
    语义：d[e, :masked_m[e], :] = a[e, :masked_m[e], :] @ b[e].T。
    """
```

### `fp8_gemm`

来源：`test_fp8_gemm.py`

```python
def fp8_gemm(
    a: tuple[torch.Tensor, torch.Tensor],   # (a_fp8, scale_a)，a_fp8 [M, K]，scale_a [M]
    b: tuple[torch.Tensor, torch.Tensor],   # (b_fp8, scale_b)，b_fp8 [N, K]，scale_b [N]
    d: torch.Tensor,                        # 输出 [M, N]，bf16 或 fp16
    c: Optional[torch.Tensor] = None,
    recipe: Optional[tuple[int, int, int]] = None,
    compiled_dims: str = "nk",
    disable_ue8m0_cast: bool = False,
) -> None:
    """
    FP8 GEMM，NT 布局。
    语义：d = (a_fp8 * scale_a) @ (b_fp8 * scale_b).T。
    """
```

### `einsum`

来源：`test_einsum.py`

```python
def einsum(
    pattern: str,
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    c: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    BF16 einsum。op_test 覆盖模式：
    - "bmk,bnk->mn"
    - "bhr,hdr->bhd"
    - "bhd,hdr->bhr"
    """
```

### `fp8_einsum`

来源：`test_einsum.py`

```python
def fp8_einsum(
    pattern: str,
    x: tuple[torch.Tensor, torch.Tensor],
    y: tuple[torch.Tensor, torch.Tensor],
    z: torch.Tensor,
    recipe: Optional[tuple[int, int, int]] = None,
) -> torch.Tensor:
    """
    FP8 einsum。op_test 覆盖模式：
    - "bhr,hdr->bhd"
    - "bhd,hdr->bhr"
    - "bhd,bhr->hdr"
    """
```

### `tf32_hc_pernorm_gemm`

来源：`test_tf32_hc_pernorm_gemm.py`

```python
def tf32_hc_pernorm_gemm(
    a: torch.Tensor,                       # bf16 输入 [M, K]
    b: torch.Tensor,                       # float32 权重 [N, K]
    d: torch.Tensor,                       # float32 输出 [M, N] 或 [num_splits, M, N]
    sqr_sum: torch.Tensor,                 # float32 行平方和 [M] 或 [num_splits, M]
    num_splits: Optional[int] = None,
) -> None:
    """
    TF32 hyperconnection pernorm GEMM。
    输出 d 对应 a.float() @ b.T；sqr_sum 对应 a.float().square().sum(-1)。
    num_splits 不为 None 时，测试中使用分片输出后再 sum(0) 得到最终结果。
    """
```
