# deepgemm API 接口文档

## 通用接口（gfx936/gfx938）

### `m_grouped_i8_gemm_nt_contiguous`

来源：`test_deepgemm_contiguous_w8a8_int8_shuffle_unique.py`、`test_deepgemm_contiguous_w8a8_int8_non_shuffle_unique.py`

contiguous grouped W8A8/INT8 GEMM 统一入口。

```python
def m_grouped_i8_gemm_nt_contiguous(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    output: torch.Tensor,
    m_indices: torch.Tensor,
    config: Optional[Dict[str, Any]] = None,
    *,
    shuffle_unique: int = 1,
) -> torch.Tensor:
```

参数：

- `a`：`(q_a, a_scale)`，`q_a` 为 `[M, K]` int8，`a_scale` 为 `[M]` 或 `[M, 1]`。
- `b`：`(packed_weight, b_scale)`，`packed_weight` 必须使用 `marlin_i8_contiguous_weight` 生成，`b_scale` 为 `[E, N]` 或 `[E, N, 1]`。
- `output`：输出 tensor，shape `[M, N]`，通常为 bf16/fp16。
- `m_indices`：shape `[M]`，dtype int32。`m_indices[i]` 表示第 `i` 行属于哪个 expert，padding 行填 `-1`。
- `shuffle_unique`：权重重排格式选择，默认 `1`。`1` 表示统一权重重排格式，`0` 表示非统一权重重排格式。

调用顺序：先重排权重，再调用 GEMM。`marlin_i8_contiguous_weight` 和 GEMM 的 `shuffle_unique` 必须保持一致。

```python
packed_b = marlin_i8_contiguous_weight(
    b_int8,
    shuffle_unique=shuffle_unique,
)
b = [packed_b, b_scale]

m_grouped_i8_gemm_nt_contiguous(
    a,
    b,
    output,
    m_indices,
    shuffle_unique=shuffle_unique,
)
```

计算语义：

```text
output[i] = q_a[i] @ weight[e].T * a_scale[i] * b_scale[e]
e = m_indices[i], m_indices[i] >= 0
```

`m_indices[i] == -1` 的 padding 行不保证输出有效。

### `marlin_i8_contiguous_weight`

来源：`deepgemm/group_gemm_weight_pack.py`

contiguous INT8/W8A8 权重重排入口。

```python
def marlin_i8_contiguous_weight(
    weight: torch.Tensor,
    *,
    shuffle_unique: int = 1,
    arch: Optional[str] = None,
) -> torch.Tensor:
```

参数：

- `weight`：原始权重，shape `[E, N, K]`，dtype int8。
- `shuffle_unique`：权重重排格式选择，需与 `m_grouped_i8_gemm_nt_contiguous` 的同名参数保持一致。`1` 表示统一权重重排格式，`0` 表示非统一权重重排格式。
- `arch`：默认 `None`，内部使用当前 GPU 架构；一般不需要显式传入。

### `m_grouped_i8_gemm_nt_masked`

来源：`test_deepgemm_masked_w8a8_int8_shuffle_unique.py`、`test_deepgemm_masked_w8a8_int8_non_shuffle_unique.py`

masked grouped W8A8/INT8 GEMM 统一入口。

```python
def m_grouped_i8_gemm_nt_masked(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m_per_group: int,
    config: Optional[Dict[str, Any]] = None,
    *,
    shuffle_unique: int = 1,
    block_wise: bool = False,
    cu: Optional[int] = None,
) -> torch.Tensor:
```

参数：

- `a`：`(q_a, a_scale)`，`q_a` 为 `[E, M_pad, K]` int8，`a_scale` 为 `[E, M_pad]` 或 `[E, M_pad, 1]`。
- `b`：`(packed_weight, b_scale)`，`packed_weight` 必须使用 `marlin_i8_masked_weight` 生成，`b_scale` 为 `[E, N]` 或 `[E, N, 1]`。
- `d`：输出 tensor，shape `[E, M_pad, N]`，通常为 bf16/fp16。
- `masked_m`：shape `[E]`，dtype int32，表示每个 expert 的有效行数。
- `expected_m_per_group`：kernel launch 使用的每个 expert token 上限，通常由框架侧按固定 bucket/capacity 传入，可大于实际 `masked_m`；避免在 GEMM 调用热路径里通过 `masked_m.max().item()` 临时计算。
- `shuffle_unique`：权重重排格式选择，默认 `1`。`1` 表示统一权重重排格式，`0` 表示非统一权重重排格式。

调用顺序：先重排权重，再调用 GEMM。`marlin_i8_masked_weight` 和 GEMM 的 `shuffle_unique` 必须保持一致。

```python
packed_weight = marlin_i8_masked_weight(
    weight,
    shuffle_unique=shuffle_unique,
)
b = [packed_weight, b_scale]

m_grouped_i8_gemm_nt_masked(
    a,
    b,
    d,
    masked_m,
    expected_m_per_group,
    shuffle_unique=shuffle_unique,
)
```

计算语义：

```text
d[e, :masked_m[e], :] = q_a[e, :masked_m[e], :] @ weight[e].T * a_scale * b_scale
```

`d[e, masked_m[e]:, :]` 不保证输出有效。

### `marlin_i8_masked_weight`

来源：`deepgemm/group_gemm_weight_pack.py`

masked INT8/W8A8 权重重排入口。

```python
def marlin_i8_masked_weight(
    weight: torch.Tensor,
    *,
    shuffle_unique: int = 1,
    arch: Optional[str] = None,
) -> torch.Tensor:
```

参数：

- `weight`：原始权重，shape `[E, N, K]`，dtype int8。
- `shuffle_unique`：权重重排格式选择，需与 `m_grouped_i8_gemm_nt_masked` 的同名参数保持一致。`1` 表示统一权重重排格式，`0` 表示非统一权重重排格式。
- `arch`：默认 `None`，内部使用当前 GPU 架构；一般不需要显式传入。

## gfx936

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

### `m_grouped_fp8_gemm_nt_contiguous`

来源：`test_deepgemm_contiguous_w8a8_fp8.py`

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
    weight_w6 由 marlin_fp8_contiguous_weight(weight_fp8) 生成。
    """
```

### `marlin_fp8_contiguous_weight`

来源：`deepgemm/group_gemm_weight_pack.py`

contiguous W8A8/FP8 权重重排入口，配套 `m_grouped_fp8_gemm_nt_contiguous` 使用。

```python
def marlin_fp8_contiguous_weight(
    weight: torch.Tensor,
    *,
    arch: Optional[str] = None,
) -> torch.Tensor:
```

参数：

- `weight`：原始 FP8 权重，shape `[E, N, K]`。
- `arch`：默认 `None`，内部使用当前 GPU 架构；一般不需要显式传入。
- 返回值：重排后的 `weight_w6`，作为 GEMM 的 `b[0]` 传入。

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

### `m_grouped_fp8_gemm_nt_masked`

来源：`test_deepgemm_masked_w8a8_fp8.py`

```python
def m_grouped_fp8_gemm_nt_masked(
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
    masked grouped FP8 GEMM，per-channel weight scale。
    """
```

### `marlin_fp8_masked_weight`

来源：`deepgemm/group_gemm_weight_pack.py`

masked W8A8/FP8 权重重排入口，配套 `m_grouped_fp8_gemm_nt_masked` 使用。

```python
def marlin_fp8_masked_weight(
    weight: torch.Tensor,
    *,
    arch: Optional[str] = None,
) -> torch.Tensor:
```

参数：

- `weight`：原始 FP8 权重，shape `[E, N, K]`。
- `arch`：默认 `None`，内部使用当前 GPU 架构；一般不需要显式传入。
- 返回值：重排后的 `weight_w6`，作为 GEMM 的 `b[0]` 传入。

### `m_grouped_fp8_gemm_nt_masked_tensor_wise`

来源：`test_deepgemm_masked_w8a8_fp8_tensor_wise.py`

```python
def m_grouped_fp8_gemm_nt_masked_tensor_wise(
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
    masked grouped FP8 GEMM，tensor-wise weight scale。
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

## 兼容说明

当前版本保留部分旧接口名称，用于兼容已有框架侧调用；兼容入口集中在 `legacy_compat.py`，不作为新代码推荐用法。新代码建议使用本文档中的统一 GEMM 接口和 `marlin_*_weight` 权重重排接口。旧接口名称仅作兼容保留，后续版本会逐步移除，新增调用不要继续依赖旧名称。

## 分页 Attention 接口（gfx936/gfx938）

### `paged_mqa_logits`

来源：`op_test/test_paged_mqa_logits.py`

Dense decode 分页 MQA logits，计算各 head 的 QK 点积，经 ReLU 后按 weights 加权求和；不包含 softmax 或 value 聚合。

```python
def paged_mqa_logits(
    q: torch.Tensor,                   # [B, R, H, 128]
    fused_kv_cache: torch.Tensor,      # [P, S, 1, 128] 或量化布局 [P, S, 1, 132]
    weights: torch.Tensor,             # [B*R, H] float32
    context_lens: torch.Tensor,        # [B] int32
    block_table: torch.Tensor,         # [B, T] int32
    max_model_len: int,
    *,
    out: Optional[torch.Tensor] = None,
    clean_logits: bool = True,
) -> torch.Tensor:
```

参数：

- `B` 为 batch，`R` 为 NextN，`H` 为 head 数；`P` 为物理页数，`S` 为每页 token 数（`BLOCK_KV`），`T` 为每个请求的页表长度。
- `fused_kv_cache`：BF16/FP16 直接存储 KV；FP8 用 uint8 存储 E4M3FN bytes，INT8 用 int8 存储。
  量化 cache 每页先存 `S*128` 个 KV bytes，再存 `S` 个 FP32 scale，而非逐 token 交错存储。
- `context_lens` 包含本次 `R` 个 decode token。须满足 `R <= context_lens[b] <= min(max_model_len, T*S)`。
- `block_table` 将逻辑页映射到物理页，所用页号须位于 `[0, P)`。
- `max_model_len` 为正 int32 输出列数；不要求为未使用的输出 tail 分配 KV 页。
- `out` 可选，须为连续 FP32 `[B*R, max_model_len]`，且不与输入共享 storage。
- `clean_logits=True` 将 causal mask 和 tail 填为 `-inf`；`False` 时非有效区不保证清理。

支持组合（`D=128`，`B>0`，`B*R<=65535`）：

| Q / KV dtype | R | H | S |
| --- | --- | --- | --- |
| E4M3FN / packed E4M3FN、BF16 / packed E4M3FN | 1/2 | 8/16/32/64 | 4/8/16/32/64 |
| BF16 / BF16、FP16 / FP16、INT8 / packed INT8 | 1–5 | 8/16/32/64 | 4/8/16/32/64 |
| E4M3FN / packed E4M3FN | 1/2/4 | 32/64 | 1/64 |

输入须在同一 GPU 且不参与 autograd；Q、weights、context_lens 连续，cache 页内和页表行内连续，
`cache.stride(0)`（按元素计）须为 4 的倍数。E4M3FN Q 与 packed FP8 cache 的存储地址须 4-byte 对齐。
`S=1` 或 FP8 `R=4` 时，cache 和页表须完全连续，且 `P*S*132<=INT_MAX`。
返回 FP32 `[B*R, max_model_len]`，未传 `out` 时输出可能带行间 padding。

计算语义（`k[b,t]` 为经页表寻址并按实际存储 scale 反量化后的 KV）：

```text
logits[b*R+r, t] = sum_h(weights[b*R+r, h] * max(dot(q[b,r,h], k[b,t]), 0))
有效位置：0 <= t < context_lens[b] - R + r + 1
其余位置：-inf（clean_logits=True）
```

调用示例：

```python
logits = deepgemm.paged_mqa_logits(
    q, fused_kv_cache, weights, context_lens, block_table,
    max_model_len=111000, clean_logits=True,
)
```
