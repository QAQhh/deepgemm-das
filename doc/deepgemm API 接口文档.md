# deepgemm API 接口文档

## Grouped_GEMM算子接口

### 通用接口（gfx936/gfx938/gfx92a）

#### `m_grouped_i8_gemm_nt_contiguous`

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
) :
```

参数：

- `a`：`(q_a, a_scale)`，`q_a` 为 `[M, K]` int8，`a_scale` 为 `[M]` 或 `[M, 1]`。
- `b`：`(packed_weight, b_scale)`，`packed_weight` 必须使用  `marlin_i8_contiguous_weight`/`pack_i8_contiguous_weight`生成，`b_scale` 为 `[E, N]` 或 `[E, N, 1]`。
- `output`：输出 tensor，shape `[M, N]`，通常为 bf16/fp16。
- `m_indices`：shape `[M]`，dtype int32。`m_indices[i]` 表示第 `i` 行属于哪个 expert，padding 行填 `-1`。
- `shuffle_unique`：权重重排格式选择，默认 `1`。`1` 表示Prefill-Decode统一权重重排格式，`0` 表示Prefill-Decode非统一权重重排格式。

调用顺序：先重排权重，再调用 GEMM。`pack_i8_contiguous_weight` 和 GEMM 的 `shuffle_unique` 必须保持一致。

```python
packed_b = pack_i8_contiguous_weight(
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

#### `marlin_i8_contiguous_weight`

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

#### `m_grouped_i8_gemm_nt_masked`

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
) :
```

参数：

- `a`：`(q_a, a_scale)`，`q_a` 为 `[E, M_pad, K]` int8，`a_scale` 为 `[E, M_pad]` 或 `[E, M_pad, 1]`。
- `b`：`(packed_weight, b_scale)`，`packed_weight` 必须使用  `marlin_i8_masked_weight`/`pack_i8_masked_weight` 生成，`b_scale` 为 `[E, N]` 或 `[E, N, 1]`。
- `d`：输出 tensor，shape `[E, M_pad, N]`，通常为 bf16/fp16。
- `masked_m`：shape `[E]`，dtype int32，表示每个 expert 的有效行数。
- `expected_m_per_group`：kernel launch 使用的每个 expert token 上限，通常由框架侧按固定 bucket/capacity 传入，可大于实际 `masked_m`；避免在 GEMM 调用热路径里通过 `masked_m.max().item()` 临时计算。
- `shuffle_unique`：权重重排格式选择，默认 `1`。`1` 表示统一权重重排格式，`0` 表示非统一权重重排格式。

调用顺序：先重排权重，再调用 GEMM。`pack_i8_masked_weight` 和 GEMM 的 `shuffle_unique` 必须保持一致。

```python
packed_weight = pack_i8_masked_weight(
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

#### `marlin_i8_masked_weight`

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

#### `m_grouped_w4a8_gemm_nt_contiguous_hipc`

来源：`test_deepgemm_masked_w4a8_hipc.py`

contiguous grouped W8A8/INT8 GEMM 统一入口。

```python
def m_grouped_w4a8_gemm_nt_contiguous_hipc(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    output: torch.Tensor,
    m_indices: torch.Tensor,
    config: Optional[Dict[str, Any]] = None,
):
```

参数：

- `a`：`(q_a, a_scale)`，`q_a` 为 `[M, K]` int8，`a_scale` 为 `[M]` 或 `[M, 1]`。
- `b`：`(packed_weight, b_scale)`，`packed_weight` 必须使用 `pack_w4a8_moe_hipc_weight`/`pack_w4a8_contiguous_weight`生成，`b_scale` 为 `[E, N]` 或 `[E, N, 1]`。
- `output`：输出 tensor，shape `[M, N]`，通常为 bf16/fp16。
- `m_indices`：shape `[M]`，dtype int32。`m_indices[i]` 表示第 `i` 行属于哪个 expert，padding 行填 `-1`。

#### `m_grouped_w4a8_gemm_nt_masked_hipc`

来源：`test_deepgemm_masked_w4a8_hipc.py`

masked grouped W4A8 GEMM 入口。

```python
def m_grouped_w4a8_gemm_nt_masked_hipc(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m_per_group: int,
    config: Optional[Dict[str, Any]] = None,
    *,
    enable_overlap: bool = False,
    signal: Optional[torch.Tensor] = None,
) -> (int, int):
    """
	masked grouped W4A8 GEMM。
    """
```

参数：

- `a`：`(q_a, a_scale)`，`q_a` 为 `[E, M_pad, K]` int8，`a_scale` 为 `[E, M_pad]` 或 `[E, M_pad, 1]`。
- `b`：`(packed_weight, b_scale)`，`packed_weight` 必须使用 `pack_w4a8_moe_hipc_weight` /`pack_w4a8_masked_weight`生成，`b_scale` 为 `[E, N]` 或 `[E, N, 1]`。
- `d`：输出 tensor，shape `[E, M_pad, N]`，为 bf16/fp16。
- `masked_m`：shape `[E]`，dtype int32，表示每个 expert 的有效行数。
- `expected_m_per_group`：kernel launch 使用的每个 expert token 上限，通常由框架侧按固定 bucket/capacity 传入，可大于实际 `masked_m`；避免在 GEMM 调用热路径里通过 `masked_m.max().item()` 临时计算。
- `enable_overlap`/`signal`：overlap--SBO(Single-Batch Overlap) 特性，详见[overlap特性](#overlap特性)
- 返回值：`(batch_m, threshold)`配合实现overlap特性，不启用overlap特性可不接收。

#### `pack_w4a8_moe_hipc_weight`

来源：`deepgemm/group_gemm_weight_pack.py`

contiguous W4A8 权重重排入口。

```python
def pack_w4a8_moe_hipc_weight(
    weight: torch.Tensor,
) -> torch.Tensor:
```

参数：

- `weight`：原始`K`方向连续 int4 打包权重权重，shape `[E, N, K/2]`，dtype int8。

#### `m_grouped_bf16_gemm_nt_contiguous`

来源：`deepgemm/m_group_gemm_nt_contiguous.py`

```python
def m_grouped_bf16_gemm_nt_contiguous(
    a: torch.Tensor,                       # bf16 激活 [M, K]
    b: torch.Tensor,                       # bf16 权重 [E, N, K]
    output: torch.Tensor,                  # bf16 输出 [M, N]
    m_indices: torch.Tensor,               # [M] int32，行到 expert 的映射，padding 行为 -1
    config: Optional[Dict[str, Any]] = {"MODE": 1000},
) :
    """
    contiguous grouped BF16 GEMM。
    语义：对 m_indices[i] >= 0 的行，计算 output[i] = a[i] @ b[e].T。
    """
```

#### `m_grouped_bf16_gemm_nt_masked`

来源：`test_deepgemm_masked_w16a16_bf16.py`

```python
def m_grouped_bf16_gemm_nt_masked(
    a: torch.Tensor,                       # bf16 激活 [E, M_pad, K]
    b: torch.Tensor,                       # bf16 权重 [E, N, K]
    d: torch.Tensor,                       # bf16 输出 [E, M_pad, N]
    masked_m: torch.Tensor,                # [E] int32
    expected_m_per_group: int,
    config: Optional[Dict[str, Any]] = {"MODE": 1000},
) :
    """
    masked grouped BF16 GEMM。
    语义：d[e, :masked_m[e], :] = a[e, :masked_m[e], :] @ b[e].T。
    """
```

### gfx938/gfx92a

#### `m_grouped_fp8_gemm_nt_contiguous`

来源：`test_deepgemm_contiguous_w8a8_fp8.py`

```python
def m_grouped_fp8_gemm_nt_contiguous(
    a: tuple[torch.Tensor, torch.Tensor],   # (a_fp8, a_scale)，a_fp8 [M, K] fp8，a_scale [M]
    b: tuple[torch.Tensor, torch.Tensor],   # (weight, b_scale)，b_scale [E, N]
    output: torch.Tensor,                   # bf16 输出 [M, N]
    m_indices: torch.Tensor,                # [M] int32，padding 行为 -1
    config: Optional[Dict[str, Any]] = None,
) :
    """
    contiguous grouped FP8 GEMM，per-channel weight scale。
    weight 由 pack_fp8_contiguous_weight(weight_fp8) 生成。
    """
```

参数：

- `a`：`(q_a, a_scale)`，`q_a` 为 `[M, K]` fp8，`a_scale` 为 `[M]` 或 `[M, 1]`。
- `b`：`(packed_weight, b_scale)`，`packed_weight` 必须使用  `marlin_fp8_contiguous_weight`/`pack_fp8_contiguous_weight`生成，`b_scale` 为 `[E, N]` 或 `[E, N, 1]`。
- `output`：输出 tensor，shape `[M, N]`，通常为 bf16。
- `m_indices`：shape `[M]`，dtype int32。`m_indices[i]` 表示第 `i` 行属于哪个 expert，padding 行填 `-1`。
- `shuffle_unique`：权重重排格式选择，默认 `1`。`1` 表示Prefill-Decode统一权重重排格式，`0` 表示Prefill-Decode非统一权重重排格式。

#### `marlin_fp8_contiguous_weight`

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
- 返回值：重排后的 `weight`，作为 GEMM 的 `b[0]` 传入。

#### `m_grouped_fp8_gemm_nt_masked`

来源：`test_deepgemm_masked_w8a8_fp8.py`

```python
def m_grouped_fp8_gemm_nt_masked(
    a: tuple[torch.Tensor, torch.Tensor],   # (input_fp8, input_scale)，input_fp8 [E, M_pad, K]
    b: tuple[torch.Tensor, torch.Tensor],   # (weight, weight_scale)，weight_scale [E, N, 1]
    d: torch.Tensor,                        # bf16 输出 [E, M_pad, N]
    masked_m: torch.Tensor,                 # [E] int32
    expected_m_per_group: int,
    enable_overlap: bool = False,
    signal: Optional[torch.Tensor] = None,
    config: Optional[Dict[str, Any]] = None,
    *,
    block_wise: bool = False,
    cu: int = 128,
) -> (int, int):
    """
    masked grouped FP8 GEMM，per-channel weight scale。
    """
```

参数：

- `a`：`(q_a, a_scale)`，`q_a` 为 `[E, M_pad, K]` fp8，`a_scale` 为 `[E, M_pad]` 或 `[E, M_pad, 1]`。
- `b`：`(packed_weight, b_scale)`，`packed_weight` 必须使用  `marlin_fp8_masked_weight`/`pack_fp8_masked_weight`生成，`b_scale` 为 `[E, N]` 或 `[E, N, 1]`。
- `d`：输出 tensor，shape `[E, M_pad, N]`，通常为 bf16。
- `masked_m`：shape `[E]`，dtype int32，表示每个 expert 的有效行数。
- `expected_m_per_group`：kernel launch 使用的每个 expert token 上限，通常由框架侧按固定 bucket/capacity 传入，可大于实际 `masked_m`；避免在 GEMM 调用热路径里通过 `masked_m.max().item()` 临时计算。
- `enable_overlap`/`signal`：overlap--SBO(Single-Batch Overlap) 特性，详见[overlap特性](#overlap特性)
- 返回值：`(batch_m, threshold)`配合实现overlap特性，不启用overlap特性可不接收。

#### `marlin_fp8_masked_weight`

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
- 返回值：重排后的 `weight`，作为 GEMM 的 `b[0]` 传入。

### overlap特性

overlap特性是在做grouped_gemm时，向外通知已完成并写回显存的数据，供下游使用的特性。

#### 接口说明

以`m_grouped_fp8_gemm_nt_masked`为例

```python
def m_grouped_fp8_gemm_nt_masked(
    a: tuple[torch.Tensor, torch.Tensor],   
    b: tuple[torch.Tensor, torch.Tensor],   
    d: torch.Tensor,                        
    masked_m: torch.Tensor,                 
    expected_m_per_group: int,
    enable_overlap: bool = False,
    signal: Optional[torch.Tensor] = None, 
    config: Optional[Dict[str, Any]] = None,
    *,
) -> (int, int):
    """
    masked grouped FP8 GEMM，per-channel weight scale。
    """
```

当`overlap`值为`True`时启用overlap特性，已写回的结果通过`signal`传递。
- signal 需要传入全 0 数组，shape = `size_e × ceil_div(size_m, 64)`
- `m_grouped_fp8_gemm_nt_masked`返回值为`(batch_m, threshold)`, `batch_m`等于`64`或`128`
- 当grouped_gemm完成第`e`个专家的第`m`个`batch_m`计算写回时，`signal`的第`e*ceil_div(size_m/batch_m)+m`的值会等于`threshold`，表示数据已准备完成。
- 已支持overlap特性算子：`m_grouped_fp8_gemm_nt_masked`，`m_grouped_w4a8_gemm_nt_masked_hipc`

## 其余算子

#### `fp8_gemm`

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

#### `einsum`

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

#### `fp8_einsum`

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

#### `tf32_hc_prenorm_gemm`

来源：`test_tf32_hc_prenorm_gemm.py`

```python
def tf32_hc_prenorm_gemm(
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

### 分页 Attention 接口（gfx936/gfx938）

#### `paged_mqa_logits`

来源：`op_test/test_paged_mqa_logits.py`

分页 MQA logits，支持 dense decode 和 INT8 prefix prefill。计算各 head 的 QK 点积，经 ReLU 后按 weights 加权求和；不包含 softmax 或 value 聚合。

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
    is_prefill: bool = False,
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

Decode 支持组合（`is_prefill=False`，`D=128`，`B>0`，`B*R<=65535`）：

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

Prefix prefill（`is_prefill=True`，gfx936）：

- Q 为 INT8 `[tokens, 1, H, 128]`，KV 为 packed INT8 `[P, S, 1, 132]`；`H=8/16/32/64`，`S=4/8/16/32/64`。
- `weights` 为 FP32 `[tokens, H]`，须已乘入 Q 的量化 scale。KV scale 使用上述每页尾部 FP32 布局。
- `context_lens` 为 INT32 `[tokens]`，表示各 query 可见的 KV 终点，满足 `0 <= context_lens[i] <= max_model_len`，可为零或非单调。
- `block_table` 为 INT32 `[tokens, T]`，所有行必须对应同一 KV 序列且页表内容相同；`T*S >= max_model_len`。
- Q/cache/weights/context_lens 连续，页表行内连续；Q/cache/weights 的地址须 16-byte 对齐。
- 返回 FP32 `[tokens, max_model_len]`，每行 `[0, context_lens[i])` 为有效 logits，其余为 `-inf`。
  该模式始终写入完整输出，不接受 `out`；允许 `tokens=0` 或 `max_model_len=0`。

```python
logits = deepgemm.paged_mqa_logits(
    q, fused_kv_cache, weights, context_lens, block_table,
    max_model_len=32768, clean_logits=True, is_prefill=True,
)
```

单测：`python3 op_test/test_paged_mqa_logits.py`。

#### `page_mqa_logits_sparse_mask`

来源：`op_test/test_paged_mqa_logits.py`

独立 query 行的分页 MQA，返回稀疏 logits 及每 token 一位的 mask。

```python
def page_mqa_logits_sparse_mask(
    q: torch.Tensor,                   # [B, 1, H, 128]
    fused_kv_cache: torch.Tensor,      # BF16 [P, 64, 1, 128] 或 uint8 [P, 64, 1, 132]
    weights: torch.Tensor,             # [B, H] float32
    context_lens: torch.Tensor,        # [B] int32
    block_table: torch.Tensor,         # [B, T] int32
    max_model_len: int,
    *,
    clean_logits: bool = True,
    num_warps: int = 4,
    persistent_ctas: int = 0,
) -> list[torch.Tensor]:
```

- 支持 gfx936/80CU、gfx938/64CU/72CU，`B>0`，`H=8/16/32/64`，page size 固定为 64。
- Q/KV 支持 BF16/BF16，或 BF16、E4M3FN、E4M3FNUZ Q 配合 packed E4M3FN KV。
  KV 的 uint8 cache 每页先存 64×128 个 E4M3FN bytes，再存 64 个 FP32 scale；Q scale 须提前乘入 weights。
- 所有 tensor 位于同一 GPU。Q/cache/weights/context_lens 连续，页表行内连续。
- `max_model_len` 必须等于 `T*64`，`clean_logits=True`、`num_warps=4`。
  `persistent_ctas=0` 自动选择调度规模；显式值支持 1–4096。
- 返回 `[values, mask]`：values 为 FP32 `[B, max_model_len]`，mask 为 INT16 `[B, ceil(max_model_len/16)]`。
  每个 mask 元素的低至高位对应连续 16 个 token；置位表示该位置存有结果，包括非有限值和负零。
- 消费者必须先用 context 限定有效位置，再读取置位的 values；有效范围内未置位表示 `+0`。
  未置位 values 及 context 外的 mask 不保证初始化，不能作为 dense logits 直接消费。

```python
values, mask = deepgemm.page_mqa_logits_sparse_mask(
    q, fused_kv_cache, weights, context_lens, block_table,
    max_model_len=block_table.size(1) * 64,
)
```

#### `page_mqa_logits_sparse_mask_grouped`

来源：`op_test/test_paged_mqa_logits.py`

在 sparse MQA 中复用同一请求的 KV，支持独立行或连续多 query 行分组。

```python
def page_mqa_logits_sparse_mask_grouped(
    q: torch.Tensor,
    fused_kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    max_model_len: int,
    *,
    clean_logits: bool = True,
    num_warps: int = 4,
    persistent_ctas: int = 0,
    group_size: int = 5,
) -> list[torch.Tensor]:
```

shape、dtype、架构和输出契约与 `page_mqa_logits_sparse_mask` 相同，区别如下：

- `group_size=1` 为独立行；3/4/5/6 对应每请求连续的 3/4/5/6 行，`B` 须被 group_size 整除。
- 组内所有行的 block table 内容必须相同，Q、weights 和 context_lens 则各行独立；不同组可使用不同页表。
- cache 允许页间 padding，但页内须连续；页表允许行间 padding。

```python
values, mask = deepgemm.page_mqa_logits_sparse_mask_grouped(
    q, fused_kv_cache, weights, context_lens, block_table,
    max_model_len=block_table.size(1) * 64, group_size=6,
)
```

#### `page_mqa_logits_sparse_mask_grouped_int8`

来源：`op_test/test_paged_mqa_logits.py`

支持 packed INT8 KV 的 grouped sparse MQA，KV 在 kernel 内反量化为 BF16 后计算。

```python
def page_mqa_logits_sparse_mask_grouped_int8(
    q: torch.Tensor,                   # BF16/E4M3FN/E4M3FNUZ [B, 1, H, 128]
    packed_kv_cache: torch.Tensor,     # uint8 [P, 64, 1, 132]，包含 INT8 bytes 和 FP32 scale
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    max_model_len: int,
    *,
    clean_logits: bool = True,
    num_warps: int = 4,
    persistent_ctas: int = 0,
    group_size: int = 5,
) -> list[torch.Tensor]:
```

分组、shape、架构和 values/mask 契约与前述 grouped 接口一致。与 dense INT8 模式不同，
此接口的 KV 容器 dtype 为 uint8，其中前 64×128 bytes 按有符号 INT8 解释；Q 不接受 INT8。

单测：`python3 op_test/test_paged_mqa_logits.py`，直接输出正确性、Graph 和计时结果。

## Non-paged MQA logits（gfx936/gfx938）

`deepgemm.mqa_logits` computes FP32 windowed scores for contiguous, non-paged
Q/K inputs. The implementation is adapted from the current Tensor-scores
BF16/INT8/FP8 kernels. It uses the existing `deepgemm.op` extension.

```python
from deepgemm import mqa_logits

dense = mqa_logits(Q, K, Weights, ks, ke, kv_scale=kv_scale)
compact = mqa_logits(Q, K, Weights, ks, ke,
                     kv_scale=kv_scale, max_seqlen_k=W)
```

The signature preserves the source wrapper's argument order and names:

```python
mqa_logits(Q, K, Weights, ks, ke,
           kv_scale=None, clean_logit=True, D_out=None,
           *, max_seqlen_k=None)
```

### Input and output contract

- `Q` has shape `[M,H,128]`, `K` has shape `[N,128]`, with matching dtype and
  contiguous packed rows. `H` is a power of two in `[1,128]`.
- `Weights` is FP32 `[M,H]`; quantized Q scales are already included in it.
  Its columns are contiguous; supported padded row strides are retained.
- `ks` and `ke` are contiguous device int32 vectors covering M rows. Bounds
  are clamped to `[0,N]` on the device, including empty or reversed windows.
- BF16 runs on gfx936/gfx938 and rejects `kv_scale`. INT8 runs on gfx936/gfx938
  and requires contiguous FP32 per-KV-token scales. FP8 E4M3FN runs on gfx938
  and accepts optional per-KV-token scales.
- Dense output is FP32 `[M,N]`. `D_out` can reuse a compatible larger or
  strided buffer; existing alignment, overlap and span checks apply.
  `clean_logit=True` writes `-inf` outside the window. With `False`, only
  window values are defined; skipped tiles preserve existing contents.
- A positive integer `max_seqlen_k=W` selects compact output. Storage is
  allocated with row stride `align(W,256)` and exposed as `[M,W]`. Column j
  represents global KV column `clamp(ks[m])+j`. `D_out` is rejected and
  `clean_logit` is ignored. Only the valid prefix is defined; tails are not
  cleared. The caller must supply enough capacity for every clamped window.
- Calls use the current PyTorch stream and remain asynchronous. Graph replay
  reads the current device bounds; the host does not copy bounds to choose a kernel.

### Source ownership

```text
deepgemm/mqa_logits.py
    -> deepgemm.op.mqa_logits / mqa_logits_compact
    -> csrc/arch/wrapper/mqa_logits_dispatch.cu
    -> dtype Tensor adapter
    -> resolve / resolve_compact -> launch
    -> dense or compact: make_grid -> select_kernel -> HIP launch
    -> kernel template in kernels/dense/*.hpp or kernels/compact/*.hpp

csrc/include/mqa_logits/
  dispatch.h, bf16.h, int8.h, fp8.h
  common/
    params.hpp, types.hpp, window.hpp, epilogue.hpp
    compact_store.hpp, memory.hpp, output.hpp

csrc/arch/gfx936_gfx938_shared/mqa_logits/
  bf16/       # BF16 dtype root
  int8/       # INT8 dtype root

csrc/arch/gfx938/mqa_logits/  # FP8 dtype root
```

Within each dtype root, the files follow Lightop's `mqa_logits/beta` organization:

```text
mqa_logits_<dtype>_interface.cu
dispatch/
  config.hpp
  auto.hpp
  selectors.hpp
  launch.cu
kernels/
  dense/
    ...       # tiled/SmallKV/SplitHead or M16/M32/M64/grouped/QH
  compact/
    ...       # compact implementations of the corresponding kernel families
utils/
  ...         # ops, or FP8 compute/load/window/arch helpers
              # FP8 also keeps shared small_kv/m64_epilogue and compact_store here
```

`common/types.hpp` contains the original vector types. The gfx938 MLS, DS,
FP8 MMAC and synchronization wrappers remain in FP8's `utils/arch.hpp`.
The other shared headers retain their existing HIP/wave64 assumptions.
FP8's compact store is in `utils/compact_store.hpp`; BF16/INT8 use the common store.

The same file roles apply to BF16, INT8 and FP8:

| File | Responsibility |
| --- | --- |
| `mqa_logits_<dtype>_interface.cu` | Validate tensors, allocate/reuse output, pack parameters and obtain the current stream; `compute_dense_output` and `compute_packed_output` call `launch`. |
| `dispatch/config.hpp` | Configuration/kernel types, grid validation and declarations of `resolve`, `resolve_compact`, `launch` and `launch_compact`. |
| `dispatch/auto.hpp` | Auto rule tables and `mqa_auto_config`; included by the shared launch translation unit. |
| `dispatch/selectors.hpp` | Select concrete kernels in separate `dense` and `compact` namespaces, preserving each mode's template, alignment and cleaning conditions. |
| `dispatch/launch.cu` | Define `resolve`, `resolve_compact`, `launch` and `launch_compact`; instantiate and launch both kernel families. |
| `kernels/dense/*.hpp` | Dense kernel templates. BF16 shares `tiled.hpp` across BM16/BM32/BM64, with separate `small_kv.hpp` and `split_head.hpp`. |
| `utils/*.hpp` | Dtype-specific device helpers shared by dense and compact kernels. |
| `kernels/compact/*.hpp` | Compact kernel templates. |

For FP8, start at
[`mqa_logits_fp8_interface.cu`](../csrc/arch/gfx938/mqa_logits/mqa_logits_fp8_interface.cu),
then read [`dispatch/launch.cu`](../csrc/arch/gfx938/mqa_logits/dispatch/launch.cu),
[`dispatch/auto.hpp`](../csrc/arch/gfx938/mqa_logits/dispatch/auto.hpp) and
[`dispatch/selectors.hpp`](../csrc/arch/gfx938/mqa_logits/dispatch/selectors.hpp).

`resolve_compact` normalizes a copy of the parameters for dense rule selection,
then calls `resolve`. The real output pointer is already assigned when resolving
either mode; the original compact output stride and width are passed to the
kernel. Dtype-specific validation, rule tables and thread-block sizes are retained.

Each dtype has one launch translation unit and one selector header. Kernel
definitions remain in `kernels/dense/` and `kernels/compact/`. The selector's
`dense` and `compact` namespaces keep their host helper names separate; `launch`
and `launch_compact` call the corresponding `select_kernel`. Compact template
arguments are explicit so both kernel overloads can coexist. Identical SmallKV
weighting, FP8 KV-load and QH accumulation helpers are shared through `utils/`; their calculation
bodies are preserved. `config.hpp` and `auto.hpp` remain shared.

The host dispatcher belongs to the wrapper source group, following the current
DeepGEMM build layout. The four BF16/INT8
translation units belong to `gfx936_gfx938_shared`, and the two FP8 units
belong to `gfx938`. Build macros remove calls to unavailable dtype adapters.
Existing W8A16/W4A8-only builds exclude the new source units and bindings.
BF16, INT8 and FP8 inherit the unified `deepgemm.op` 768-VGPR compiler mode
(`-mllvm -support-768-vgprs=true`); there is no MQA-specific 512-VGPR override.
This compiler mode does not force each kernel to allocate 768 registers.

The BF16 adapter and kernel names match Tensor-scores/Lightop:
`deepgemm::mqa::bf16::mqa_logits_bf16`, `tiled`, `small_kv` and `split_head`.
Dense and compact SmallKV include the gfx936 scheduling boundary for
`H=128, TN=64, EvenN=true`. The INT8 and FP8 implementations already match
the 2026-11-10 Tensor-scores source; the existing gfx938 BF16 compact window
load fix is retained.

On gfx938, dense and compact SmallKV also place a compiler scheduling boundary
after query/weight loads for `H=64/128, TN=64, EvenN=true`. This addresses the
768-VGPR scheduling regression while preserving the head accumulation order,
tail path and gfx936 implementation. Both architectures keep the unified 768
build mode; these boundaries do not add a runtime synchronization barrier.

### Checks

```bash
python3 -m pytest -q op_test/test_mqa_logits.py
```

This command requires a freshly built `deepgemm.op` and a supported device.

### Correctness and performance matrix

The same test file also runs a standalone matrix, following Lightop's
`test/mqa_logits/test_mqa_logits.py` quantization and benchmark structure:

```bash
# Check and time the quick matrix on the visible device.
python3 op_test/test_mqa_logits.py

# Run Lightop's 56 M/N/H shapes with INT8, and save per-case results.
python3 op_test/test_mqa_logits.py --suite lightop --dtype int8 --csv mqa_int8.csv

# Check a SmallKV shape in both layouts and all four window patterns.
python3 op_test/test_mqa_logits.py --dtype bf16 --shape 1 4096 128 \
    --output both --window all --no-benchmark

# Measure a caller-supplied dense output. Repeat --shape to select several shapes.
python3 op_test/test_mqa_logits.py --dtype bf16 --shape 17 513 64 \
    --output dense --reuse-output --clean-logit false --timing both
```

The quick matrix includes all supported head counts, M/N tails and H128 SmallKV
cases. `--suite lightop` uses M=(16,32,64,127),
N=(66,4096,8192,16384,32768,65536,131072), H=(8,64). `--shape M N H` overrides
the preset; D is fixed at 128. `--window` selects full, causal, sliding or signed
bounds, with causal as the default; `all` runs each pattern. `--dtype all` skips
FP8 on gfx936 with an explicit message. Requesting `--dtype fp8` there is an error.

Each selected case checks every defined output before timing. INT8 and FP8 use
per-token Q/K scales, with Q scales folded into Weights. The chunked FP32
reference uses the actual stored quantized values and disables TF32; it does not
compare a quantized kernel against the original unquantized inputs. Dense clean
mode checks the `-inf` mask. Dense non-clean mode checks window values; compact
checks only valid prefixes and its padded row stride. The original pytest
regressions remain available independently, including output guards, strides,
empty inputs and Graph replay after device-window changes.

By default, timing uses 10 warmups and 5 rounds of 20 iterations. `--warmup`,
`--rounds` and `--iterations` change these values. `eager_event_us` is the median
GPU-event interval per ordinary API call, including device work and possible
host submission gaps; it is not a synchronized CPU wall-clock measurement.
`graph_us` is the median event interval per captured call during Graph replay.
Graph and eager valid outputs are compared outside timing. Capture uses at most
32 calls and limits the estimated output allocations to 64 MiB unless a single
output already exceeds that size. Dense allocation remains inside the call
unless `--reuse-output` is set; compact always uses library-owned output.

Results include device/Torch/HIP and native-module identity, shape, window,
seed, error metrics, timing samples and medians. Useful TFLOPS counts only
`2 * H * 128 * valid_output_values`, not the actual padded kernel operations.
Inputs remain resident and the test does not flush caches or lock clocks.
Results are printed, with optional CSV output via `--csv`; no results file is
written by default. Compare runs on the same hardware, compiler and settings
when reporting a speedup. The standalone matrix does not automatically compare
two library versions or replace the full pytest regression suite.
