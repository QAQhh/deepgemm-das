## overlap特性

overlap特性是在做grouped_gemm时，向外通知已完成并写回显存的数据，供下游使用的特性。

### 接口说明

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
):
    """
    masked grouped FP8 GEMM，per-channel weight scale。
    """
```

当`overlap`值为`True`时启用overlap特性，已写回的结果通过`signal`传递。
- signal 需要传入全 0 数组，shape = `size_e × ceil_div(size_m, 64)`
- `m_grouped_fp8_gemm_nt_masked`返回值为`batch_m`与`threshold`, `batch_m`等于`64`或`128`
- 当grouped_gemm完成第`e`个专家的第`m`个`batch_m`计算写回时，`signal`的第`e*ceil_div(size_m/batch_m)+m`的值会等于`threshold`，表示数据已准备完成。
- 已支持overlap特性算子：`m_grouped_fp8_gemm_nt_masked`，`m_grouped_w4a8_gemm_nt_masked_hipc`