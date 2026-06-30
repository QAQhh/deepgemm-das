# deepgemm
## 简介
DeepGEMM是一个专为简洁高效的通用矩阵相乘（GEMM）而设计的库。它支持普通和混合专家（MoE）分组场景的FP8/INT8/BF16.

## 安装
环境依赖：
    pytorch2.0以上
    dtk24.04\dtk25.04\dtk26.04 


安装脚本：
    python3 setup.py bdist_wheel

若为 gfx92a 架构：
    PYTORCH_ROCM_ARCH=gfx92a python3 setup.py bdist_wheel

## 算子介绍
### 核心算子

说明：下表列出推荐使用的 Python 对外接口。`deepgemm.op.*` 中保留了部分历史底层接口，主要用于兼容、ASM/HIP 路径对比和内部测试，不作为稳定公开接口承诺。框架侧集成建议优先调用下表中的 wrapper 接口。

INT8/FP8 group GEMM 的权重布局按算子路径区分：masked 历史路径使用 marlin/marlin2 layout；contiguous 和 low-latency 路径推荐使用 W6 packed layout，由 `pack_int8_weight_enk_to_w6_low_latency` 生成。

<table>
    <th>算子接口</th><th>算子介绍</th>
        <tr>
            <td> m_grouped_w4a8_gemm_nt_masked </td><td>input类型int8，权重为int4类型的group_gemm_mask，权重需提前转换为对应marlin/marlin2 layout</td>
        </tr>
        <tr>
            <td> m_grouped_w8a8_gemm_nt_masked </td><td>input类型int8，权重为int8类型的group_gemm_mask，权重需提前转换为对应marlin/marlin2 layout</td>
        </tr>
        <tr>
            <td> m_grouped_bf16_gemm_nt_masked </td><td>input类型bf16，权重为bf16类型的group_gemm_mask，不涉及量化权重重排</td>
        </tr>
        <tr>
            <td> m_grouped_fp8_gemm_nt_masked </td><td>input类型fp8，权重为fp8类型的group_gemm_mask，权重需提前转换为对应marlin layout，仅支持ARCH>=GFX938</td>
        </tr>
        <tr>
            <td> m_grouped_w8a8_gemm_nt_masked_ll </td><td>low-latency masked W8A8接口，input类型int8，权重为int8类型，推荐使用W6 packed layout，由pack_int8_weight_enk_to_w6_low_latency生成</td>
        </tr>
        <tr>
            <td> m_grouped_fp8_gemm_nt_masked_ll </td><td>low-latency masked FP8接口，input类型fp8，权重为fp8类型，推荐使用W6 packed layout，由pack_int8_weight_enk_to_w6_low_latency生成，仅支持low-latency kernel配置覆盖的N/K shape</td>
        </tr>
        <tr>
            <td> m_grouped_fp8_gemm_nt_masked_ll_tensor_wise </td><td>low-latency masked FP8 tensor-wise scale接口，权重使用W6 packed layout，由pack_int8_weight_enk_to_w6_low_latency生成</td>
        </tr>
        <tr>
            <td> m_grouped_i8_gemm_nt_contiguous </td><td>input类型int8，权重为int8类型的group_gemm_contiguous，推荐使用W6 packed layout，由pack_int8_weight_enk_to_w6_low_latency生成</td>
        </tr>
        <tr>
            <td> m_grouped_i8_gemm_nt_contiguous_nopad </td><td>input类型int8，权重为int8类型的group_gemm_contiguous，nopad不对input进行填充；该接口属于兼容/特殊路径，weight需按底层op要求进行额外permute或重排</td>
        </tr>
        <tr>
            <td> m_grouped_bf16_gemm_nt_contiguous </td><td>input类型bf16，权重为bf16类型的group_gemm_contiguous，不涉及量化权重重排</td>
        </tr>
        <tr>
            <td> m_grouped_fp8_gemm_nt_contiguous </td><td>input类型fp8，权重为fp8类型的group_gemm_contiguous，推荐使用W6 packed layout，由pack_int8_weight_enk_to_w6_low_latency生成，仅支持ARCH>=GFX938</td>
        </tr>
        <tr>
            <td> mqa_logits </td><td>在不使用KV分页的情况下，为单个序列计算MQA logits</td>
        </tr>
        <tr>
            <td> paged_mqa_logits </td><td>使用分页键值缓存计算MQA logits</td>
        </tr>
        <tr>
            <td> get_paged_mqa_logits_metadata </td><td>为分页MQA logit构建调度元数据</td>
        </tr>
        <tr>
            <td> fp8_gemm_nt </td> <td> fp8 gemm nt布局， 参数(list[Tenosr(a), Tenosr(ascale)], list[Tenosr(b), Tenosr(bscale)], out)</td>
        </tr>
</table>

历史底层接口说明：`deepgemm.op.*` 下部分旧接口仍保留，例如旧的contiguous ASM对比路径。这些接口可能使用不同的权重layout，例如marlin layout，主要服务于历史兼容和测试验证；不建议框架侧直接依赖。

## 差异
与官方DeepGemm仓库中的相比：

1.增加int8类型支持

2.input与weight均使用perChannel量化

3.INT8/FP8的group类gemm权重layout按路径区分：masked历史路径使用marlin/marlin2 layout，contiguous和low-latency路径推荐使用W6 packed layout

4.contiguous接口input按照256的倍数对齐

5.k_group_contiguous kernel暂不支持

## 调试

### 算子size打印

调试算子调用链路时，可以通过环境变量开启size打印。该功能默认关闭，关闭时不影响正常性能路径。

开启方式：
    DEEPGEMM_PRINT_OP_SIZE=1 python3 your_script.py

例如：
    DEEPGEMM_PRINT_OP_SIZE=1 python3 op_test/test_deepgemm_contiguous_w8a8_fp8.py

可选过滤指定算子：
    DEEPGEMM_PRINT_OP_SIZE=1 DEEPGEMM_PRINT_OP_SIZE_FILTER=w8a8 python3 your_script.py

masked场景如需打印masked_m的sum/min/max：
    DEEPGEMM_PRINT_OP_SIZE=1 DEEPGEMM_PRINT_OP_SIZE_STATS=1 python3 your_script.py

注意：DEEPGEMM_PRINT_OP_SIZE_STATS=1会触发GPU同步，只建议调试时使用，性能测试时请关闭。

详细说明见：
    docs/算子Size打印使用说明.md

