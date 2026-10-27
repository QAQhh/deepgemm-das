# megamoe

HCU gfx938 MegaMoE (FP8 W8A8) 实现，基于 NVIDIA SM90 MegaMoE 流程移植，使用 V1 channel-wise GEMM / MFMA 和 DeepEP low-latency dispatch/combine。

## 目录结构

MegaMoE 已合入 DeepGEMM 主包（参照 NV `deep_gemm.mega` 布局），编译安装
`deepgemm` 时会连带构建 `deepgemm.mega` 子模块：

```
DeepGEMM/
├── csrc/megamoe/
│   ├── mega_moe.cu                  # PyTorch C++ 扩展入口，host 端 launch
│   └── kernels/
│       ├── params.h                 # 运行时参数、常量、debug 宏定义
│       ├── mega_moe_kernel_unified.cuh  # 统一 LL/HT 融合 kernel 主体
│       ├── mega_moe_preprocess.cuh  # bf16->FP8/INT8 量化 + topk 拷贝 kernel
│       ├── scheduler.cuh            # expert 级 token 调度器
│       ├── workspace.cuh            # workspace 内存布局
│       ├── buffer_layout.cuh        # sym_buffer / pool 布局
│       ├── comm.cuh                 # HIP IPC rank barrier、grid sync
│       ├── gemm_device.cuh          # LL GEMM 设备函数
│       ├── gemm_device_ht.cuh       # HT GEMM 设备函数
│       └── activation_device.cuh    # SiLU + per-token quant
├── deepgemm/mega/
│   ├── __init__.py                  # 对外导出 API
│   └── mega_moe.py                  # Python API：SymmBuffer、权重 permute、fp8_mega_moe
├── megamoe/
│   └── README.md                    # 本文档（历史：megamoe 独立子项目）
├── op_test/
│   ├── test_mega_moe_fp8.py         # 端到端正确性 + 性能测试（主测试脚本）
│   ├── test_mega_moe_int8.py        # INT8 W8A8 测试（需 DG_MEGA_BUILD_INT8=1 编译）
│   ├── test_small.py                # 小规模 all-1s 正确性测试
│   ├── stress_imbalance_5h.sh       # 5h 极端不均衡 token 压测
│   ├── stress_balanced_5h.sh        # 5h 均衡 token 压测（2048/16384 为主）
│   ├── interfere_spin_rotate.sh     # GPU 干扰程序（压测脚本内部启动）
│   ├── spin_occupier.hip            # 干扰 kernel 源（首次运行自动编译）
│   └── low_latency_moe.py           # 参考路径（DeepEP dispatch + grouped GEMM + combine）
└── setup.py                         # 主包构建脚本（含 deepgemm.mega._C 扩展）
```

## 1. 编译及安装

### 环境要求

- HCU gfx938 GPU（如 BW1101）
- DTK / ROCm 工具链（`/opt/dtk` 或 `/opt/rocm`）
- PyTorch with HIP backend
- `aicc` 编译器（优先）或 `hipcc`
- `ninja` 构建工具

### Release 编译（默认，无 debug 打印）

MegaMoE 随主包一起构建，生成扩展 `deepgemm.mega._C`：

**方式一：生成 whl 包安装（推荐）**

```bash
cd DeepGEMM   # 仓库根目录
GPU_ARCHS=gfx938 python setup.py bdist_wheel
pip install dist/deepgemm-*.whl
```

**方式二：原地编译**

```bash
cd DeepGEMM   # 仓库根目录
GPU_ARCHS=gfx938 python setup.py build_ext --inplace
```

常用构建裁剪（缩短编译时间，二选一或组合）：

```bash
# 只编 FP8 split HT+LL（跳过 INT8 实例，推荐日常测试用）
DG_MEGA_SKIP_INT8=1 python3 setup.py bdist_wheel
```

> **注意**：切换 `DG_MEGA_*` 编译标志重编前须删除旧的编译对象
> `build/temp.linux-*/csrc/megamoe/mega_moe.o`，否则 ninja 检测不到
> 标志变化会直接复用旧对象。重编前建议先重启容器/清掉残留的
> `setup.py`/`ninja` 进程，避免并发构建踩同一产物。

编译完成后：
- `deepgemm/mega/_C.cpython-*.so` 会生成在 `deepgemm/mega/` 目录下
  （供 `PYTHONPATH=<repo根>` 直接加载）
- `pip install .` / `bdist_wheel` 安装时 `deepgemm.mega` 一并安装
- **安装 whl 后测试脚本无需再设 PYTHONPATH**

### Debug 编译（带 device-side printf 诊断）

```bash
cd DeepGEMM
GPU_ARCHS=gfx938 DG_MEGAMOE_DBUG=1 DG_DBUG_LEVEL=2 python setup.py build_ext --inplace
```

Debug 宏说明：

| 环境变量 | 值 | 说明 |
|----------|-----|------|
| `DG_MEGAMOE_DBUG` | `1` | 编译时启用 debug 宏，生成 `printf` 调用 |
| `DG_DBUG_LEVEL` | `1` | TRACE 级别：仅打印各阶段数值 trace |
| `DG_DBUG_LEVEL` | `2` | 全量 debug：调度信息、barrier、所有元数据（默认） |

> **注意**：`DG_MEGAMOE_DBUG=0` 或不设置时，所有 `DG_DBUG_PRINTF`、`DG_TRACE_PRINTF` 及相关 `if` 分支编译为 `((void)0)`，release 库中无任何多余分支开销。

### 常用编译选项

| 环境变量 | 说明 | 默认值 |
|----------|------|--------|
| `GPU_ARCHS` | 目标 GPU 架构 | 自动检测或 `gfx938` |
| `MAX_JOBS` | ninja 并行编译数 | 自动 |
| `ROCM_HOME` / `ROCM_PATH` | DTK/ROCm 安装路径 | `/opt/dtk` 或 `/opt/rocm` |
| `AICC` | 指定 aicc 编译器路径 | 自动查找 |
| `DG_MEGA_BUILD_INT8` | `=1` 编译 INT8 实例 | `0`（默认跳过） |
| `DG_MEGA_SKIP_INT8` | `=1` 强制跳过 INT8 | 默认已跳过 |
| `DG_MEGA_BUILD_LL=0` / `DG_MEGA_SKIP_LL=1` | 跳过 low-latency kernel | 编译 |
| `DG_MEGA_BUILD_HT=0` / `DG_MEGA_SKIP_HT=1` | 跳过 high-throughput kernel | 编译 |
| `DG_MEGA_PROF` / `DG_MEGA_PROF_BUILD` | `=1` per-block 阶段耗时 profiling | `0` |
| `DG_MEGA_HANG_PRINT` | `=1` hang 现场 kernel 内打印诊断 | `0` |

### 验证安装

```bash
python -c "import deepgemm.mega; print('OK')"
```

## 2. 测试脚本运行说明

### test_mega_moe_fp8.py

端到端正确性 + 性能测试。对比 **DeepEP 参考路径**（dispatch → grouped GEMM → SiLU+quant → grouped GEMM → combine）与 **融合 kernel 路径**（`fp8_mega_moe`）的输出精度和耗时。

#### 运行方式

```bash
# pip 安装 whl 后（推荐）：无需 PYTHONPATH，任意目录可跑
cd DeepGEMM   # 仓库根目录
HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 op_test/test_mega_moe_fp8.py <num_ranks> <local_tokens>

# 未安装、用仓库内 inplace .so 时：PYTHONPATH 指向仓库根目录
HIP_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=. python3 op_test/test_mega_moe_fp8.py <num_ranks> <local_tokens>
```

#### 命令行参数

| 参数 | 位置 | 类型 | 默认值 | 说明 |
|------|------|------|--------|------|
| `num_ranks` | argv[1] | int | `4` | 使用的 GPU 数量（即 rank 数） |
| `local_tokens` | argv[2] | int | `512` | 每个 rank 的均衡 token 数；`DG_TOKEN_COUNTS` 设置后仅作上限校验 |
| `--print-recv-counts` | argv[3:] | flag | - | 打印各 rank 收到的 token 分布 |

> mode 自动选择：`local_tokens`（或其上界）较小走 LL（low-latency）路径，
> 较大走 HT（high-throughput）路径；分界由 kernel 内 `expected_tokens`
> 决定。

#### 环境变量

| 环境变量 | 说明 | 示例/默认值 |
|----------|------|------|
| `HIP_VISIBLE_DEVICES` | 指定可见 GPU | `0,1,2,3,4,5,6,7` |
| `DG_TOKEN_COUNTS` | 每 rank token 数（逗号分隔 8 个，测不均衡配置） | `"2048,1,1,1,1,1,1,1"` |
| `MASTER_PORT` | 分布式通信端口（多轮测试需错开） | `29500` |
| `BENCH_WARMUP` / `BENCH_ITERS` | warmup / 计时迭代轮数 | `2` / `20` |
| `BENCH_ITER_BARRIER` | `=1`（默认）每轮迭代前 `dist.barrier()`；`=0` 撤销同步压测更真实 | `1` |
| `DG_HANG_WATCHDOG_S` | 看门狗周期（秒）：定期 dump python 栈 + hang_record/workspace 快照 | 不开启 |
| `DG_WATCHDOG_DIR` | 看门狗快照输出目录 | 自动创建 |
| `ROCSHMEM_HEAP_SIZE` | DeepEP symmetric heap 大小（大 token 需调大） | `7000000000` |
| `ROCSHMEM_GDR_DISABLE_XDP` | 关闭 XDP（稳定性） | `1` |
| `DG_DBUG_LEVEL` | debug 库运行时打印级别（需 debug 编译） | `1` 或 `2` |
| `GPU_ARCHS` | GPU 架构（编译时用） | `gfx938` |

#### 测试配置（硬编码在 `test_low_latency_ep` 函数中）

| 参数 | 值 | 说明 |
|------|-----|------|
| `local_experts` | 48 | 每个 rank 的 expert 数 |
| `hidden_size` | 7168 | 隐藏层维度 |
| `intermediate_size` | 3072 | 中间层维度 |
| `top_k` | 6 | 每个 token 选 top-6 expert |
| `num_experts` | `num_ranks * 48` | 全局 expert 总数 |
| `tokens` | `num_ranks * local_tokens` | 全局 token 总数 |
| `test_async` | `True` | 使用异步模式 |

#### 运行示例

```bash
# 8 卡均衡 2048 token（HT 路径）
HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 op_test/test_mega_moe_fp8.py 8 2048

# 8 卡不均衡：rank0 2048、其余 1 token
DG_TOKEN_COUNTS="2048,1,1,1,1,1,1,1" \
  python3 op_test/test_mega_moe_fp8.py 8 2048

# 8 卡 + 看门狗（hang 现场快照到 ./wd_out）
DG_HANG_WATCHDOG_S=60 DG_WATCHDOG_DIR=./wd_out \
  python3 op_test/test_mega_moe_fp8.py 8 16384

# 4 卡 + debug 打印（需 debug 编译）
HIP_VISIBLE_DEVICES=0,1,2,3 DG_DBUG_LEVEL=2 python3 op_test/test_mega_moe_fp8.py 4
```

#### 输出说明

每个 rank 输出以下信息：

1. **参考路径耗时**：`DeepEP + GEMM + SILU + GEMM ref total (including GPU execution): Xms`
2. **融合 kernel 耗时**：`fused_mega_moe total (including GPU execution): Xms`
3. **精度对比**：
   - `abs_diff: max=X mean=X median=X` — 绝对误差统计
   - `Per-row max abs_diff: max=X mean=X` — 逐行最大绝对误差
   - `ratio (fus/ref where |ref|>1e-3): min=X max=X mean=X` — 比值统计
   - `Worst row N` — 误差最大行的前 16 个元素对比
4. **PASS/FAIL**：`ep_per_rank rank N async mode True PASS` 或 `FAIL`

通过标准：`torch.allclose(combine_ref, combined_x, atol=1e-1, rtol=2e-1)`

### test_small.py

小规模 all-1s 正确性测试，用于快速验证 kernel 逻辑。

```bash
HIP_VISIBLE_DEVICES=0,1 python3 op_test/test_small.py 2
```

| 参数 | 位置 | 说明 |
|------|------|------|
| `num_ranks` | argv[1] | GPU 数量，默认 1 |

测试配置：`local_tokens=16, local_experts=8, hidden_size=7168, intermediate_size=3072, top_k=6`

## 3. 压测（hang 复现 / 长时间稳定性）

压测脚本循环跑 `test_mega_moe_fp8.py`，每轮同时启动 GPU 干扰程序
（`spin_occupier` 在 8 卡间轮转，占 15s/闲 15s，block 数 30→72 递增，
放大跨 rank launch 偏斜），并开启看门狗抓取 hang 现场。

```bash
# 极端不均衡 token 压测（单 rank 大 token、其余 rank 1 token）
bash op_test/stress_imbalance_5h.sh [hours=5] [log_root]

# 均衡 token 压测（均衡 2048 / 均衡 16384 为主，穿插 3 个含 2048/16384 的不均衡配置）
bash op_test/stress_balanced_5h.sh [hours=5] [log_root]
```

### 压测环境变量（脚本已设默认值，可覆盖）

| 环境变量 | 默认值 | 说明 |
|----------|--------|------|
| `HIP_VISIBLE_DEVICES` | `0,1,2,3,4,5,6,7` | 8 卡 |
| `DG_HANG_WATCHDOG_S` | `60` | 看门狗快照周期 |
| `BENCH_ITER_BARRIER` | `0` | 关闭迭代前 barrier（更接近真实并发） |
| `ROCSHMEM_GDR_DISABLE_XDP` | `1` | 关闭 XDP |
| `ROCSHMEM_HEAP_SIZE` | `7000000000` | symmetric heap |

### 超时与判定

| 条件 | 判定 |
|------|------|
| `timeout` 杀掉（cfg 最大 token ≥8192 → 900s，否则 400s） | `REPRO-HANG` |
| rc=0 且 8 个 rank 全部 `PASS` | `PASS` |
| 其他（含 rc=137 被外部 kill） | `BAD`，自动重试 1 次 |

### 输出结构

```
megamoe/log/stress_*/<session_id>/
├── hangs.txt                  # 每次 run 的 verdict/rc/耗时/cfg 汇总
├── interfere/                 # 干扰程序日志
└── t<轮>_p<位置>_<cfg>_try<N>/
    ├── run.log                # 该次测试完整输出
    ├── result.txt             # verdict 摘要
    └── wd/                    # 看门狗快照（hang_record + workspace + python 栈）
```

> 目录名含轮次 `i` + 轮内位置 `p` + 重试次数 `try`，同配置在同轮内
> 多次出现也不会覆盖日志。脚本退出（含 Ctrl-C）会自动清理
> `spin_occupier`/`test_mega_moe_fp8`/`spawn_main` 残留进程。

### 手动干扰（独立使用）

```bash
bash op_test/interfere_spin_rotate.sh [log_dir]   # 首次自动 hipcc 编译 spin_occupier
pkill -f interfere_spin_rotate; pkill -9 -f spin_occupier   # 停止
```

> 被杀的 host 进程可能在 GPU 上残留几秒 spinning kernel，复用前用
> `hy-smi` 确认 HCU% 归 0。
