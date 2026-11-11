# Non-paged MQA logits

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

## Input and output contract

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

## Source ownership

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

## Checks

```bash
python3 tools/check_mqa_logits_build.py
python3 -m pytest -q op_test/test_mqa_logits_api.py \
    op_test/test_mqa_logits_build.py
python3 -m pytest -q op_test/test_mqa_logits.py
```

The first two commands check source ownership, registration and wrapper behavior
without requiring a GPU.
The last command requires a freshly built `deepgemm.op` and a supported device.

## Correctness and performance matrix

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
