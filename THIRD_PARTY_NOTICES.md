# Third-Party Notices

## Non-paged MQA from Tensor-scores / Lightop

The non-paged BF16, INT8 and FP8 MQA implementations were imported from the
local `tensor_scores/csrc/tensor_ops/backends/` snapshot on 2026-11-09.
The imported files carry Apache-2.0 SPDX identifiers; their existing copyright
and license notices are retained. The supplied license text is included in
[LICENSES/Apache-2.0](LICENSES/Apache-2.0).

Destination paths:

- `csrc/arch/gfx936_gfx938_shared/mqa_logits/bf16/`
- `csrc/arch/gfx936_gfx938_shared/mqa_logits/int8/`
- `csrc/arch/gfx938/mqa_logits/`
- `csrc/include/mqa_logits/`
- `csrc/arch/wrapper/mqa_logits_dispatch.cu`

The integration adapts filenames, includes, namespaces, public bindings and
build registration. It separates common vector types from the gfx938
instruction helpers and retains independent dense/compact implementations.
These are adapted sources, not a claim of byte-identical upstream files.
The import snapshot and path mapping are recorded in
`op_test/data/mqa_logits/import_manifest.json`.

The 2026-11-10 synchronization restores BF16 function identifiers and ports
the gfx936 SmallKV scheduling boundary from Tensor-scores. It retains the
local gfx938 BF16 compact window-load fix. INT8 and FP8 computation and dispatch
match the source implementations; diagnostics and comments use DeepGEMM's
current MQA and compact terminology. The snapshot source/target hashes and these
intentional adaptations are recorded in `op_test/data/mqa_logits/sync_20261110.json`;
the original import hashes remain historical provenance. Target paths in both
manifests follow the current layout; the recorded hashes describe the original
snapshots. All three dtypes now
inherit DeepGEMM's unified 768-VGPR compiler mode.

The 2026-11-11 directory organization follows Lightop's `mqa_logits/beta`:
each dtype has its Tensor interface, `dispatch/`, `kernels/` and `utils/`, with
parallel `kernels/dense/` and `kernels/compact/` directories. Each dtype uses one
`dispatch/launch.cu` and one `dispatch/selectors.hpp` for both modes. Host selector
names are separated by mode; duplicate weighting, KV-load and QH helpers are shared
through `utils/`, and compact template arguments are explicit. Architecture
ownership, public declarations and kernel calculation bodies are retained.

The gfx938 validation additionally adds a compiler scheduling boundary after
query/weight loads in BF16 dense and compact SmallKV for
`H=64/128, TN=64, EvenN=true`. This local adaptation preserves the accumulation
order and tail path, and does not change the gfx936 scheduling boundary.

The imported Python wrapper is adapted to the DeepGEMM package.
The standalone Tensor-scores extension
builder and its binding translation unit are not used by this integration.

The standalone correctness/performance runner in `op_test/test_mqa_logits.py`
also adapts the quantization, reference comparison and benchmark matrix from
Lightop's `test/mqa_logits/test_mqa_logits.py`. It calls the DeepGEMM public API
and has no runtime dependency on Lightop.
