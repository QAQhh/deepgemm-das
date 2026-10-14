"""Unified paged_mqa_logits decode/prefill matrices and Graph/API checks.

Run all tests:
    python3 op_test/test_paged_mqa_logits.py

Run one dtype from Python:
    test_paged_mqa_logits("int8")
    test_paged_mqa_logits("fp8", benchmark=False)

Correctness and timing use the same cases, clean modes and backend/output variants.

Run all correctness checks without timing:
    python3 op_test/test_paged_mqa_logits.py --no-benchmark

Results are printed to stdout. No result files are created.
"""

import argparse
import os
import statistics
from functools import partial
from unittest.mock import patch

import torch

from deepgemm import op, paged_mqa_logits


D = 128
SEED = 20260914
STANDARD_BATCHES = (1, 4, 8, 16, 32, 64)
STANDARD_NEXT_N = (1, 2, 4)
STANDARD_HEADS = (16, 32, 64)
STANDARD_AVG_KV = (4096, 72000)
STANDARD_BLOCK_KV = 64
STANDARD_MAX_LEN = 111000


def _arch():
    if not torch.cuda.is_available():
        raise RuntimeError("paged_mqa_logits tests require a gfx936/gfx938 GPU")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if arch not in ("gfx936", "gfx938"):
        raise RuntimeError(f"unsupported GPU architecture: {arch}")
    return arch


def _ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def _context_lengths(batch, next_n, heads, average):
    """Keep the historical deterministic length rule shared by both matrices."""
    if batch == 1:
        return (average,)
    generator = torch.Generator().manual_seed(SEED + batch + next_n + heads + average)
    return tuple(torch.randint(int(0.9 * average), int(1.1 * average),
                               (batch,), generator=generator).tolist())


def _pack_quantized_cache(kv, scale, storage_dtype):
    pages, block_kv, _, dim = kv.shape
    packed = torch.empty((pages, block_kv * (dim + 4)), device=kv.device, dtype=storage_dtype)
    packed[:, :block_kv * dim] = kv.reshape(pages, block_kv * dim).view(storage_dtype)
    packed[:, block_kv * dim:] = scale.contiguous().reshape(pages, block_kv).view(storage_dtype)
    return packed.view(pages, block_kv, 1, dim + 4)


def kv_cache_cast_to_fp8(kv):
    """BF16 randn -> E4M3FN + per-token FP32 amax/448 quantization."""
    amax = kv.abs().float().amax(dim=3, keepdim=True).clamp(1e-4)
    scale = amax / 448.0
    quantized = (kv * (1.0 / scale)).to(torch.float8_e4m3fn)
    return _pack_quantized_cache(quantized, scale, torch.uint8)


def pack_int8_fused_cache(kv, scale):
    return _pack_quantized_cache(kv, scale, torch.int8)


def _make_inputs(mode, next_n, heads, block_kv, lengths, shared_pages=False, contiguous_pages=False,
                 *, table_max_model_len=None, data_pattern="random"):
    assert data_pattern in ("random", "fp8_subnormal")
    assert data_pattern == "random" or mode == "fp8"
    batch = len(lengths)
    generator = torch.Generator(device="cuda").manual_seed(SEED)
    page_counts = [_ceil_div(length, block_kv) for length in lengths]
    pages = (max(page_counts) if shared_pages else sum(page_counts)) + 11
    permutation = (torch.arange(pages, device="cuda", dtype=torch.int32) if contiguous_pages else
                   torch.randperm(pages, generator=generator, device="cuda", dtype=torch.int32))
    # Frameworks retain a model-capacity page table across graph replays, even
    # when only a short prefix is populated. Physical KV pages remain demand-sized.
    table_pages = (max(page_counts) if table_max_model_len is None else
                   _ceil_div(table_max_model_len, block_kv))
    assert table_pages >= max(page_counts), "page table cannot hold the active contexts"
    table = torch.zeros((batch, table_pages), device="cuda", dtype=torch.int32)
    offset = 0
    for row, count in enumerate(page_counts):
        table[row, :count] = permutation[:count] if shared_pages else permutation[offset:offset + count]
        if not shared_pages:
            offset += count

    if mode == "int8":
        q = torch.randint(-127, 128, (batch, next_n, heads, D),
                          generator=generator, device="cuda", dtype=torch.int8)
        kv = torch.randint(-127, 128, (pages, block_kv, 1, D),
                           generator=generator, device="cuda", dtype=torch.int8)
        scale = torch.rand((pages, block_kv), generator=generator,
                           device="cuda", dtype=torch.float32) * 0.09 + 0.01
        cache = pack_int8_fused_cache(kv, scale)
    elif data_pattern == "fp8_subnormal":
        # Preserve scale=amax/448=1 while isolating signed subnormal contributions.
        q_float = torch.ones((batch, next_n, heads, D), device="cuda")
        q_float[:, 1::2].neg_()
        q_float[..., 0] = 0
        q = q_float.to(torch.float8_e4m3fn)
        tokens = torch.arange(block_kv, device="cuda")
        codes = ((tokens % 8) | ((tokens // 8 % 2) << 7)).to(torch.uint8)
        kv = codes[None, :, None, None].expand(pages, block_kv, 1, D).clone()
        kv[..., 0] = 0x7e  # E4M3FN 448; Q's matching coordinate is zero.
        scale = torch.ones((pages, block_kv), device="cuda", dtype=torch.float32)
        cache = _pack_quantized_cache(kv, scale, torch.uint8)
    elif mode == "fp16":
        q = torch.randn((batch, next_n, heads, D), generator=generator, device="cuda", dtype=torch.float16)
        cache = torch.randn((pages, block_kv, 1, D), generator=generator, device="cuda", dtype=torch.float16)
    else:
        q_bf16 = torch.randn((batch, next_n, heads, D), generator=generator,
                             device="cuda", dtype=torch.bfloat16)
        q = (q_bf16.to(torch.float8_e4m3fn) if mode == "fp8" else
             q_bf16.to(torch.float8_e5m2) if mode == "e5m2" else q_bf16)
        kv = torch.randn((pages, block_kv, 1, D), generator=generator,
                         device="cuda", dtype=torch.bfloat16)
        cache = kv if mode == "bf16" else kv_cache_cast_to_fp8(kv)

    weights = torch.randn((batch * next_n, heads), generator=generator, device="cuda", dtype=torch.float32)
    context = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    return q, cache, weights, context, table


def ref_paged_mqa_logits(q, cache, weights, context, table, max_model_len):
    """Reference uses the actual stored Q/KV bytes and scales, not pre-quantized tensors."""
    batch, next_n, _, dim = q.shape
    pages, block_kv = cache.shape[:2]
    scale = None
    if cache.dtype in (torch.uint8, torch.int8):
        raw = cache.view(pages, -1)
        kv_bytes = raw[:, :block_kv * dim]
        kv_dtype = torch.float8_e4m3fn if cache.dtype == torch.uint8 else torch.int8
        kv = kv_bytes.contiguous().view(kv_dtype).reshape(pages, block_kv, dim).float()
        scale = raw[:, block_kv * dim:].contiguous().view(torch.float32)
    else:
        kv = cache[:, :, 0, :].float()
    output = torch.full((batch * next_n, max_model_len), -float("inf"), device=q.device, dtype=torch.float32)
    valid = torch.zeros_like(output, dtype=torch.bool)
    for batch_index, length in enumerate(context.cpu().tolist()):
        ids = table[batch_index, :_ceil_div(length, block_kv)].long()
        keys = kv[ids].reshape(-1, dim)[:length]
        if scale is not None:
            keys = keys * scale[ids].reshape(-1)[:length, None]
        scores = torch.einsum("rhd,td->rht", q[batch_index].float(), keys)
        row_weights = weights[batch_index * next_n:(batch_index + 1) * next_n, :, None]
        scores = (scores.relu() * row_weights).sum(1)
        for query in range(next_n):
            end = max(0, min(max_model_len, length - next_n + query + 1))
            row = batch_index * next_n + query
            output[row, :end] = scores[query, :end]
            valid[row, :end] = True
    return output, valid


def _check_output(actual, reference, valid, *, clean_logits=True, context=None):
    assert actual.shape == reference.shape and actual.dtype == torch.float32
    if not clean_logits:
        assert context is not None
        next_n = actual.size(0) // context.numel()
        ignored = torch.arange(actual.size(1), device=actual.device)[None, :] >= context.repeat_interleave(next_n)[:, None]
        # Mask both tensors with the same value; causal positions inside context
        # remain observable and must still be -inf.
        actual = actual.masked_fill(ignored, 0)
        reference = reference.masked_fill(ignored, 0)
    assert torch.isfinite(actual[valid]).all(), "non-finite valid logits"
    assert torch.equal(actual[~valid], reference[~valid]), "causal mask or required tail differs"
    error = actual[valid] - reference[valid]
    relative_l2 = (error.double().norm() / reference[valid].double().norm().clamp_min(1e-30)).item()
    assert relative_l2 <= 2e-5, f"relative_l2={relative_l2}, limit=2e-5"
    return relative_l2, error.abs().max().item() if error.numel() else 0.0

def _print_inputs(label, inputs, max_model_len, clean_logits=True):
    q, cache, weights, context, table = inputs
    lengths = context.cpu().tolist()
    print(f"{label}: Q={tuple(q.shape)} {q.dtype}, KV={tuple(cache.shape)} {cache.dtype}, "
          f"weights={tuple(weights.shape)}, context={tuple(context.shape)}, table={tuple(table.shape)}, "
          f"max_model_len={max_model_len}, ctx(min/mean/max)="
          f"{min(lengths)}/{statistics.mean(lengths):.1f}/{max(lengths)}, seed={SEED}, clean_logits={clean_logits}, "
          f"context_lens={lengths}",
          flush=True)
    if any(not tensor.is_contiguous() for tensor in inputs):
        print("  strides:", [tuple(tensor.stride()) for tensor in inputs], flush=True)


def _bench(calls):
    # Full API calls, including output allocation, conversions and clean_logits.
    for call in calls.values():
        for _ in range(10):
            call()
    torch.cuda.synchronize()
    samples = {name: [] for name in calls}
    names = tuple(calls)
    for sample in range(5):
        for name in (names if sample % 2 == 0 else names[::-1]):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(20):
                calls[name]()
            end.record()
            torch.cuda.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000.0 / 20)
    return samples


def _backends(case):
    if case["kernel_id"] != -1:
        return ("opus",)
    mode, r, h, block = (case[key] for key in ("mode", "next_n", "heads", "block_kv"))
    native = block in (4, 8, 16, 32, 64) and (mode not in ("fp8", "mixed") or r in (1, 2))
    opus = mode == "fp8" and block in (1, 64) and h in (32, 64) and r in (1, 2, 4) and not case["strided"]
    return ("auto",) + (("native",) if native else ()) + (("opus",) if opus else ())


def _test_decode_case(case, *, benchmark):
    mode, r, h, block, lengths, width, clean = (case[key] for key in
        ("mode", "next_n", "heads", "block_kv", "context_lengths", "max_model_len", "clean_logits"))
    inputs = _make_inputs(mode, r, h, block, lengths, case["shared_pages"], case["contiguous_pages"],
                          table_max_model_len=width, data_pattern=case.get("data_pattern", "random"))
    if case["strided"]:
        q, cache, weights, context, table = inputs
        padded_cache = torch.empty((cache.size(0), cache.size(1) * cache.size(3) + 8), device=q.device, dtype=cache.dtype)
        strided_cache = padded_cache[:, :cache.size(1) * cache.size(3)].view_as(cache)
        strided_cache.copy_(cache)
        padded_table = torch.empty((table.size(0), table.size(1) + 3), device=q.device, dtype=table.dtype)
        strided_table = padded_table[:, :table.size(1)]
        strided_table.copy_(table)
        inputs = q, strided_cache, weights, context, strided_table
    _print_inputs(f"matrix {case['case']} data_pattern={case.get('data_pattern', 'random')} shared_pages={case['shared_pages']} "
                  f"contiguous_pages={case['contiguous_pages']} kernel_id={case['kernel_id']}", inputs, width, clean)
    backends = _backends(case)
    if backends == ("auto",):
        _expect_error(partial(paged_mqa_logits, *inputs, width, clean_logits=clean),
                      "neither backend supports these tensor metadata")
        print("  UNSUPPORTED | API rejection verified", flush=True)
        return
    reference, valid = ref_paged_mqa_logits(*inputs, width)
    in_context = torch.arange(width, device=inputs[0].device)[None, :] < inputs[3].repeat_interleave(r)[:, None]
    def comparable(output):
        return (output if clean else output[in_context]).contiguous().view(torch.int32)
    native = "native" in backends
    opus = "opus" in backends
    small_single = len(lengths) == 1 and (r == 1 or inputs[1].size(0) * block <= width // 2)
    default = "opus" if opus and (not native or _arch() == "gfx938" or small_single) else "native"
    with patch.dict(os.environ, {"DEEPGEMM_PAGED_MQA_LOGITS_BACKEND": ""}):
        expected = op.paged_mqa_logits(*inputs, width, clean_logits=clean,
                                      implementation=default, kernel_id=case["kernel_id"])
    q, cache, weights, context, table = inputs
    input_bytes = (q.numel() * q.element_size() + weights.numel() * 4 + context.numel() * 4 +
                   sum(_ceil_div(length, block) for length in lengths) * 4 +
                   sum(lengths) * (D + 4 if cache.dtype in (torch.uint8, torch.int8) else D * cache.element_size()))
    logical_bytes = input_bytes + (len(lengths) * r * width if clean else sum(lengths) * r) * 4
    effective_bytes = input_bytes + valid.sum().item() * 4
    for backend in backends:
        # Use the supported environment override through the public API.
        # Explicit calls below, with the override unset, verify the selected route.
        with patch.dict(os.environ, {"DEEPGEMM_PAGED_MQA_LOGITS_BACKEND": ""}):
            route = expected if backend in ("auto", default) else op.paged_mqa_logits(
                *inputs, width, clean_logits=clean, implementation=backend, kernel_id=case["kernel_id"])
        with patch.dict(os.environ, {"DEEPGEMM_PAGED_MQA_LOGITS_BACKEND": "" if backend == "auto" else backend}):
            function = paged_mqa_logits if case["kernel_id"] == -1 else partial(
                op.paged_mqa_logits, kernel_id=case["kernel_id"])
            supplied = torch.full_like(reference, float("nan"))
            calls = {"allocated": partial(function, *inputs, width, clean_logits=clean),
                     "supplied": partial(function, *inputs, width, out=supplied, clean_logits=clean)}
            for output_mode, call in calls.items():
                actual = call()
                if output_mode == "supplied":
                    assert actual.data_ptr() == supplied.data_ptr(), "supplied output was not used"
                rel, absolute = _check_output(actual, reference, valid, clean_logits=clean, context=context)
                assert torch.equal(comparable(actual), comparable(route)), "environment/default route or supplied output differs"
                if output_mode == "allocated":
                    assert actual.stride() == route.stride(), "selected route has unexpected output stride"
                    if backend == "native" or (backend == "auto" and default == "native"):
                        alignment = 256 if block < 16 else block
                        assert actual.stride(0) == _ceil_div(width, alignment) * alignment
                    else:
                        assert actual.is_contiguous(), "OPUS output must be contiguous"
                print(f"  PASS | backend={backend} out={output_mode} | rel_l2={rel:.3e} | max_abs={absolute:.3e}", flush=True)
            if benchmark:
                for output_mode, values in _bench(calls).items():
                    median = statistics.median(values)
                    assert median > 0
                    print(f"  {backend}/{output_mode}: {median:.3f} us | "
                          f"{logical_bytes / median / 1000:.1f} logical GB/s | "
                          f"{effective_bytes / median / 1000:.1f} effective GB/s | "
                          f"samples(us)={values}", flush=True)

def _extra_cases(mode):
    # Each row: NextN, heads, BLOCK_KV, context lengths, output width, optional shared-pages flag.
    cases = {
        "fp8": [
            (1, 32, 64, (64,), 257),
            (2, 64, 64, (67, 129, 191, 257), 320, True),
            (1, 32, 64, (65, 127, 193, 255, 257, 319, 385, 511), 513),
            (2, 64, 64, tuple(64 * (2 + i % 8) for i in range(16)), 1025, True),
            (1, 32, 64, tuple(1025 + i * 17 for i in range(32)), 2049),
            (2, 64, 64, tuple(1024 - i % 8 * 17 for i in range(64)), 1088, True),
            (1, 64, 64, tuple(513 + i % 16 * 31 for i in range(128)), 1025),
            (1, 8, 4, (16, 31, 64, 67), 96),
            (2, 16, 8, (17, 24, 33, 64, 79, 96, 127, 145), 160, True),
            (1, 8, 16, (16, 31, 64, 67), 96),
            (2, 16, 32, (32, 63, 96, 129), 160),
            (2, 8, 64, (64, 65, 127, 129), 160),
            (1, 32, 1, (96, 128), 129),
            (4, 64, 64, (192, 257), 320),
            (2, 32, 64, (72000,), 111000),
        ],
        "bf16": [(1, 32, 16, tuple(257 + i % 8 * 31 for i in range(16)), 544)],
        "fp16": [(2, 64, 32, tuple(513 + i % 16 * 29 for i in range(32)), 1088, True)],
        "int8": [
            (1, 8, 64, tuple(257 + i % 16 * 17 for i in range(64)), 640),
            (2, 32, 8, (129, 192, 255, 287), 320, True),
        ],
        "mixed": [
            (2, 16, 16, tuple(3584 + i * 64 for i in range(8)), 4097),
            (2, 16, 8, (17, 24, 33, 64, 79, 96, 127, 145), 160),
            (1, 64, 4, (16, 31, 64, 67), 96),
        ],
    }
    yield from cases[mode]
    if mode == "fp8":
        for batch, next_n in ((1, 1), (1, 2), (64, 1), (64, 2), (128, 1)):
            for heads in (32, 64):
                for average in (4096, 72000):
                    lengths = _context_lengths(batch, next_n, heads, average)
                    yield next_n, heads, 64, lengths, 111000

    # BLOCK_KV / NextN / heads. Keep the original dense branch coverage, including multi-next-n.
    if mode == "fp8":
        shapes = [(4, 1, 8), (4, 2, 16), (8, 1, 16), (8, 2, 8), (16, 1, 8),
                  (16, 2, 16), (32, 1, 16), (32, 2, 8), (64, 1, 8), (64, 2, 16)]
    elif mode == "mixed":
        shapes = [(4, 1, 8), (4, 2, 16), (8, 1, 16), (8, 2, 8), (16, 1, 32),
                  (16, 2, 16), (32, 1, 64), (32, 2, 8), (64, 1, 32), (64, 2, 64)]
    else:
        shapes = [(4, 1, 8), (4, 5, 64), (8, 2, 16), (8, 4, 32), (16, 3, 8),
                  (16, 4, 16), (32, 2, 64), (32, 5, 16), (64, 1, 32), (64, 3, 64),
                  (32, 2, 16), (32, 4, 32), (64, 5, 64)]
    for block_kv, next_n, heads in shapes:
        batch = 4 if next_n >= 3 else 8
        lengths = tuple(16 * block_kv + (i * 13) % block_kv for i in range(batch))
        yield next_n, heads, block_kv, lengths, 17 * block_kv + 3

    next_n, heads, block_kv = {
        "fp8": (2, 8, 16), "mixed": (2, 16, 32), "bf16": (3, 8, 32),
        "fp16": (4, 16, 64), "int8": (5, 8, 64),
    }[mode]
    yield next_n, heads, block_kv, (71903, 72011, 72079, 72007), 111000

    if mode == "fp8":
        yield 2, 64, 1, (255, 256, 257, 259), 320
        yield 4, 32, 1, (255, 256, 257, 259), 320
        yield 4, 64, 64, (4093, 4096, 4101, 4111), 8192


def _standard_modes(arch=None):
    arch = _arch() if arch is None else arch
    if arch == "gfx936":
        return ("bf16", "fp8", "int8")
    if arch == "gfx938":
        return ("fp8",)
    raise ValueError(f"unsupported architecture: {arch}")


def _standard_cases(mode):
    """One parameter source for correctness and timing, with clean as a dimension.

    The requested full-model-capacity matrix is followed by existing API branch
    and boundary cases; extras are timed too and carry explicit parameter labels.
    """
    rows = []
    if mode in _standard_modes():
        for r in STANDARD_NEXT_N:
            for batch in STANDARD_BATCHES:
                for heads in STANDARD_HEADS:
                    for average in STANDARD_AVG_KV:
                        rows.append((f"{mode}_b{batch:02}_r{r}_h{heads:02}_kv{average}",
                                     (r, heads, STANDARD_BLOCK_KV, _context_lengths(batch, r, heads, average), STANDARD_MAX_LEN)))
    rows.extend((f"{mode}_api{index}", row) for index, row in enumerate(_extra_cases(mode)))
    if mode in ("fp8", "bf16", "int8"):
        rows.append((f"{mode}_tile_boundary", (1, 32, 64, (0, 1, 63, 64, 65, 255, 256, 257), 513)))
    if mode == "fp8":
        for heads in (32, 64):
            rows.append((f"fp8_subnormal_h{heads}",
                         (2, heads, 64, (72000,), STANDARD_MAX_LEN), "fp8_subnormal"))
        ids = (6,) if _arch() == "gfx936" else (0, 1, 2, 3, 6)
        for kernel_id in ids:
            rows.append((f"fp8_s1_partial_output_id{kernel_id}",
                         (1, 32, 1, (96, 128), 129, False, False, kernel_id)))
        for r in STANDARD_NEXT_N:
            for heads in (32, 64):
                for kernel_id in ids:
                    rows.append((f"fp8_s1_r{r}_h{heads}_id{kernel_id}",
                                 (r, heads, 1, (65, 129, 257), 320, False, False, kernel_id)))
        for block, lengths, width, shared, contiguous in (
            (64, tuple(1025 + i * 17 for i in range(32)), 2049, False, False),
            (64, (257,) * 4, 320, True, False), (1, (129,) * 4, 160, True, True)):
            rows.append((f"fp8_grouped_s{block}_shared{shared}", (1, 32, block, lengths, width, shared, contiguous, 7)))
        rows.append(("fp8_strided_cache_table", (2, 64, 64, (67, 129, 191, 257), 320, True, False, -1, True)))
    seen = set()
    for entry in rows:
        name, row = entry[:2]
        data_pattern = entry[2] if len(entry) > 2 else "random"
        r, heads, block, lengths, width = row[:5]
        shared = row[5] if len(row) > 5 else False
        contiguous = row[6] if len(row) > 6 else False
        kernel_id = row[7] if len(row) > 7 else -1
        strided = row[8] if len(row) > 8 else False
        identity = (r, heads, block, tuple(lengths), width, shared, contiguous, kernel_id, strided, data_pattern)
        if identity in seen:
            continue
        seen.add(identity)
        for clean in (True, False):
            yield {"case": name, "mode": mode, "batch": len(lengths), "next_n": r, "heads": heads,
                   "D": D, "block_kv": block, "context_lengths": tuple(lengths), "max_model_len": width,
                   "shared_pages": shared, "contiguous_pages": contiguous, "kernel_id": kernel_id,
                   "strided": strided, "clean_logits": clean, "data_pattern": data_pattern}


def test_paged_mqa_logits(mode=None, benchmark=True):
    """Check and optionally time every matrix row, including both clean modes."""
    _arch()
    if os.environ.get("DEEPGEMM_PAGED_MQA_LOGITS_BACKEND"):
        raise RuntimeError("unset DEEPGEMM_PAGED_MQA_LOGITS_BACKEND; the matrix tests its own overrides")
    modes = (mode,) if mode is not None else tuple(dict.fromkeys(
        _standard_modes() + ("bf16", "fp16", "fp8", "mixed", "int8")))
    assert all(value in ("bf16", "fp16", "fp8", "mixed", "int8") for value in modes)
    for value in modes:
        for case in _standard_cases(value):
            _test_decode_case(case, benchmark=benchmark)

def _check_graph(inputs, max_model_len, supplied=False, kernel_id=-1, clean_logits=True, *, is_prefill=False):
    _print_inputs(f"graph prefill={is_prefill} out={supplied} kernel_id={kernel_id}", inputs, max_model_len, clean_logits)
    q, cache, weights, context, table = inputs
    storage = (torch.empty((q.size(0) * q.size(1), max_model_len), device=q.device, dtype=torch.float32)
               if supplied else None)
    function = paged_mqa_logits if kernel_id == -1 else partial(
        op.paged_mqa_logits, implementation="opus", kernel_id=kernel_id)
    call = partial(function, *inputs, max_model_len, out=storage, clean_logits=clean_logits, is_prefill=is_prefill)
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = call()
    pointer = output.data_ptr()
    graph.replay()
    torch.cuda.synchronize()
    _check_output(output, *ref_paged_mqa_logits(*inputs, max_model_len), clean_logits=clean_logits, context=context)

    if q.dtype == torch.float8_e4m3fn:
        q.view(torch.uint8).bitwise_xor_(0x80)
    elif q.dtype == torch.int8:
        q.neg_()
    else:
        q.mul_(-0.75)
    if cache.dtype in (torch.uint8, torch.int8):
        raw = cache.view(cache.size(0), -1)
        keys = raw[:, :cache.size(1) * D]
        if cache.dtype == torch.uint8:
            keys.bitwise_xor_(0x80)
        else:
            keys.neg_()
        raw[:, cache.size(1) * D:].view(torch.float32).mul_(1.125)
    else:
        cache.mul_(-0.5)
    weights.mul_(-0.5)
    context.sub_(1).clamp_min_(0)
    for row, length in enumerate(context.cpu().tolist()):
        if _ceil_div(length, cache.size(1)) >= 2:
            first = table[row, 0].clone()
            table[row, 0] = table[row, 1]
            table[row, 1] = first
    graph.replay()
    torch.cuda.synchronize()
    assert output.data_ptr() == pointer, "Graph output pointer changed"
    relative_l2, max_abs = _check_output(output, *ref_paged_mqa_logits(*inputs, max_model_len),
                                       clean_logits=clean_logits, context=context)
    print(f"  PASS | replay after input mutation | rel_l2={relative_l2:.3e} | max_abs={max_abs:.3e}", flush=True)

    # Grow device lengths up to the existing table capacity without recapturing.
    # Shape-based launch bounds must remain valid after the captured values change.
    context.fill_(min(max_model_len, table.size(1) * cache.size(1)))
    output.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert output.data_ptr() == pointer, "Graph output pointer changed after context growth"
    relative_l2, max_abs = _check_output(output, *ref_paged_mqa_logits(*inputs, max_model_len),
                                       clean_logits=clean_logits, context=context)
    print(f"  PASS | replay after context growth to {context[0].item()} | "
          f"rel_l2={relative_l2:.3e} | max_abs={max_abs:.3e}", flush=True)


def test_paged_mqa_logits_graph():
    """Capture/replay, including in-place Q/KV/scale/weights/context/page-table updates."""
    _arch()
    # mode, NextN, heads, BLOCK_KV, lengths, width, shared, contiguous, supplied out, kernel ID.
    cases = [
        ("fp8", 2, 64, 64, (67, 129, 191, 257), 320, True, False, False, -1),
        ("fp8", 1, 8, 4, (16, 31, 64, 67), 96, False, False, True, -1),
        ("bf16", 1, 32, 16, tuple(257 + i % 8 * 31 for i in range(16)), 544, False, False, True, -1),
        ("fp8", 2, 32, 64, (72000,), 111000, False, False, False, -1),
        ("bf16", 3, 8, 16, tuple(256 + i * 13 % 16 for i in range(4)), 275, False, False, True, -1),
        ("int8", 5, 64, 4, (64, 65, 66, 67), 71, False, False, False, -1),
        ("fp8", 2, 8, 32, tuple(512 + i * 13 % 32 for i in range(8)), 547, False, False, True, -1),
        ("bf16", 2, 16, 32, tuple(512 + i * 13 % 32 for i in range(8)), 547, False, False, False, -1),
        ("fp16", 4, 32, 32, tuple(512 + i * 13 % 32 for i in range(4)), 547, False, False, True, -1),
        ("int8", 5, 64, 64, tuple(1024 + i * 13 % 64 for i in range(4)), 1091, False, False, False, -1),
        ("fp8", 1, 32, 64, (257,) * 4, 320, True, False, False, 7),
        ("fp8", 1, 32, 1, (129,) * 4, 160, True, True, True, 7),
    ]
    # Exercise regular R=1 native persistent capture/replay through the environment,
    # in addition to OPUS. Reuse exactly the fixed-matrix parameter construction.
    for mode in ("fp8", "bf16", "int8"):
        for r in (1, 2):
            lengths = _context_lengths(4, r, 32, 4096)
            cases.append((mode, r, 32, 64, lengths, STANDARD_MAX_LEN, False, False, True, -1))
    # Automatic ID selection must remain fixed when lengths/page contents change
    # on replay. Cover the former gfx938 ID7 shape with independent/shared pages.
    for shared in (False, True):
        cases.append(("fp8", 1, 32, 64, _context_lengths(32, 1, 32, 4096),
                      STANDARD_MAX_LEN, shared, False, False, -1))
    # ID7 reuse also requires equal group lengths. Cover both storage bands
    # using the specified KV lengths, then mutate/grow them on graph replay.
    for average in STANDARD_AVG_KV:
        cases.append(("fp8", 1, 32, 64, (average,) * 32,
                      STANDARD_MAX_LEN, True, False, False, -1))
    for heads in (32, 64):
        cases.append(("fp8", 2, heads, 64, (72000,), STANDARD_MAX_LEN,
                      False, False, False, -1, "fp8_subnormal"))
    for row in cases:
        mode, next_n, heads, block_kv, lengths, width, shared, contiguous, supplied, kernel_id = row[:10]
        data_pattern = row[10] if len(row) > 10 else "random"
        case = {"mode": mode, "next_n": next_n, "heads": heads, "block_kv": block_kv,
                "kernel_id": kernel_id, "strided": False}
        for clean in (True, False):
            for backend in _backends(case):
                with patch.dict(os.environ, {"DEEPGEMM_PAGED_MQA_LOGITS_BACKEND": "" if backend == "auto" else backend}):
                    inputs = _make_inputs(mode, next_n, heads, block_kv, lengths, shared, contiguous,
                                          table_max_model_len=width, data_pattern=data_pattern)
                    print(f"Graph backend={backend} data_pattern={data_pattern} shared_pages={shared} contiguous_pages={contiguous}", flush=True)
                    _check_graph(inputs, width, supplied, kernel_id, clean)

def test_paged_mqa_logits_prefill(benchmark=True, mode="int8"):
    """Prefix queries share one page table; reuse decode's reference and checks.

    T uses the standard batch values with R=1. Q is INT8 or E4M3FN FP8;
    packed KV stores the corresponding bytes followed by FP32 scales.
    INT8 runs on gfx936/gfx938 and native FP8 on gfx938. Keep decode's
    KV-length rule and max_len, plus all supported H/S specializations.
    Output allocation and Graph calls differ from decode.
    """
    arch = _arch()
    if os.environ.get("DEEPGEMM_PAGED_MQA_LOGITS_BACKEND"):
        raise RuntimeError("unset DEEPGEMM_PAGED_MQA_LOGITS_BACKEND; prefill tests its own overrides")
    if mode == "fp8" and arch != "gfx938":
        print("SKIP: FP8 prefix prefill requires gfx938", flush=True)
        return

    shapes = [(tokens, heads, STANDARD_BLOCK_KV, average)
              for tokens in STANDARD_BATCHES for heads in STANDARD_HEADS for average in STANDARD_AVG_KV]
    shapes += [(4, heads, block, average)
               for heads in (8, 16, 32, 64) for block in (4, 8, 16, 32, 64)
               for average in STANDARD_AVG_KV if block != 64 or heads == 8]
    for tokens, heads, block, average in shapes:
        lengths = _context_lengths(tokens, 1, heads, average)
        inputs = _make_inputs(mode, 1, heads, block, lengths, True,
                              table_max_model_len=STANDARD_MAX_LEN)
        # Prefill reads row zero for every query. Every row therefore holds
        # the same complete shared prefix, including pages needed by longer rows.
        table = inputs[4]
        table.copy_(table[lengths.index(max(lengths))].clone().expand_as(table))
        reference, valid = ref_paged_mqa_logits(*inputs, STANDARD_MAX_LEN)
        for clean in (True, False):
            _print_inputs("prefill shared_pages=True", inputs, STANDARD_MAX_LEN, clean)
            for backend in ("auto", "native"):
                with patch.dict(os.environ, {"DEEPGEMM_PAGED_MQA_LOGITS_BACKEND": "" if backend == "auto" else backend}):
                    call = partial(paged_mqa_logits, *inputs, STANDARD_MAX_LEN,
                                   is_prefill=True, clean_logits=clean)
                    rel, absolute = _check_output(call(), reference, valid,
                                                  clean_logits=clean, context=inputs[3])
                    print(f"  PASS | prefill backend={backend} | rel_l2={rel:.3e} | max_abs={absolute:.3e}", flush=True)
                    if benchmark:
                        samples = _bench({"allocated": call})["allocated"]
                        median = statistics.median(samples)
                        useful_flops = 2 * D * heads * inputs[3].long().clamp(0, STANDARD_MAX_LEN).sum().item()
                        print(f"  prefill {backend}/allocated: {median:.3f} us | "
                              f"{useful_flops / median / 1e6:.3f} useful TFLOPS | "
                              f"samples(us)={samples}", flush=True)

    # A shared prefix changes the Graph page-table initialization. Exercise
    # mutation/replay with the existing checker, including growth to capacity.
    for clean in (True, False):
        for backend in ("auto", "native"):
            lengths = _context_lengths(4, 1, 32, 4096)
            inputs = _make_inputs(mode, 1, 32, 64, lengths, True,
                                  table_max_model_len=STANDARD_MAX_LEN)
            inputs[4].copy_(inputs[4][lengths.index(max(lengths))].clone().expand_as(inputs[4]))
            with patch.dict(os.environ, {"DEEPGEMM_PAGED_MQA_LOGITS_BACKEND": "" if backend == "auto" else backend}):
                print(f"Prefill Graph backend={backend}", flush=True)
                _check_graph(inputs, STANDARD_MAX_LEN, clean_logits=clean, is_prefill=True)

        _print_inputs("prefill API", inputs, STANDARD_MAX_LEN, clean)
        call = partial(paged_mqa_logits, *inputs, STANDARD_MAX_LEN, is_prefill=True, clean_logits=clean)
        out = torch.empty((4, STANDARD_MAX_LEN), device=inputs[0].device, dtype=torch.float32)
        _expect_error(partial(call, out=out), "prefix prefill does not support supplied out")
        with patch.dict(os.environ, {"DEEPGEMM_PAGED_MQA_LOGITS_BACKEND": "opus"}):
            _expect_error(call, "OPUS backend does not support")
        wrong_dtype = (inputs[0].to(torch.bfloat16), *inputs[1:])
        _print_inputs("prefill unsupported Q dtype", wrong_dtype, STANDARD_MAX_LEN, clean)
        _expect_error(partial(paged_mqa_logits, *wrong_dtype, STANDARD_MAX_LEN,
                              is_prefill=True, clean_logits=clean), "prefix prefill Q must be INT8 or E4M3FN FP8")
        wrong_cache = (inputs[0], inputs[1].view(torch.uint8 if mode == "int8" else torch.int8), *inputs[2:])
        _print_inputs("prefill mismatched Q/cache dtypes", wrong_cache, STANDARD_MAX_LEN, clean)
        cache_error = ("INT8 prefix prefill requires packed INT8 KV cache" if mode == "int8" else
                       "FP8 prefix prefill requires packed uint8 KV cache")
        _expect_error(partial(paged_mqa_logits, *wrong_cache, STANDARD_MAX_LEN,
                              is_prefill=True, clean_logits=clean), cache_error)
        wrong_r = (inputs[0].repeat(1, 2, 1, 1), *inputs[1:])
        _expect_error(partial(paged_mqa_logits, *wrong_r, STANDARD_MAX_LEN,
                              is_prefill=True, clean_logits=clean), "prefix prefill requires next_n=1")
        _expect_error(partial(paged_mqa_logits, *inputs[:4], inputs[4][:, :-1], STANDARD_MAX_LEN,
                              is_prefill=True, clean_logits=clean), "page table does not cover")
        empty_q = (inputs[0][:0], inputs[1], inputs[2][:0], inputs[3][:0], inputs[4][:0])
        for empty_inputs, width in ((empty_q, STANDARD_MAX_LEN), (inputs, 0)):
            actual = paged_mqa_logits(*empty_inputs, width, is_prefill=True, clean_logits=clean)
            assert actual.shape == (empty_inputs[0].size(0), width) and actual.dtype == torch.float32
        print(f"  PASS | prefill API restrictions and empty outputs | clean_logits={clean}", flush=True)


def _expect_error(call, message):
    try:
        call()
    except RuntimeError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError(f"expected RuntimeError containing {message!r}")


def test_paged_mqa_logits_api(clean_logits=True):
    """API rejection and override priority need different call/check flows."""
    inputs = _make_inputs("e5m2", 1, 32, 16, (129, 192, 255, 287))
    _print_inputs("unsupported E5M2", inputs, 320, clean_logits)
    _expect_error(partial(paged_mqa_logits, *inputs, 320, clean_logits=clean_logits), "neither backend supports")
    inputs = _make_inputs("fp8", 1, 32, 64, (65, 127, 193, 255))
    width = 257
    _print_inputs("environment backend priority", inputs, width, clean_logits)
    reference, valid = ref_paged_mqa_logits(*inputs, width)
    expected = {
        name: op.paged_mqa_logits(*inputs, width, clean_logits=clean_logits, implementation=name)
        for name in ("native", "opus")
    }
    assert expected["native"].stride() != expected["opus"].stride()
    for name in ("native", "opus"):
        with patch.dict(os.environ, {"DEEPGEMM_PAGED_MQA_LOGITS_BACKEND": name}):
            for implementation in ("auto", "native", "opus"):
                for kernel_id in (-1, 6):
                    actual = op.paged_mqa_logits(*inputs, width, clean_logits=clean_logits,
                                                implementation=implementation, kernel_id=kernel_id)
                    _check_output(actual, reference, valid, clean_logits=clean_logits, context=inputs[3])
                    assert actual.stride() == expected[name].stride()
                    assert torch.equal(actual[valid].view(torch.int32), expected[name][valid].view(torch.int32))
                    print(f"  PASS | env={name}, implementation={implementation}, kernel_id={kernel_id}",
                          flush=True)
            public_output = paged_mqa_logits(*inputs, width, clean_logits=clean_logits)
            assert torch.equal(public_output[valid].view(torch.int32), expected[name][valid].view(torch.int32))
            _check_graph(tuple(tensor.clone() for tensor in inputs), width, supplied=True, kernel_id=6, clean_logits=clean_logits)

    with patch.dict(os.environ, {"DEEPGEMM_PAGED_MQA_LOGITS_BACKEND": "native"}):
        actual = op.paged_mqa_logits(*inputs, width, clean_logits=clean_logits, implementation="opus", kernel_id=0)
        assert actual.stride() == expected["native"].stride()
        assert torch.equal(actual[valid].view(torch.int32), expected["native"][valid].view(torch.int32))
        print("  PASS | native override ignores opus-only kernel_id=0", flush=True)
        unsupported = _make_inputs("fp8", 1, 32, 1, (96, 128))
        _print_inputs("native override unsupported BLOCK_KV=1", unsupported, 129, clean_logits)
        _expect_error(partial(paged_mqa_logits, *unsupported, 129, clean_logits=clean_logits),
                      "native backend does not support")
    with patch.dict(os.environ, {"DEEPGEMM_PAGED_MQA_LOGITS_BACKEND": "opus"}):
        unsupported = _make_inputs("bf16", 1, 32, 16, (257, 288, 319, 350))
        _print_inputs("opus override unsupported BF16", unsupported, 384, clean_logits)
        _expect_error(partial(paged_mqa_logits, *unsupported, 384, clean_logits=clean_logits),
                      "OPUS backend does not support")
    with patch.dict(os.environ, {"DEEPGEMM_PAGED_MQA_LOGITS_BACKEND": "invalid"}):
        _expect_error(partial(op.paged_mqa_logits, *inputs, width, clean_logits=clean_logits,
                              implementation="native"), "BACKEND must be opus or native")
    with patch.dict(os.environ, {"DEEPGEMM_PAGED_MQA_LOGITS_BACKEND": ""}):
        actual = op.paged_mqa_logits(*inputs, width, clean_logits=clean_logits, implementation="native")
        assert torch.equal(actual[valid].view(torch.int32), expected["native"][valid].view(torch.int32))
        _expect_error(partial(op.paged_mqa_logits, *inputs, width, clean_logits=clean_logits,
                              implementation="native", kernel_id=6), "kernel_id applies only")
    print("  PASS | unsupported/invalid overrides rejected; empty override preserves explicit arguments", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-benchmark", action="store_true", help="run the same complete matrix without timing")
    args = parser.parse_args()
    print(f"Testing paged_mqa_logits on {_arch()}", flush=True)
    test_paged_mqa_logits(benchmark=not args.no_benchmark)
    from test_paged_mqa_logits_prefill import run_prefill_tests
    run_prefill_tests(benchmark=not args.no_benchmark)
    test_paged_mqa_logits_graph()
    for clean in (True, False):
        test_paged_mqa_logits_api(clean)
    print("\nAll paged_mqa_logits tests passed.", flush=True)


if __name__ == "__main__":
    main()
