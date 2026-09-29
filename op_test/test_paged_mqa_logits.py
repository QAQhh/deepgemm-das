"""Dense paged_mqa_logits tests with test functions and a standalone main.

Run all tests:
    python3 op_test/test_paged_mqa_logits.py

Run one dtype from Python:
    test_paged_mqa_logits("int8")
    test_paged_mqa_logits("fp8", benchmark=False)

Results are printed to stdout. No result files are created.
"""

import os
import statistics
from functools import partial
from unittest.mock import patch

import torch

from deepgemm import op, paged_mqa_logits


D = 128
SEED = 20260914


def _arch():
    if not torch.cuda.is_available():
        raise RuntimeError("paged_mqa_logits tests require a gfx936/gfx938 GPU")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if arch not in ("gfx936", "gfx938"):
        raise RuntimeError(f"unsupported GPU architecture: {arch}")
    return arch


def _ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def kv_cache_cast_to_fp8(kv):
    """BF16 randn -> E4M3FN + per-token FP32 amax/448 quantization."""
    pages, block_kv, _, dim = kv.shape
    amax = kv.abs().float().amax(dim=3, keepdim=True).clamp(1e-4)
    scale = amax / 448.0
    quantized = (kv * (1.0 / scale)).to(torch.float8_e4m3fn)
    packed = torch.empty((pages, block_kv * (dim + 4)), device=kv.device, dtype=torch.uint8)
    packed[:, :block_kv * dim] = quantized.view(pages, block_kv * dim).view(torch.uint8)
    packed[:, block_kv * dim:] = scale.view(pages, block_kv).view(torch.uint8)
    return packed.view(pages, block_kv, 1, dim + 4)


def pack_int8_fused_cache(kv, scale):
    pages, block_kv, _, dim = kv.shape
    packed = torch.empty((pages, block_kv * (dim + 4)), device=kv.device, dtype=torch.int8)
    packed[:, :block_kv * dim] = kv.reshape(pages, block_kv * dim)
    packed[:, block_kv * dim:] = scale.contiguous().view(torch.int8)
    return packed.view(pages, block_kv, 1, dim + 4)


def _make_inputs(mode, next_n, heads, block_kv, lengths, shared_pages=False, contiguous_pages=False):
    batch = len(lengths)
    generator = torch.Generator(device="cuda").manual_seed(SEED)
    page_counts = [_ceil_div(length, block_kv) for length in lengths]
    pages = (max(page_counts) if shared_pages else sum(page_counts)) + 11
    permutation = (torch.arange(pages, device="cuda", dtype=torch.int32) if contiguous_pages else
                   torch.randperm(pages, generator=generator, device="cuda", dtype=torch.int32))
    table = torch.zeros((batch, max(page_counts)), device="cuda", dtype=torch.int32)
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
            end = length - next_n + query + 1
            row = batch_index * next_n + query
            output[row, :end] = scores[query, :end]
            valid[row, :end] = True
    return output, valid


def _check_output(actual, reference, valid):
    assert actual.shape == reference.shape and actual.dtype == torch.float32
    assert torch.isfinite(actual[valid]).all(), "non-finite valid logits"
    assert torch.isneginf(actual[~valid]).all(), "causal mask or tail is not -inf"
    error = actual[valid] - reference[valid]
    relative_l2 = (error.double().norm() / reference[valid].double().norm().clamp_min(1e-30)).item()
    assert relative_l2 <= 2e-5, f"relative_l2={relative_l2}, limit=2e-5"
    return relative_l2, error.abs().max().item()


def _print_inputs(label, inputs, max_model_len):
    q, cache, weights, context, table = inputs
    lengths = context.cpu().tolist()
    print(f"{label}: Q={tuple(q.shape)} {q.dtype}, KV={tuple(cache.shape)} {cache.dtype}, "
          f"weights={tuple(weights.shape)}, context={tuple(context.shape)}, table={tuple(table.shape)}, "
          f"max_model_len={max_model_len}, ctx(min/mean/max)="
          f"{min(lengths)}/{statistics.mean(lengths):.1f}/{max(lengths)}, seed={SEED}, clean_logits=True",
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


def _test_decode_case(mode, next_n, heads, block_kv, lengths, max_model_len, shared_pages=False,
                      *, benchmark=False):
    inputs = _make_inputs(mode, next_n, heads, block_kv, lengths, shared_pages)
    _print_inputs(f"decode {mode} shared_pages={shared_pages}", inputs, max_model_len)
    common = mode == "fp8" and block_kv == 64 and heads in (32, 64) and next_n in (1, 2)
    opus_only = mode == "fp8" and (block_kv == 1 or next_n == 4)
    expected = "opus" if opus_only or (common and (_arch() == "gfx938" or len(lengths) == 1)) else "native"
    names = ("auto", "opus", "native") if common else ("auto", expected)
    calls = {"auto": partial(paged_mqa_logits, *inputs, max_model_len, clean_logits=True)}
    for name in names[1:]:
        calls[name] = partial(op.paged_mqa_logits, *inputs, max_model_len,
                              clean_logits=True, implementation=name)

    reference, valid = ref_paged_mqa_logits(*inputs, max_model_len)
    outputs = {name: call() for name, call in calls.items()}
    errors = {name: _check_output(output, reference, valid) for name, output in outputs.items()}
    assert torch.equal(outputs["auto"].view(torch.int32), outputs[expected].view(torch.int32)), "wrong default route"

    supplied = torch.empty(reference.shape, device=inputs[0].device, dtype=torch.float32)
    returned = paged_mqa_logits(*inputs, max_model_len, out=supplied, clean_logits=True)
    assert returned.data_ptr() == supplied.data_ptr(), "supplied output was not used"
    assert torch.equal(outputs["auto"].view(torch.int32), supplied.view(torch.int32)), "supplied output differs"
    print(f"  PASS | rel_l2={errors['auto'][0]:.3e} | max_abs={errors['auto'][1]:.3e} | mask/out/dispatch OK",
          flush=True)
    del outputs, reference, valid, supplied, returned

    if benchmark:
        q, cache, weights, context, table = inputs
        used_pages = sum(_ceil_div(length, block_kv) for length in lengths)
        kv_bytes = D + 4 if cache.dtype in (torch.uint8, torch.int8) else D * cache.element_size()
        logical_bytes = (q.numel() * q.element_size() + weights.numel() * 4 + context.numel() * 4 +
                         used_pages * 4 + sum(lengths) * kv_bytes + len(lengths) * next_n * max_model_len * 4)
        for name, values in _bench(calls).items():
            median = statistics.median(values)
            assert median > 0
            raw = ", ".join(f"{value:.3f}" for value in values)
            print(f"  {name}: {median:.3f} us | {logical_bytes / median / 1000:.1f} logical GB/s | "
                  f"samples(us)=[{raw}]", flush=True)


def _basic_cases(mode):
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
    return cases[mode]


def _benchmark_cases(mode):
    if mode == "fp8":
        for batch, next_n in ((1, 1), (1, 2), (64, 1), (64, 2), (128, 1)):
            for heads in (32, 64):
                for average in (4096, 72000):
                    generator = torch.Generator().manual_seed(SEED + batch + next_n + heads + average)
                    lengths = ((average,) if batch == 1 else tuple(torch.randint(
                        int(0.9 * average), int(1.1 * average), (batch,), generator=generator).tolist()))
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


def test_paged_mqa_logits(mode="fp8", benchmark=True):
    """Validate one dtype's dense cases; optionally print the standard performance matrix."""
    _arch()
    if mode not in ("fp8", "mixed", "bf16", "fp16", "int8"):
        raise ValueError("mode must be fp8, mixed, bf16, fp16, or int8")
    if os.environ.get("DEEPGEMM_PAGED_MQA_LOGITS_BACKEND"):
        raise RuntimeError("unset DEEPGEMM_PAGED_MQA_LOGITS_BACKEND before testing default dispatch")
    print(f"\n=== paged_mqa_logits: {mode} ===", flush=True)
    for case in _basic_cases(mode):
        _test_decode_case(mode, *case)
    for case in _benchmark_cases(mode):
        _test_decode_case(mode, *case, benchmark=benchmark)


def _check_graph(inputs, max_model_len, supplied=False, kernel_id=-1):
    _print_inputs(f"graph out={supplied} kernel_id={kernel_id}", inputs, max_model_len)
    q, cache, weights, context, table = inputs
    storage = (torch.empty((q.size(0) * q.size(1), max_model_len), device=q.device, dtype=torch.float32)
               if supplied else None)
    function = paged_mqa_logits if kernel_id == -1 else partial(
        op.paged_mqa_logits, implementation="opus", kernel_id=kernel_id)
    call = partial(function, *inputs, max_model_len, out=storage, clean_logits=True)
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = call()
    pointer = output.data_ptr()
    graph.replay()
    torch.cuda.synchronize()
    _check_output(output, *ref_paged_mqa_logits(*inputs, max_model_len))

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
    context.sub_(1)
    for row, length in enumerate(context.cpu().tolist()):
        if _ceil_div(length, cache.size(1)) >= 2:
            first = table[row, 0].clone()
            table[row, 0] = table[row, 1]
            table[row, 1] = first
    graph.replay()
    torch.cuda.synchronize()
    assert output.data_ptr() == pointer, "Graph output pointer changed"
    relative_l2, max_abs = _check_output(output, *ref_paged_mqa_logits(*inputs, max_model_len))
    print(f"  PASS | replay after input mutation | rel_l2={relative_l2:.3e} | max_abs={max_abs:.3e}", flush=True)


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
    for mode, next_n, heads, block_kv, lengths, width, shared, contiguous, supplied, kernel_id in cases:
        inputs = _make_inputs(mode, next_n, heads, block_kv, lengths, shared, contiguous)
        _check_graph(inputs, width, supplied, kernel_id)


def _expect_error(call, message):
    try:
        call()
    except RuntimeError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError(f"expected RuntimeError containing {message!r}")


def test_paged_mqa_logits_api():
    """Check strides, dtype rejection, architecture routing and internal compatibility paths."""
    arch = _arch()

    inputs = _make_inputs("e5m2", 1, 32, 16, (129, 192, 255, 287))
    _print_inputs("unsupported E5M2", inputs, 320)
    _expect_error(partial(paged_mqa_logits, *inputs, 320, clean_logits=True), "neither backend supports")
    print("  PASS | unsupported dtype rejected", flush=True)

    q, cache, weights, context, table = _make_inputs("fp8", 2, 64, 64, (67, 129, 191, 257), True)
    pages, block_kv, _, width = cache.shape
    padded_cache = torch.empty((pages, block_kv * width + 8), device=q.device, dtype=cache.dtype)
    strided_cache = padded_cache[:, :block_kv * width].view(pages, block_kv, 1, width)
    strided_cache.copy_(cache)
    padded_table = torch.empty((q.size(0), table.size(1) + 3), device=q.device, dtype=torch.int32)
    strided_table = padded_table[:, :table.size(1)]
    strided_table.copy_(table)
    inputs = q, strided_cache, weights, context, strided_table
    _print_inputs("strided cache/table", inputs, 320)
    actual = paged_mqa_logits(*inputs, 320, clean_logits=True)
    expected = op.paged_mqa_logits(*inputs, 320, clean_logits=True, implementation="native")
    _check_output(actual, *ref_paged_mqa_logits(*inputs, 320))
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    print("  PASS | strided inputs use the compatible path", flush=True)

    for heads, block_kv, lengths, width, contiguous in (
        (32, 64, (64,), 257, True), (8, 4, (16, 31, 64, 67), 96, False),
    ):
        inputs = _make_inputs("fp8", 1, heads, block_kv, lengths)
        _print_inputs("output stride", inputs, width)
        output = paged_mqa_logits(*inputs, width, clean_logits=True)
        assert output.is_contiguous() == contiguous
        if not contiguous:
            assert output.stride(0) > width
        print(f"  PASS | output stride={output.stride()}", flush=True)

    if arch == "gfx936":
        for next_n, lengths, width in ((1, (64,), 257), (2, (72000,), 111000)):
            inputs = _make_inputs("fp8", next_n, 32, 64, lengths)
            _print_inputs("gfx936 B=1 routing", inputs, width)
            actual = paged_mqa_logits(*inputs, width, clean_logits=True)
            expected = op.paged_mqa_logits(*inputs, width, clean_logits=True, implementation="opus")
            _check_output(actual, *ref_paged_mqa_logits(*inputs, width))
            assert actual.is_contiguous()
            assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
            print("  PASS | single-request route", flush=True)
    inputs = _make_inputs("fp8", 1, 32, 1, (96, 128))
    _print_inputs("BLOCK_KV=1 kernel coverage", inputs, 129)
    reference, valid = ref_paged_mqa_logits(*inputs, 129)
    for kernel_id in ((6,) if arch == "gfx936" else (0, 1, 2, 3, 6)):
        actual = op.paged_mqa_logits(*inputs, 129, clean_logits=True, implementation="opus", kernel_id=kernel_id)
        _check_output(actual, reference, valid)
        print(f"  PASS | kernel_id={kernel_id}", flush=True)

    for block_kv, lengths, width, shared, contiguous in (
        (64, tuple(1025 + i * 17 for i in range(32)), 2049, False, False),
        (64, (257,) * 4, 320, True, False),
        (1, (129,) * 4, 160, True, True),
    ):
        inputs = _make_inputs("fp8", 1, 32, block_kv, lengths, shared, contiguous)
        _print_inputs(f"shared-page compatibility shared={shared} contiguous={contiguous}", inputs, width)
        actual = op.paged_mqa_logits(*inputs, width, clean_logits=True, implementation="opus", kernel_id=7)
        relative_l2, max_abs = _check_output(actual, *ref_paged_mqa_logits(*inputs, width))
        print(f"  PASS | kernel_id=7 | rel_l2={relative_l2:.3e} | max_abs={max_abs:.3e}", flush=True)


def test_paged_mqa_logits_backend():
    """The environment selects the backend ahead of explicit arguments on either architecture."""
    inputs = _make_inputs("fp8", 1, 32, 64, (65, 127, 193, 255))
    width = 257
    _print_inputs("environment backend priority", inputs, width)
    reference, valid = ref_paged_mqa_logits(*inputs, width)
    expected = {
        name: op.paged_mqa_logits(*inputs, width, clean_logits=True, implementation=name)
        for name in ("native", "opus")
    }
    assert expected["native"].stride() != expected["opus"].stride()
    for name in ("native", "opus"):
        with patch.dict(os.environ, {"DEEPGEMM_PAGED_MQA_LOGITS_BACKEND": name}):
            for implementation in ("auto", "native", "opus"):
                for kernel_id in (-1, 6):
                    actual = op.paged_mqa_logits(*inputs, width, clean_logits=True,
                                                implementation=implementation, kernel_id=kernel_id)
                    _check_output(actual, reference, valid)
                    assert actual.stride() == expected[name].stride()
                    assert torch.equal(actual.view(torch.int32), expected[name].view(torch.int32))
                    print(f"  PASS | env={name}, implementation={implementation}, kernel_id={kernel_id}",
                          flush=True)
            public_output = paged_mqa_logits(*inputs, width, clean_logits=True)
            assert torch.equal(public_output.view(torch.int32), expected[name].view(torch.int32))
            _check_graph(tuple(tensor.clone() for tensor in inputs), width, supplied=True, kernel_id=6)

    with patch.dict(os.environ, {"DEEPGEMM_PAGED_MQA_LOGITS_BACKEND": "native"}):
        actual = op.paged_mqa_logits(*inputs, width, clean_logits=True, implementation="opus", kernel_id=0)
        assert actual.stride() == expected["native"].stride()
        assert torch.equal(actual.view(torch.int32), expected["native"].view(torch.int32))
        print("  PASS | native override ignores opus-only kernel_id=0", flush=True)
        unsupported = _make_inputs("fp8", 1, 32, 1, (96, 128))
        _print_inputs("native override unsupported BLOCK_KV=1", unsupported, 129)
        _expect_error(partial(paged_mqa_logits, *unsupported, 129, clean_logits=True),
                      "native backend does not support")
    with patch.dict(os.environ, {"DEEPGEMM_PAGED_MQA_LOGITS_BACKEND": "opus"}):
        unsupported = _make_inputs("bf16", 1, 32, 16, (257, 288, 319, 350))
        _print_inputs("opus override unsupported BF16", unsupported, 384)
        _expect_error(partial(paged_mqa_logits, *unsupported, 384, clean_logits=True),
                      "OPUS backend does not support")
    with patch.dict(os.environ, {"DEEPGEMM_PAGED_MQA_LOGITS_BACKEND": "invalid"}):
        _expect_error(partial(op.paged_mqa_logits, *inputs, width, clean_logits=True,
                              implementation="native"), "BACKEND must be opus or native")
    with patch.dict(os.environ, {"DEEPGEMM_PAGED_MQA_LOGITS_BACKEND": ""}):
        actual = op.paged_mqa_logits(*inputs, width, clean_logits=True, implementation="native")
        assert torch.equal(actual.view(torch.int32), expected["native"].view(torch.int32))
        _expect_error(partial(op.paged_mqa_logits, *inputs, width, clean_logits=True,
                              implementation="native", kernel_id=6), "kernel_id applies only")
    print("  PASS | unsupported/invalid overrides rejected; empty override preserves explicit arguments", flush=True)


def main():
    print(f"Testing paged_mqa_logits on {_arch()}", flush=True)
    for mode in ("bf16", "fp16", "fp8", "mixed", "int8"):
        test_paged_mqa_logits(mode)
    test_paged_mqa_logits_graph()
    test_paged_mqa_logits_api()
    test_paged_mqa_logits_backend()
    print("\nAll paged_mqa_logits tests passed.", flush=True)


if __name__ == "__main__":
    main()
