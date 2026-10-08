"""INT8 prefix-prefill correctness, HIP Graph and full-API timing on gfx936.

Run: python3 op_test/test_paged_mqa_logits_prefill.py
"""

import statistics
from functools import partial

import torch

from deepgemm import paged_mqa_logits
from test_paged_mqa_logits import (
    D, SEED, _arch, _bench, _ceil_div, _make_inputs, _print_inputs, pack_int8_fused_cache,
)


def make_prefix_prefill_case(chunk):
    """Four CP8 chunks of one 128K request; preserve the original cache generation."""
    if chunk not in (1, 2, 3, 4):
        raise ValueError("chunk must be in [1, 4]")
    tokens, heads, block_kv, pages = 4096, 64, 64, 1161
    width = chunk * 8192
    generator = torch.Generator(device="cuda").manual_seed(SEED)
    kv = torch.randint(-128, 128, (pages, block_kv, 1, D),
                       dtype=torch.int8, device="cuda", generator=generator)
    scales = torch.rand((pages, block_kv), dtype=torch.float32,
                        device="cuda", generator=generator) * 0.09 + 0.01
    shared_pages = torch.randperm(pages, device="cuda", generator=generator)[:512].int()
    table = shared_pages[:width // block_kv].repeat(tokens, 1)
    generator.manual_seed(SEED + chunk)
    q = torch.randint(-128, 128, (tokens, 1, heads, D), dtype=torch.int8,
                      device="cuda", generator=generator)
    weights = torch.randn((tokens, heads), dtype=torch.float32,
                          device="cuda", generator=generator)
    q_scales = torch.rand((tokens, heads), dtype=torch.float32,
                         device="cuda", generator=generator) * 0.09 + 0.01
    weights *= q_scales
    context = torch.arange(tokens, dtype=torch.int32, device="cuda") * 2 + (chunk - 1) * 8192
    return (q, pack_int8_fused_cache(kv, scales), weights, context, table), width


def check_prefill(output, inputs, width):
    """Exact FP32 INT8 dots and FP64 head reduction from the stored cache bytes."""
    q, cache, weights, context, table = inputs
    tokens, _, heads, dim = q.shape
    assert output.shape == (tokens, width) and output.dtype == torch.float32
    if tokens == 0 or width == 0:
        return 0.0
    pages, block_kv = cache.shape[:2]
    raw = cache.view(pages, -1)
    ids = table[0, :_ceil_div(width, block_kv)].long()
    keys = raw[:, :block_kv * dim].reshape(pages, block_kv, dim)[ids].reshape(-1, dim)[:width].float()
    scales = raw[:, block_kv * dim:].contiguous().view(torch.float32)[ids].reshape(-1)[:width].double()
    positions = torch.arange(width, device=q.device)
    max_error = torch.zeros((), device=q.device, dtype=torch.float64)
    max_reference = torch.zeros_like(max_error)
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for row in range(0, tokens, 32):
            dots = q[row:row + 32, 0].reshape(-1, dim).float() @ keys.T
            reference = (dots.reshape(-1, heads, width).double().relu()
                         * weights[row:row + 32, :, None].double()).sum(1) * scales
            valid = positions[None, :] < context[row:row + 32, None]
            actual = output[row:row + 32]
            assert torch.equal(torch.isneginf(actual), ~valid), "incorrect prefill mask/tail"
            assert torch.isfinite(actual[valid]).all()
            max_reference = torch.maximum(max_reference, reference.masked_fill(~valid, 0).abs().max())
            max_error = torch.maximum(max_error, (actual.double() - reference).masked_fill(~valid, 0).abs().max())
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
    normalized_error = (max_error / max_reference.clamp_min(1)).item()
    assert normalized_error < 2e-5, f"normalized max error={normalized_error}"
    return normalized_error


def test_paged_mqa_logits_prefill(chunk=1, benchmark=True):
    if _arch() != "gfx936":
        print("SKIP: INT8 prefix prefill currently supports gfx936 only", flush=True)
        return
    inputs, width = make_prefix_prefill_case(chunk)
    _print_inputs(f"prefill chunk={chunk}", inputs, width)
    call = partial(paged_mqa_logits, *inputs, width, clean_logits=True, is_prefill=True)
    error = check_prefill(call(), inputs, width)
    print(f"  PASS | normalized max error={error:.3e}", flush=True)
    if benchmark:
        q, cache, weights, context, _ = inputs
        logical_bytes = (q.numel() + weights.numel() * 4 + context.numel() * 4 +
                         context.long().sum().item() * (D + 4) +
                         ((context.long() + cache.size(1) - 1) // cache.size(1)).sum().item() * 4 +
                         q.size(0) * width * 4)
        samples = _bench({"prefill": call})["prefill"]
        median = statistics.median(samples)
        print(f"  {median:.3f} us | {logical_bytes / median / 1000:.1f} logical GB/s | "
              f"samples(us)={[round(value, 3) for value in samples]}", flush=True)


def test_paged_mqa_logits_prefill_shapes():
    if _arch() != "gfx936":
        print("SKIP: INT8 prefix prefill currently supports gfx936 only", flush=True)
        return
    for heads, tokens in ((8, 1), (16, 31), (32, 32), (64, 33)):
        for block_kv in (4, 8, 16, 32, 64):
            width = block_kv * 3 + 1
            inputs = list(_make_inputs("int8", 1, heads, block_kv, (width,) * tokens, shared_pages=True))
            lengths = (width, 0, block_kv - 1, block_kv, block_kv + 1)
            inputs[3].copy_(torch.tensor([lengths[i % len(lengths)] for i in range(tokens)],
                                         device="cuda", dtype=torch.int32))
            _print_inputs("prefill boundaries", inputs, width)
            output = paged_mqa_logits(*inputs, width, clean_logits=True, is_prefill=True)
            error = check_prefill(output, inputs, width)
            print(f"  PASS | normalized max error={error:.3e}", flush=True)
    inputs = _make_inputs("int8", 1, 8, 4, (8,), shared_pages=True)
    empty = tuple(tensor[:0] if index != 1 else tensor for index, tensor in enumerate(inputs))
    for tensors, width in ((empty, 8), (inputs, 0)):
        print(f"prefill empty: shapes={[tuple(t.shape) for t in tensors]}, width={width}, clean_logits=True")
        output = paged_mqa_logits(*tensors, width, clean_logits=True, is_prefill=True)
        check_prefill(output, tensors, width)
        assert output.numel() == 0


def test_paged_mqa_logits_prefill_graph():
    if _arch() != "gfx936":
        print("SKIP: INT8 prefix prefill currently supports gfx936 only", flush=True)
        return
    for heads, block_kv in ((8, 4), (16, 8), (32, 16), (32, 32), (64, 64)):
        width = 257
        inputs = _make_inputs("int8", 1, heads, block_kv, (width,) * 33, shared_pages=True)
        q, cache, weights, context, table = inputs
        context[::2] = 0
        _print_inputs("prefill graph", inputs, width)
        call = partial(paged_mqa_logits, *inputs, width, clean_logits=True, is_prefill=True)
        for _ in range(3):
            call()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = call()
        pointer = output.data_ptr()
        graph.replay()
        torch.cuda.synchronize()
        check_prefill(output, inputs, width)
        q.neg_()
        raw = cache.view(cache.size(0), -1)
        raw[:, :block_kv * D].neg_()
        raw[:, block_kv * D:].view(torch.float32).mul_(1.125)
        weights.mul_(-0.5)
        context.copy_(torch.arange(33, device="cuda", dtype=torch.int32) * 7)
        table[:, :2] = table[:, :2].flip(1)
        graph.replay()
        torch.cuda.synchronize()
        assert output.data_ptr() == pointer
        error = check_prefill(output, inputs, width)
        eager = call()
        assert torch.equal(output.view(torch.int32), eager.view(torch.int32))
        print(f"  PASS | mutated replay/eager bitwise identical | normalized max error={error:.3e}", flush=True)


def main():
    test_paged_mqa_logits_prefill_shapes()
    test_paged_mqa_logits_prefill_graph()
    for chunk in (1, 2, 3, 4):
        test_paged_mqa_logits_prefill(chunk)


if __name__ == "__main__":
    main()
