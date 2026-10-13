"""Native E4M3FN FP8 prefill on gfx938 and INT8 prefill on gfx936/gfx938.

Check correctness, HIP Graph replay and full-API useful/dense TFLOPS.

Run: python3 op_test/test_paged_mqa_logits_prefill.py
"""

import argparse
import statistics
from functools import partial

import torch

from deepgemm import paged_mqa_logits
from test_paged_mqa_logits import (
    D, SEED, _arch, _bench, _ceil_div, _make_inputs, _print_inputs, pack_int8_fused_cache,
    test_paged_mqa_logits_prefill as _test_prefill_matrix,
)


def make_prefix_prefill_case(chunk, mode="int8"):
    """Four CP8 chunks; FP8 Q/K derive from the same seeded INT8 fixture.

    INT8 cache stores signed K bytes; FP8 cache stores E4M3FN bytes in uint8.
    Both layouts append per-token FP32 KV scales and fold Q scales into weights.
    """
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
    cache = pack_int8_fused_cache(kv, scales)
    if mode == "fp8":
        q = q.to(torch.float8_e4m3fn)
        cache = torch.empty_like(cache, dtype=torch.uint8)
        raw = cache.view(pages, -1)
        raw[:, :block_kv * D] = kv.to(torch.float8_e4m3fn).reshape(pages, -1).view(torch.uint8)
        raw[:, block_kv * D:] = scales.view(torch.uint8)
    elif mode != "int8":
        raise ValueError("mode must be int8 or fp8")
    return (q, cache, weights, context, table), width


def check_prefill(output, inputs, width):
    """Stored-byte FP32 dots (TF32 disabled), FP64 weighting/head reduction."""
    q, cache, weights, context, table = inputs
    tokens, _, heads, dim = q.shape
    assert output.shape == (tokens, width) and output.dtype == torch.float32
    if tokens == 0 or width == 0:
        return 0.0
    pages, block_kv = cache.shape[:2]
    raw = cache.view(pages, -1)
    ids = table[0, :_ceil_div(width, block_kv)].long()
    key_dtype = torch.float8_e4m3fn if cache.dtype == torch.uint8 else torch.int8
    keys = raw[:, :block_kv * dim].contiguous().view(key_dtype).reshape(pages, block_kv, dim)[ids].reshape(-1, dim)[:width].float()
    scales = raw[:, block_kv * dim:].contiguous().view(torch.float32)[ids].reshape(-1)[:width].double()
    positions = torch.arange(width, device=q.device)
    max_error = torch.zeros((), device=q.device, dtype=torch.float64)
    max_reference = torch.zeros_like(max_error)
    square_error = torch.zeros_like(max_error)
    square_reference = torch.zeros_like(max_error)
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
            square_error += (actual.double() - reference).masked_fill(~valid, 0).square().sum()
            square_reference += reference.masked_fill(~valid, 0).square().sum()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
    normalized_error = (max_error / max_reference.clamp_min(1)).item()
    assert normalized_error < 2e-5, f"normalized max error={normalized_error}"
    relative_l2 = (square_error / square_reference.clamp_min(1e-30)).sqrt().item()
    assert relative_l2 <= 2e-5, f"relative_l2={relative_l2}"
    return normalized_error


def test_paged_mqa_logits_prefill(chunk=1, benchmark=True, mode="int8"):
    _arch()
    inputs, width = make_prefix_prefill_case(chunk, mode)
    _print_inputs(f"prefill mode={mode} chunk={chunk}", inputs, width)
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
        # Useful causal QK dot products: two operations per D coordinate.
        # The dense tile capacity is printed separately to avoid counting masked work as useful throughput.
        useful_flops = 2 * D * q.size(2) * context.long().clamp(0, width).sum().item()
        dense_flops = 2 * D * q.size(2) * q.size(0) * width
        print(f"  {median:.3f} us | {logical_bytes / median / 1000:.1f} logical GB/s | "
              f"{useful_flops / median / 1e6:.3f} useful TFLOPS | {dense_flops / median / 1e6:.3f} dense TFLOPS | "
              f"samples(us)={[round(value, 3) for value in samples]}", flush=True)


def test_paged_mqa_logits_prefill_shapes(mode="int8"):
    _arch()
    for heads, tokens in ((8, 1), (16, 31), (32, 32), (64, 33)):
        for block_kv in (4, 8, 16, 32, 64):
            width = block_kv * 3 + 1
            inputs = list(_make_inputs(mode, 1, heads, block_kv, (width,) * tokens, shared_pages=True))
            lengths = (width, 0, block_kv - 1, block_kv, block_kv + 1)
            inputs[3].copy_(torch.tensor([lengths[i % len(lengths)] for i in range(tokens)],
                                         device="cuda", dtype=torch.int32))
            _print_inputs("prefill boundaries", inputs, width)
            for clean in (True, False):
                output = paged_mqa_logits(*inputs, width, clean_logits=clean, is_prefill=True)
                error = check_prefill(output, inputs, width)
                print(f"  PASS | clean_logits={clean} | normalized max error={error:.3e}", flush=True)
    inputs = _make_inputs(mode, 1, 8, 4, (8,), shared_pages=True)
    empty = tuple(tensor[:0] if index != 1 else tensor for index, tensor in enumerate(inputs))
    for tensors, width in ((empty, 8), (inputs, 0)):
        print(f"prefill empty: shapes={[tuple(t.shape) for t in tensors]}, width={width}, clean_logits=True")
        output = paged_mqa_logits(*tensors, width, clean_logits=True, is_prefill=True)
        check_prefill(output, tensors, width)
        assert output.numel() == 0
    if mode == "fp8":
        for block_kv in (4, 8, 16, 32, 64):
            width, tokens, heads = block_kv * 3 + 1, 33, 64
            q, cache, weights, context, table = _make_inputs(mode, 1, heads, block_kv, (width,) * tokens, True)
            q_bytes = q.view(torch.uint8)
            q_bytes.fill_(0x38)  # E4M3FN 1.
            q_bytes[..., 0] = 0
            raw = cache.view(cache.size(0), -1)
            codes = ((torch.arange(block_kv, device="cuda") % 8) |
                     ((torch.arange(block_kv, device="cuda") // 8 % 2) << 7)).to(torch.uint8)
            keys = codes[None, :, None].expand(cache.size(0), block_kv, D).clone()
            keys[..., 0] = 0x7e  # Scale=1, amax=448, Q's matching coordinate=0.
            raw[:, :block_kv * D] = keys.reshape(cache.size(0), -1)
            raw[:, block_kv * D:].view(torch.float32).fill_(1)
            inputs = q, cache, weights, context, table
            _print_inputs("prefill signed FP8 subnormals", inputs, width)
            check_prefill(paged_mqa_logits(*inputs, width, is_prefill=True), inputs, width)
            print("  PASS | FP8 subnormal contributions preserved", flush=True)


def test_paged_mqa_logits_prefill_graph(mode="int8"):
    _arch()
    for heads, block_kv in ((8, 4), (16, 8), (32, 16), (32, 32), (64, 64)):
        width = 257
        inputs = _make_inputs(mode, 1, heads, block_kv, (width,) * 33, shared_pages=True)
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
        if mode == "fp8":
            q.view(torch.uint8).bitwise_xor_(0x80)
        else:
            q.neg_()
        raw = cache.view(cache.size(0), -1)
        if mode == "fp8":
            raw[:, :block_kv * D].bitwise_xor_(0x80)
        else:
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
        context.fill_(width)
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert output.data_ptr() == pointer
        check_prefill(output, inputs, width)
        print("  PASS | graph replay after context growth to capacity", flush=True)


def run_prefill_tests(modes=None, benchmark=True, chunks=(1, 2, 3, 4)):
    modes = modes or (("int8", "fp8") if _arch() == "gfx938" else ("int8",))
    for mode in modes:
        _test_prefill_matrix(benchmark=benchmark, mode=mode)
        test_paged_mqa_logits_prefill_shapes(mode)
        test_paged_mqa_logits_prefill_graph(mode)
        for chunk in chunks:
            test_paged_mqa_logits_prefill(chunk, benchmark, mode)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", choices=("int8", "fp8"))
    parser.add_argument("--no-benchmark", action="store_true")
    args = parser.parse_args()
    run_prefill_tests((args.dtype,) if args.dtype else None, benchmark=not args.no_benchmark)


if __name__ == "__main__":
    main()
