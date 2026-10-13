"""Sparse paged MQA values/mask, grouped KV reuse, dtypes and HIP Graph.

Run: python3 op_test/test_paged_mqa_logits_sparse.py
Or call test_paged_mqa_logits_sparse("fp8", benchmark=False) from Python.
"""

import statistics
from functools import partial

import torch

from deepgemm import (
    page_mqa_logits_sparse_mask,
    page_mqa_logits_sparse_mask_grouped,
    page_mqa_logits_sparse_mask_grouped_int8,
)
from test_paged_mqa_logits import D, _arch, _bench, _ceil_div, _expect_error, _make_inputs, _print_inputs


def make_sparse_case(mode, heads, group_size, width=4096, requests=1):
    batch = 8 if group_size == 1 and requests == 1 else group_size * requests
    inputs = list(_make_inputs("fp8" if mode == "fp8_fnuz" else mode, 1, heads, 64,
                               (width,) * batch, shared_pages=group_size != 1))
    q, cache, weights, context, table = inputs
    context.copy_(torch.tensor([max(0, width - 3 * row) for row in range(batch)],
                               device=q.device, dtype=torch.int32))
    if group_size != 1:
        # Different requests use different logical page orderings, but each
        # group's rows share one table. The cache still has only width/64+11 pages.
        for request in range(requests):
            begin = request * group_size
            table[begin:begin + group_size].copy_(table[0].roll(request))
    if mode == "int8":
        inputs[0] = q.to(torch.bfloat16)
        inputs[1] = cache.view(torch.uint8)
    elif mode == "fp8_fnuz":
        inputs[0] = q.float().to(torch.float8_e4m3fnuz)
    return tuple(inputs)


def sparse_call(inputs, width, group_size, mode, *, grouped=False, persistent_ctas=0):
    if mode == "int8":
        function = page_mqa_logits_sparse_mask_grouped_int8
    elif group_size == 1 and not grouped:
        function = page_mqa_logits_sparse_mask
    else:
        function = page_mqa_logits_sparse_mask_grouped
    options = dict(clean_logits=True, num_warps=4, persistent_ctas=persistent_ctas)
    if function != page_mqa_logits_sparse_mask:
        options["group_size"] = group_size
    return partial(function, *inputs, width, **options)


def sparse_valid_bits(result, context, width):
    values, mask = result
    assert values.shape == (context.numel(), width) and values.dtype == torch.float32
    assert mask.shape == (context.numel(), _ceil_div(width, 16)) and mask.dtype == torch.int16
    positions = torch.arange(width, device=values.device)
    valid = positions[None, :] < context[:, None].clamp(0, width)
    bits = ((mask.int()[:, positions // 16] >> (positions % 16)) & 1).bool() & valid
    return valid, bits


def ref_sparse_mqa(inputs, width, mode):
    q, cache, weights, context, table = inputs
    pages, block_kv = cache.shape[:2]
    scale = None
    if cache.dtype == torch.uint8:
        raw = cache.reshape(pages, -1)
        dtype = torch.int8 if mode == "int8" else torch.float8_e4m3fn
        keys = raw[:, :block_kv * D].contiguous().view(dtype).reshape(pages, block_kv, D).float()
        scale = raw[:, block_kv * D:].contiguous().view(torch.float32)
        if mode == "int8":
            keys = (keys * scale[:, :, None]).bfloat16().float()
            scale = None
    else:
        keys = cache[:, :, 0].float()
    output = torch.zeros((q.size(0), width), device=q.device, dtype=torch.float64)
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for row, length in enumerate(context.clamp(0, width).cpu().tolist()):
            ids = table[row, :_ceil_div(length, block_kv)].long()
            kv = keys[ids].reshape(-1, D)[:length]
            dots = q[row, 0].float() @ kv.T
            scores = (dots.double().relu() * weights[row, :, None].double()).sum(0)
            if scale is not None:
                scores *= scale[ids].reshape(-1)[:length].double()
            output[row, :length] = scores
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
    return output


def check_sparse(result, inputs, width, mode):
    valid, bits = sparse_valid_bits(result, inputs[3], width)
    # Never inspect uninitialized values, or legacy mask bits beyond context.
    dense = torch.zeros(result[0].shape, device=result[0].device, dtype=torch.float32)
    dense[bits] = result[0][bits]
    assert torch.isfinite(dense[valid]).all()
    reference = ref_sparse_mqa(inputs, width, mode)
    error = dense.double()[valid] - reference[valid]
    relative_l2 = (error.norm() / reference[valid].norm().clamp_min(1e-30)).item()
    assert relative_l2 <= 2e-5, f"sparse relative_l2={relative_l2}, limit=2e-5"
    return relative_l2


def test_paged_mqa_logits_sparse(mode="bf16", benchmark=True):
    _arch()
    for heads in (8, 16, 32, 64):
        for group in (1, 3, 4, 5, 6):
            inputs = make_sparse_case(mode, heads, group)
            _print_inputs(f"sparse mode={mode} group_size={group} num_warps=4 persistent_ctas=0", inputs, 4096)
            call = sparse_call(inputs, 4096, group, mode)
            error = check_sparse(call(), inputs, 4096, mode)
            print(f"  PASS | sparse values/mask rel_l2={error:.3e}", flush=True)
            if mode == "int8":
                for q_dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
                    quantized_inputs = (inputs[0].to(q_dtype), *inputs[1:])
                    _print_inputs(f"sparse INT8 KV group_size={group} num_warps=4 persistent_ctas=0",
                                  quantized_inputs, 4096)
                    output = sparse_call(quantized_inputs, 4096, group, mode)()
                    error = check_sparse(output, quantized_inputs, 4096, mode)
                    print(f"  PASS | sparse values/mask rel_l2={error:.3e}", flush=True)
            if benchmark and heads == (32 if _arch() == "gfx938" else 64):
                samples = _bench({"sparse": call})["sparse"]
                print(f"  {statistics.median(samples):.3f} us | "
                      f"samples(us)={[round(value, 3) for value in samples]}", flush=True)


def test_paged_mqa_logits_sparse_edges():
    inputs = _make_inputs("fp8", 1, 32, 64, (4096,) * 4, shared_pages=True,
                          data_pattern="fp8_subnormal")
    _print_inputs("sparse FP8 subnormal group_size=4 num_warps=4 persistent_ctas=0", inputs, 4096)
    error = check_sparse(sparse_call(inputs, 4096, 4, "fp8")(), inputs, 4096, "fp8")
    print(f"  PASS | signed subnormal sparse values/mask rel_l2={error:.3e}", flush=True)
    for mode in ("bf16", "mixed", "fp8", "int8"):
        for group in (1, 3, 4, 5, 6):
            inputs = list(make_sparse_case(mode, 32, group, 320, requests=5))
            q, cache, weights, context, table = inputs
            endpoints = (-1, 0, 1, 15, 16, 63, 64, 319, 320, 321)
            context.copy_(torch.tensor([endpoints[i % len(endpoints)] for i in range(q.size(0))],
                                       device=q.device, dtype=torch.int32))
            # Exercise zero-tile skipping and padded page/table row strides.
            raw = cache.reshape(cache.size(0), -1)
            raw[:, :16 * D] = 0
            padded_cache = torch.empty((cache.size(0), raw.size(1) + 16), device=q.device, dtype=cache.dtype)
            padded_cache[:, :raw.size(1)].copy_(raw)
            inputs[1] = padded_cache[:, :raw.size(1)].view(cache.shape)
            padded_table = torch.empty((table.size(0), table.size(1) + 3), device=q.device, dtype=torch.int32)
            inputs[4] = padded_table[:, :table.size(1)]
            inputs[4].copy_(table)
            _print_inputs(f"sparse edges mode={mode} group_size={group} num_warps=4", inputs, 320)
            for persistent_ctas in (0, 1, 32):
                result = sparse_call(inputs, 320, group, mode, grouped=True, persistent_ctas=persistent_ctas)()
                error = check_sparse(result, inputs, 320, mode)
                print(f"  PASS | persistent_ctas={persistent_ctas} | rel_l2={error:.3e}", flush=True)
    # Retain the independent-row legacy B40 specialization.
    inputs = make_sparse_case("bf16", 64, 1, 320, requests=40)
    _print_inputs("sparse independent rows B40 num_warps=4 persistent_ctas=0", inputs, 320)
    check_sparse(sparse_call(inputs, 320, 1, "bf16")(), inputs, 320, "bf16")
    _expect_error(partial(page_mqa_logits_sparse_mask, *inputs, 320, clean_logits=False), "clean_logits=True")
    _expect_error(partial(page_mqa_logits_sparse_mask_grouped, *inputs, 320, group_size=2), "invalid")


def test_paged_mqa_logits_sparse_graph():
    cases = (("bf16", 1, 64, None), ("mixed", 3, 8, None), ("fp8", 6, 32, None),
             ("int8", 5, 16, None), ("int8", 3, 8, torch.float8_e4m3fn),
             ("int8", 4, 64, torch.float8_e4m3fnuz))
    for mode, group, heads, q_dtype in cases:
        inputs = make_sparse_case(mode, heads, group, 320)
        if q_dtype is not None:
            inputs = (inputs[0].to(q_dtype), *inputs[1:])
        q, cache, weights, context, table = inputs
        context[::2] = 0
        _print_inputs(f"sparse graph mode={mode} group_size={group} num_warps=4 persistent_ctas=0", inputs, 320)
        call = sparse_call(inputs, 320, group, mode)
        for _ in range(3):
            call()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = call()
        pointers = [tensor.data_ptr() for tensor in result]
        graph.replay()
        torch.cuda.synchronize()
        check_sparse(result, inputs, 320, mode)
        if q.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
            # FNUZ has no negative zero: flipping bit 7 of +0 would create NaN.
            q.copy_(q.float().neg().to(q.dtype))
        else:
            q.mul_(-0.5)
        if cache.dtype == torch.uint8:
            raw = cache.view(cache.size(0), -1)
            if mode == "int8":
                raw[:, :64 * D].view(torch.int8).neg_()
            else:
                raw[:, :64 * D].bitwise_xor_(0x80)
            raw[:, 64 * D:].view(torch.float32).mul_(1.125)
        else:
            cache.mul_(-0.5)
        weights.mul_(-0.75)
        context.copy_(torch.arange(q.size(0), device=q.device, dtype=torch.int32) * 7 + 257)
        table[:, :2] = table[:, :2].flip(1)
        graph.replay()
        torch.cuda.synchronize()
        assert [tensor.data_ptr() for tensor in result] == pointers
        error = check_sparse(result, inputs, 320, mode)
        eager = call()
        _, bits = sparse_valid_bits(result, context, 320)
        assert torch.equal(bits, sparse_valid_bits(eager, context, 320)[1])
        assert torch.equal(result[0][bits].view(torch.int32), eager[0][bits].view(torch.int32))
        print(f"  PASS | mutated replay/eager mask and values bitwise identical | rel_l2={error:.3e}", flush=True)


def main():
    for mode in ("bf16", "mixed", "fp8", "fp8_fnuz", "int8"):
        test_paged_mqa_logits_sparse(mode)
    test_paged_mqa_logits_sparse_edges()
    test_paged_mqa_logits_sparse_graph()
    print("All sparse paged MQA tests passed.", flush=True)


if __name__ == "__main__":
    main()
