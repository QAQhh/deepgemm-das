import random

import torch
import triton

from deepgemm import (
    m_grouped_fp8_gemm_nt_contiguous,
    m_grouped_fp8_gemm_nt_contiguous_tensor_wise,
)
from deepgemm.m_group_gemm import pack_int8_weight_enk_to_w6_low_latency


def align(x, y):
    return ((x + y - 1) // y) * y


def to_fp8(tensor: torch.Tensor):
    return torch.round(tensor.clamp(min=-128, max=127)).to(dtype=torch.float8_e4m3fn)


def calc_tflops(valid_m: int, n: int, k: int, elapsed_us: float) -> float:
    if elapsed_us <= 0:
        return 0.0
    return 2.0 * valid_m * n * k / elapsed_us / 1e6


def generate_case(num_groups: int, expected_m_per_group: int, n: int, k: int):
    actual_ms = [int(expected_m_per_group * random.uniform(0.7, 1.3)) for _ in range(num_groups)]
    aligned_ms = [align(actual_m, 256) for actual_m in actual_ms]
    m = sum(aligned_ms)

    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((num_groups, n, k), device="cuda", dtype=torch.bfloat16)
    m_indices = torch.empty(m, device="cuda", dtype=torch.int32)
    d_channel = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    d_tensor = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)

    start = 0
    for i, (actual_m, aligned_m) in enumerate(zip(actual_ms, aligned_ms)):
        actual_end = start + actual_m
        aligned_end = start + aligned_m
        m_indices[start:actual_end] = i
        m_indices[actual_end:aligned_end] = -1
        start = aligned_end

    a_f8 = to_fp8(a)
    b_f8 = to_fp8(b)
    a_scale = torch.rand(m, device="cuda", dtype=torch.float) * 1.5 + 0.5
    b_scale_tensor = torch.rand((num_groups, 1), device="cuda", dtype=torch.float) * 1.5 + 0.5
    b_scale_channel = b_scale_tensor.expand(num_groups, n).contiguous()
    packed_b = pack_int8_weight_enk_to_w6_low_latency(b_f8)
    valid_m = int((m_indices >= 0).sum().item())

    return {
        "m": m,
        "valid_m": valid_m,
        "a": [a_f8, a_scale],
        "b_channel": [packed_b, b_scale_channel],
        "b_tensor": [packed_b, b_scale_tensor],
        "m_indices": m_indices,
        "d_channel": d_channel,
        "d_tensor": d_tensor,
    }


def bench_one(num_groups: int, expected_m_per_group: int, n: int, k: int, warmup_iters: int = 10):
    case = generate_case(num_groups, expected_m_per_group, n, k)
    a = case["a"]
    b_channel = case["b_channel"]
    b_tensor = case["b_tensor"]
    m_indices = case["m_indices"]
    d_channel = case["d_channel"]
    d_tensor = case["d_tensor"]

    for _ in range(warmup_iters):
        m_grouped_fp8_gemm_nt_contiguous(a, b_channel, d_channel, m_indices)
        m_grouped_fp8_gemm_nt_contiguous_tensor_wise(a, b_tensor, d_tensor, m_indices)
    torch.cuda.synchronize()

    channel_us = triton.testing.do_bench(
        lambda: m_grouped_fp8_gemm_nt_contiguous(a, b_channel, d_channel, m_indices),
        quantiles=None,
        return_mode="mean",
    ) * 1000
    tensor_us = triton.testing.do_bench(
        lambda: m_grouped_fp8_gemm_nt_contiguous_tensor_wise(a, b_tensor, d_tensor, m_indices),
        quantiles=None,
        return_mode="mean",
    ) * 1000

    m = case["m"]
    valid_m = case["valid_m"]
    channel_tflops = calc_tflops(valid_m, n, k, channel_us)
    tensor_tflops = calc_tflops(valid_m, n, k, tensor_us)
    speedup = channel_us / tensor_us if tensor_us > 0 else 0.0

    print(
        f"M={m} validM={valid_m} N={n} K={k} E={num_groups} expectedM={expected_m_per_group} | "
        f"channel-wise: {channel_us:.2f} us, {channel_tflops:.2f} TFLOPS | "
        f"tensor-wise: {tensor_us:.2f} us, {tensor_tflops:.2f} TFLOPS | "
        f"speedup={speedup:.3f}x"
    )


def main():
    random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    num_groups = 64
    expected_m_per_group_list = [64, 128, 256, 512, 1024, 2048]
    n_list = [2048]
    k_list = [4096]

    for k in k_list:
        for n in n_list:
            for expected_m_per_group in expected_m_per_group_list:
                bench_one(num_groups, expected_m_per_group, n, k)


if __name__ == "__main__":
    main()
