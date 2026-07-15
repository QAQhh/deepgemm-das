import argparse
import os
import random
import sys
import time

import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OP_TEST = os.path.join(ROOT, "op_test")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if OP_TEST not in sys.path:
    sys.path.insert(0, OP_TEST)

from deepgemm import (
    m_grouped_w4a8_gemm_nt_masked_hipc,
    pack_w4a8_moe_hipc_weight,
)
from deepgemm.group_gemm_weight_pack import pack_w4a8_weight_k_contiguous


def run_case(
    e: int,
    m: int,
    n: int,
    k: int,
    masked: int,
    dtype: torch.dtype,
    expected_m_per_group: int | None = None,
    bench: bool = False,
    verify: bool = True,
    warmup: int = 20,
    iters: int = 100,
) -> None:
    result = run_case_impl(
        e=e,
        m=m,
        n=n,
        k=k,
        masked_m=torch.full((e,), masked, device="cuda", dtype=torch.int32),
        dtype=dtype,
        expected_m_per_group=expected_m_per_group,
        bench=bench,
        verify=verify,
        warmup=warmup,
        iters=iters,
    )
    print_case_result(result, bench=bench)


def run_case_impl(
    e: int,
    m: int,
    n: int,
    k: int,
    masked_m: torch.Tensor,
    dtype: torch.dtype,
    expected_m_per_group: int | None = None,
    bench: bool = False,
    verify: bool = True,
    warmup: int = 20,
    iters: int = 100,
) -> dict:
    torch.manual_seed(1)
    device = "cuda"
    if expected_m_per_group is None:
        expected_m_per_group = int(masked_m.max().item())

    q_a = torch.randint(-8, 8, (e, m, k), device=device, dtype=torch.int8).contiguous()
    a_scale = torch.rand((e, m, 1), device=device, dtype=torch.float32).mul_(0.02).add_(0.001)

    w_scale = torch.rand((e, n, 1), device=device, dtype=torch.float32).mul_(0.02).add_(0.001)

    weight_u4 = torch.randint(0, 15, (e, n, k), device=device, dtype=torch.int8)
    
    # 模拟框架传入的权重layout
    framework_packed_w = pack_w4a8_weight_k_contiguous(weight_u4)

    # weight layout处理成hipc需要的layout
    packed_w = pack_w4a8_moe_hipc_weight(framework_packed_w)


    w_ref = torch.where(weight_u4 > 7, weight_u4 - 16, weight_u4)

    ref = None
    if verify:
        ref = torch.bmm(q_a.float(), w_ref.float().transpose(1, 2))
        ref = (ref * a_scale * w_scale.transpose(1, 2)).to(dtype)

    out = torch.empty((e, m, n), device=device, dtype=dtype)
    masked_m = masked_m.to(device=device, dtype=torch.int32).contiguous()

    m_grouped_w4a8_gemm_nt_masked_hipc(
        (q_a, a_scale),
        (packed_w, w_scale),
        out,
        masked_m,
        expected_m_per_group,
    )
    torch.cuda.synchronize()

    max_abs = float("nan")
    if verify:
        max_abs = 0.0
        for expert_idx in range(e):
            cur_m = int(masked_m[expert_idx].item())
            valid = out[expert_idx, :cur_m, :]
            ref_valid = ref[expert_idx, :cur_m, :]
            torch.testing.assert_close(valid, ref_valid, rtol=1e-2, atol=1e-2)
            if cur_m < m:
                zero_tail = out[expert_idx, cur_m:, :]
                torch.testing.assert_close(zero_tail, torch.zeros_like(zero_tail), rtol=0, atol=0)
            if cur_m > 0:
                max_abs = max(max_abs, (valid.float() - ref_valid.float()).abs().max().item())

    cost_us = None
    if bench:
        for _ in range(warmup):
            m_grouped_w4a8_gemm_nt_masked_hipc(
                (q_a, a_scale),
                (packed_w, w_scale),
                out,
                masked_m,
                expected_m_per_group,
            )
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(iters):
            m_grouped_w4a8_gemm_nt_masked_hipc(
                (q_a, a_scale),
                (packed_w, w_scale),
                out,
                masked_m,
                expected_m_per_group,
            )
        torch.cuda.synchronize()
        cost_us = (time.perf_counter() - start) * 1e6 / iters

    valid_m = int(masked_m.sum().item())
    tflops = None
    bandwidth = None
    if bench:
        computes = 2 * valid_m * n * k
        tflops = computes / (cost_us / 1e6) / 1e12
        weight_bytes = e * n * k // 2
        data_bytes = valid_m * k + weight_bytes + valid_m * n * out.element_size()
        bandwidth = data_bytes / (cost_us / 1e6) / 1e9
    return {
        "E": e,
        "m": m,
        "n": n,
        "k": k,
        "expected_m": expected_m_per_group,
        "valid_m": valid_m,
        "masked_m": masked_m,
        "dtype": dtype,
        "max_abs": max_abs,
        "cost_us": cost_us,
        "tflops": tflops,
        "bandwidth": bandwidth,
    }


def print_case_result(result: dict, bench: bool) -> None:
    print(
        f"PASS layout=aiter_gemm1 E={result['E']} M={result['m']} "
        f"N={result['n']} K={result['k']} valid_m={result['valid_m']} "
        f"expected_m={result['expected_m']} dtype={result['dtype']} "
        f"max_abs={result['max_abs']:.6g}"
    )
    if bench:
        print("valid_m:", result["valid_m"], "masked_m:", result["masked_m"])
        print("------------------------------------------------------")
        print(f"hipc cost: {result['cost_us']:.2f} us, {result['tflops']:.2f} TFlops")
        print(f"hipc bandwidth: {result['bandwidth']:.2f} GB/s")
        print("------------------------------------------------------")


def run_sweep(verify: bool = False, warmup: int = 20, iters: int = 100) -> None:
    seed = 0
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)

    m_list = 2048
    n_list = [2048]
    k_list = [6144]
    E = 16
    expected_m_per_group_list = [8, 16, 32, 64, 128, 256, 512, 1024, 2048]
    # expected_m_per_group_list = [8, 16, 32, 64]
    out_dtype = torch.bfloat16

    df_E = []
    df_m = []
    df_n = []
    df_k = []
    df_expected_m = []
    deepgemm_w4a8_direct_costs = []
    df_tflops = []
    df_bandwidth = []

    for expected_m_per_group in expected_m_per_group_list:
        for i in range(len(k_list)):
            n = n_list[i]
            k = k_list[i]
            print(f"expected_m_per_group:{expected_m_per_group} n:{n} k:{k} ")
            masked_values = [
                int(expected_m_per_group * random.uniform(0.7, 1.3))
                for _ in range(E)
            ]
            masked_m = torch.tensor(masked_values, device="cuda", dtype=torch.int32)
            result = run_case_impl(
                e=E,
                m=m_list,
                n=n,
                k=k,
                masked_m=masked_m,
                dtype=out_dtype,
                expected_m_per_group=expected_m_per_group,
                bench=True,
                verify=verify,
                warmup=warmup,
                iters=iters,
            )

            direct_cost_gemm = result["cost_us"]
            deepgemm_w4a8_direct_costs.append(direct_cost_gemm)
            df_E.append(E)
            df_m.append(m_list)
            df_n.append(n)
            df_k.append(k)
            df_expected_m.append(expected_m_per_group)

            print("valid_m:", result["valid_m"], "masked_m:", result["masked_m"])
            print("------------------------------------------------------")
            print(f"hipc cost: {result['cost_us']:.2f} us, {result['tflops']:.2f} TFlops")
            print(f"hipc bandwidth: {result['bandwidth']:.2f} GB/s")
            print("------------------------------------------------------")

            df_tflops.append(result["tflops"])
            df_bandwidth.append(result["bandwidth"])

    df = pd.DataFrame(
        {
            "E": df_E,
            "m": df_m,
            "n": df_n,
            "k": df_k,
            "expected_m": df_expected_m,
            "hipc 耗时(us)": deepgemm_w4a8_direct_costs,
            "hipc TFlops": df_tflops,
            "hipc Bandwidth(GB/s)": df_bandwidth,
        }
    )
    excel_name = "DeepGEMM_masked_groupgemm_w4a8.xlsx"
    # df.to_excel(excel_name, index=False)
    print(df)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--e", type=int, default=2)
    parser.add_argument("--m", type=int, default=32)
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--k", type=int, default=64)
    parser.add_argument("--masked", type=int, default=24)
    parser.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--expected", type=int, default=None)
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--verify-sweep", action="store_true")
    parser.add_argument("--single", action="store_true")
    args = parser.parse_args()

    if args.sweep or not args.single:
        run_sweep(verify=args.verify_sweep, warmup=args.warmup, iters=args.iters)
        return

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    run_case(
        args.e,
        args.m,
        args.n,
        args.k,
        args.masked,
        dtype,
        expected_m_per_group=args.expected,
        bench=args.bench,
        verify=not args.no_verify,
        warmup=args.warmup,
        iters=args.iters,
    )


if __name__ == "__main__":
    main()
