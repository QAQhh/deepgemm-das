import os

import torch

# Import for side effect: registers torch.ops.deep_gemm.* native kernels.
import deepgemm.op  # noqa: F401

from test_deepgemm_contiguous_fp8 import (
    FRAMEWORK_M_INDICES_RUN_CASES,
    REPRO_K_LIST,
    REPRO_MODE,
    REPRO_N,
    REPRO_N_LOOP_NUM,
    REPRO_STRESS_ROUNDS,
    REPRO_WARMUP_ITERS,
    call_contiguous_marlin_direct,
    count_valid_and_pad,
    generate_framework_contiguous_case,
    max_expert_id_from_runs,
    resolve_n_loop_num,
)


TRACE_EVERY_LAUNCH = True
BLOCK_M = 64
FAULT_CANDIDATE_M = 5120


def trace(message: str) -> None:
    os.write(2, (message + "\n").encode())


def expected_grid_z(m: int) -> int:
    return (m + BLOCK_M - 1) // BLOCK_M


def tensor_nbytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def make_cases():
    cases = []
    for case_idx, (m, runs) in enumerate(FRAMEWORK_M_INDICES_RUN_CASES):
        valid_count, pad_count = count_valid_and_pad(runs)
        max_expert_id = max_expert_id_from_runs(runs)
        for k in REPRO_K_LIST:
            tag = "deepgemm1" if k == 4096 else "deepgemm2"
            n_loop_num = resolve_n_loop_num(REPRO_N, REPRO_N_LOOP_NUM)
            case = generate_framework_contiguous_case(m, REPRO_N, k, runs)
            cases.append(
                {
                    "case_idx": case_idx,
                    "tag": tag,
                    "m": m,
                    "n": REPRO_N,
                    "k": k,
                    "valid_count": valid_count,
                    "pad_count": pad_count,
                    "max_expert_id": max_expert_id,
                    "n_loop_num": n_loop_num,
                    "case": case,
                }
            )
    return cases


def describe_case(item: dict) -> str:
    candidate = " FAULT_CANDIDATE" if item["m"] == FAULT_CANDIDATE_M else ""
    return (
        f"case_idx={item['case_idx']} tag={item['tag']} "
        f"M={item['m']} N={item['n']} K={item['k']} "
        f"grid_z={expected_grid_z(item['m'])} "
        f"valid={item['valid_count']} pad={item['pad_count']} "
        f"max_expert={item['max_expert_id']} n_loop={item['n_loop_num']}"
        f"{candidate}"
    )


def trace_tensor_range(item: dict, name: str, tensor: torch.Tensor) -> None:
    start = tensor.data_ptr()
    size = tensor_nbytes(tensor)
    end = start + size
    trace(
        "TRACE tensor "
        f"case_idx={item['case_idx']} tag={item['tag']} name={name} "
        f"ptr=0x{start:x} end=0x{end:x} bytes={size} "
        f"shape={tuple(tensor.shape)} dtype={tensor.dtype} "
        f"element_size={tensor.element_size()} contiguous={tensor.is_contiguous()}"
    )


def trace_case_tensors(item: dict) -> None:
    for name in ("input", "output", "b_qweight", "a_scale", "b_scale", "m_indices"):
        trace_tensor_range(item, name, item["case"][name])


def launch(item: dict, phase: str, round_idx: int, launch_idx: int) -> None:
    if TRACE_EVERY_LAUNCH:
        trace(f"TRACE launch={launch_idx} phase={phase} round={round_idx} {describe_case(item)}")
    call_contiguous_marlin_direct(item["case"], REPRO_MODE, item["n_loop_num"])


def main() -> None:
    cases = make_cases()
    trace(
        "TRACE config "
        f"cases={len(cases)} mode={REPRO_MODE} warmup={REPRO_WARMUP_ITERS} "
        f"stress_rounds={REPRO_STRESS_ROUNDS}"
    )
    for item in cases:
        trace("TRACE allocated " + describe_case(item))
        trace_case_tensors(item)

    launch_idx = 0
    for item in cases:
        for warmup_idx in range(REPRO_WARMUP_ITERS):
            launch(item, "warmup", warmup_idx, launch_idx)
            launch_idx += 1
    torch.cuda.synchronize()
    trace("TRACE warmup PASS")

    for round_idx in range(REPRO_STRESS_ROUNDS):
        if round_idx % 100 == 0:
            trace(f"TRACE stress_round={round_idx}/{REPRO_STRESS_ROUNDS}")
        for item in cases:
            launch(item, "stress", round_idx, launch_idx)
            launch_idx += 1
        torch.cuda.synchronize()

    trace("TRACE ALL PASS")


if __name__ == "__main__":
    main()
