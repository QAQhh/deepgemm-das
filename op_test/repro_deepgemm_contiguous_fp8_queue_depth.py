import argparse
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


def trace(message: str) -> None:
    os.write(2, (message + "\n").encode())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Reproduce the contiguous marlin VMFault while controlling how many "
            "framework cases are interleaved and how deep the async launch queue gets."
        )
    )
    parser.add_argument(
        "--num-cases",
        type=int,
        default=len(FRAMEWORK_M_INDICES_RUN_CASES),
        help="Use the first N framework m_indices cases; each case launches gemm1 and gemm2.",
    )
    parser.add_argument(
        "--sync-every",
        type=int,
        default=0,
        help=(
            "Synchronize after this many kernel launches. 0 means synchronize once per "
            "stress round, matching the original full interleave when all cases are used."
        ),
    )
    parser.add_argument(
        "--warmup-iters",
        type=int,
        default=REPRO_WARMUP_ITERS,
        help="Warmup launches per kernel case before the stress loop.",
    )
    parser.add_argument(
        "--stress-rounds",
        type=int,
        default=REPRO_STRESS_ROUNDS,
        help="Number of stress rounds.",
    )
    parser.add_argument(
        "--progress-interval",
        type=int,
        default=100,
        help="Print progress every N stress rounds.",
    )
    parser.add_argument(
        "--trace-every-launch",
        action="store_true",
        help="Print one low-overhead stderr trace line before every kernel launch.",
    )
    return parser.parse_args()


def make_cases(num_cases: int) -> list[dict]:
    if num_cases < 1 or num_cases > len(FRAMEWORK_M_INDICES_RUN_CASES):
        raise ValueError(f"--num-cases must be in [1, {len(FRAMEWORK_M_INDICES_RUN_CASES)}]")

    cases = []
    for case_idx, (m, runs) in enumerate(FRAMEWORK_M_INDICES_RUN_CASES[:num_cases]):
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
    return (
        f"case_idx={item['case_idx']} tag={item['tag']} "
        f"M={item['m']} N={item['n']} K={item['k']} "
        f"valid={item['valid_count']} pad={item['pad_count']} "
        f"max_expert={item['max_expert_id']} n_loop={item['n_loop_num']}"
    )


def launch(item: dict, phase: str, round_idx: int, launch_idx: int, trace_every_launch: bool) -> None:
    if trace_every_launch:
        trace(f"TRACE launch={launch_idx} phase={phase} round={round_idx} {describe_case(item)}")
    call_contiguous_marlin_direct(item["case"], REPRO_MODE, item["n_loop_num"])


def sync_if_needed(
    *,
    sync_every: int,
    launches_since_sync: int,
    total_launches: int,
    phase: str,
    round_idx: int,
) -> int:
    if sync_every <= 0 or launches_since_sync < sync_every:
        return launches_since_sync

    trace(
        f"TRACE synchronize phase={phase} round={round_idx} "
        f"after_total_launches={total_launches} queue_depth={launches_since_sync}"
    )
    torch.cuda.synchronize()
    return 0


def main() -> None:
    args = parse_args()
    if args.sync_every < 0:
        raise ValueError("--sync-every must be >= 0")
    cases = make_cases(args.num_cases)
    stress_sync_every = args.sync_every or len(cases)

    trace(
        "TRACE config "
        f"num_m_indices_cases={args.num_cases} kernels={len(cases)} mode={REPRO_MODE} "
        f"warmup_iters={args.warmup_iters} stress_rounds={args.stress_rounds} "
        f"sync_every={stress_sync_every} trace_every_launch={args.trace_every_launch}"
    )
    for item in cases:
        trace("TRACE allocated " + describe_case(item))

    launch_idx = 0
    for item in cases:
        for warmup_idx in range(args.warmup_iters):
            launch(item, "warmup", warmup_idx, launch_idx, args.trace_every_launch)
            launch_idx += 1
    torch.cuda.synchronize()
    trace("TRACE warmup PASS")

    launches_since_sync = 0
    for round_idx in range(args.stress_rounds):
        if args.progress_interval > 0 and round_idx % args.progress_interval == 0:
            trace(f"TRACE stress_round={round_idx}/{args.stress_rounds}")
        for item in cases:
            launch(item, "stress", round_idx, launch_idx, args.trace_every_launch)
            launch_idx += 1
            launches_since_sync += 1
            launches_since_sync = sync_if_needed(
                sync_every=stress_sync_every,
                launches_since_sync=launches_since_sync,
                total_launches=launch_idx,
                phase="stress",
                round_idx=round_idx,
            )

    if launches_since_sync:
        trace(
            f"TRACE final synchronize after_total_launches={launch_idx} "
            f"queue_depth={launches_since_sync}"
        )
        torch.cuda.synchronize()

    trace("TRACE ALL PASS")


if __name__ == "__main__":
    main()
