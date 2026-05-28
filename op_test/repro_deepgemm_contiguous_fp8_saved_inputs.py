import os
from pathlib import Path

import torch

# Import for side effect: registers torch.ops.deep_gemm.* native kernels.
import deepgemm.op  # noqa: F401


MODE = 64
N_LOOP_NUM = 2
WARMUP_ITERS = 10
STRESS_ROUNDS = 10000
REPEAT_SAVED_PAIRS = 5
CLONE_REPEATED_CASES = True
TRACE_EVERY_LAUNCH = True
BLOCK_M = 64
PREVIOUS_HSA_GRID_Z = 80


def trace(message: str) -> None:
    os.write(2, (message + "\n").encode())


def expected_grid_z(m: int) -> int:
    return (m + BLOCK_M - 1) // BLOCK_M


def tensor_nbytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def resolve_n_loop_num(size_n: int, requested: int) -> int:
    if requested == 0:
        return 0
    if requested not in (1, 2, 4):
        raise ValueError(f"N_LOOP_NUM must be 0, 1, 2, or 4; got {requested}")
    block_n = 128
    if size_n % (block_n * requested) == 0:
        return requested
    for candidate in (4, 2, 1):
        if candidate <= requested and size_n % (block_n * candidate) == 0:
            return candidate
    for candidate in (1, 2, 4):
        if size_n % (block_n * candidate) == 0:
            return candidate
    raise ValueError(f"N={size_n} is not divisible by 128, 256, or 512")


def tensor_to_cuda(tensor: torch.Tensor, *, dtype: torch.dtype | None = None) -> torch.Tensor:
    if dtype is not None:
        tensor = tensor.to(dtype)
    return tensor.cuda().contiguous()


def unpack_saved_obj(path: str):
    saved = torch.load(path, map_location="cpu")

    if isinstance(saved, dict):
        input_tensor = saved.get("input", saved.get("a0", saved.get("input_tensor")))
        a_scale = saved.get("a_scale", saved.get("a1", saved.get("input_scale")))
        b_qweight = saved.get("b_qweight", saved.get("b0", saved.get("weight")))
        b_scale = saved.get("b_scale", saved.get("b1", saved.get("weight_scale")))
        output = saved.get("output", saved.get("out"))
        m_indices = saved.get("m_indices")
        if any(x is None for x in (input_tensor, a_scale, b_qweight, b_scale, output, m_indices)):
            raise ValueError(
                f"{path}: dict must contain input/a_scale/b_qweight/b_scale/output/m_indices"
            )
        return input_tensor, a_scale, b_qweight, b_scale, output, m_indices

    if not isinstance(saved, (tuple, list)):
        raise TypeError(f"{path}: expected tuple/list/dict, got {type(saved)}")

    if len(saved) == 6:
        # Expected new format:
        # (input, a_scale, b_qweight, b_scale, output, m_indices)
        return saved

    if len(saved) == 4:
        raise ValueError(
            f"{path}: only 4 tensors found (input, a_scale, output, m_indices). "
            "Need updated file with b_qweight and b_scale."
        )

    raise ValueError(f"{path}: unsupported tuple/list length {len(saved)}")


def load_case(tag: str, path: str) -> tuple[str, int, dict]:
    input_cpu, a_scale_cpu, b_qweight_cpu, b_scale_cpu, output_cpu, m_indices_cpu = unpack_saved_obj(path)

    if input_cpu.dim() != 2:
        raise ValueError(f"{path}: input must be [M,K], got {tuple(input_cpu.shape)}")
    if b_qweight_cpu.dim() != 6:
        raise ValueError(f"{path}: b_qweight must be packed 6-D, got {tuple(b_qweight_cpu.shape)}")
    if output_cpu.dim() != 2:
        raise ValueError(f"{path}: output must be [M,N], got {tuple(output_cpu.shape)}")

    input_tensor = tensor_to_cuda(input_cpu)
    a_scale = tensor_to_cuda(a_scale_cpu, dtype=torch.float32)
    b_qweight = tensor_to_cuda(b_qweight_cpu)
    b_scale = tensor_to_cuda(b_scale_cpu, dtype=torch.float32)
    output = torch.empty(tuple(output_cpu.shape), device="cuda", dtype=torch.bfloat16)
    m_indices = tensor_to_cuda(m_indices_cpu, dtype=torch.int32)

    m = int(input_tensor.shape[0])
    n = int(output.shape[-1])
    if int(m_indices.numel()) != m:
        raise ValueError(f"{path}: m_indices length {m_indices.numel()} != M {m}")

    n_loop_num = resolve_n_loop_num(n, N_LOOP_NUM)
    case = {
        "input": input_tensor,
        "b_qweight": b_qweight,
        "output": output,
        "a_scale": a_scale,
        "b_scale": b_scale,
        "m_indices": m_indices,
    }
    return tag, n_loop_num, case


def clone_case(case: dict) -> dict:
    return {
        name: tensor.clone().contiguous()
        for name, tensor in case.items()
    }


def case_shape_summary(case: dict) -> tuple[int, int, int]:
    m = int(case["input"].shape[0])
    k = int(case["input"].shape[1])
    n = int(case["output"].shape[1])
    return m, n, k


def case_m_indices_summary(case: dict) -> tuple[int, int, int]:
    m_indices = case["m_indices"]
    valid = m_indices[m_indices >= 0]
    valid_count = int(valid.numel())
    pad_count = int((m_indices == -1).sum().item())
    max_expert = int(valid.max().item()) if valid_count else -1
    return valid_count, pad_count, max_expert


def describe_case(tag: str, n_loop_num: int, case: dict) -> str:
    m, n, k = case_shape_summary(case)
    valid_count, pad_count, max_expert = case_m_indices_summary(case)
    grid_z = expected_grid_z(m)
    candidate = " MATCH_PREVIOUS_HSA_GRID_Z80" if grid_z == PREVIOUS_HSA_GRID_Z else ""
    return (
        f"tag={tag} M={m} N={n} K={k} grid_z={grid_z} "
        f"valid={valid_count} pad={pad_count} max_expert={max_expert} "
        f"n_loop={n_loop_num}{candidate}"
    )


def trace_tensor_range(tag: str, name: str, tensor: torch.Tensor) -> None:
    start = tensor.data_ptr()
    size = tensor_nbytes(tensor)
    end = start + size
    trace(
        "TRACE tensor "
        f"tag={tag} name={name} ptr=0x{start:x} end=0x{end:x} bytes={size} "
        f"shape={tuple(tensor.shape)} dtype={tensor.dtype} "
        f"element_size={tensor.element_size()} contiguous={tensor.is_contiguous()}"
    )


def trace_case_tensors(tag: str, n_loop_num: int, case: dict) -> None:
    trace("TRACE allocated " + describe_case(tag, n_loop_num, case))
    for name in ("input", "output", "b_qweight", "a_scale", "b_scale", "m_indices"):
        trace_tensor_range(tag, name, case[name])


def print_case_summary(tag: str, path: str, n_loop_num: int, case: dict) -> None:
    m_indices = case["m_indices"]
    valid = m_indices[m_indices >= 0]
    print(
        f"\nCASE {tag} from {path}: "
        f"input={tuple(case['input'].shape)} "
        f"b_qweight={tuple(case['b_qweight'].shape)} "
        f"output={tuple(case['output'].shape)} "
        f"a_scale={tuple(case['a_scale'].shape)} "
        f"b_scale={tuple(case['b_scale'].shape)} "
        f"m_indices_min={int(m_indices.min().item())} "
        f"m_indices_max={int(m_indices.max().item())} "
        f"valid_count={int(valid.numel())} "
        f"pad_count={int((m_indices == -1).sum().item())} "
        f"mode={MODE} n_loop_num={n_loop_num}",
        flush=True,
    )


def call_contiguous_marlin(case: dict, n_loop_num: int) -> None:
    torch.ops.deep_gemm.m_grouped_fp8_gemm_nt_contiguous_marlin(
        case["input"],
        case["b_qweight"],
        case["output"],
        case["a_scale"],
        case["b_scale"],
        case["m_indices"],
        MODE,
        n_loop_num,
    )


def launch(tag: str, n_loop_num: int, case: dict, phase: str, round_idx: int, launch_idx: int) -> None:
    if TRACE_EVERY_LAUNCH:
        trace(f"TRACE launch={launch_idx} phase={phase} round={round_idx} {describe_case(tag, n_loop_num, case)}")
    call_contiguous_marlin(case, n_loop_num)


def discover_saved_case_pairs() -> list[tuple[str, str, str]]:
    pairs = []
    for gemm1_path in sorted(Path(".").glob("gemm1_input*.pt")):
        suffix = gemm1_path.name.removeprefix("gemm1_input")
        gemm2_path = Path(f"gemm2_input{suffix}")
        if not gemm2_path.is_file():
            print(f"skip {gemm1_path.name}: missing {gemm2_path.name}", flush=True)
            continue
        case_name = suffix.removesuffix(".pt").lstrip("_") or "base"
        pairs.append((case_name, str(gemm1_path), str(gemm2_path)))
    return pairs


def main() -> None:
    cases = []
    saved_pairs = discover_saved_case_pairs()
    for case_name, gemm1_path, gemm2_path in saved_pairs:
        for tag, path in (("gemm1", gemm1_path), ("gemm2", gemm2_path)):
            full_tag = f"{case_name}:{tag}"
            loaded_tag, n_loop_num, case = load_case(full_tag, path)
            print_case_summary(loaded_tag, path, n_loop_num, case)
            for repeat_idx in range(REPEAT_SAVED_PAIRS):
                repeated_tag = f"{loaded_tag}:repeat{repeat_idx}"
                repeated_case = clone_case(case) if CLONE_REPEATED_CASES else case
                trace_case_tensors(repeated_tag, n_loop_num, repeated_case)
                cases.append((repeated_tag, n_loop_num, repeated_case))

    if not cases:
        raise FileNotFoundError(
            "No saved input case pairs found. Expected gemm1_input*.pt and matching gemm2_input*.pt"
        )

    print(
        f"\nsaved real-input repro: pairs={len(saved_pairs)}, kernels={len(cases)}, "
        f"repeat_saved_pairs={REPEAT_SAVED_PAIRS}, clone_repeated_cases={CLONE_REPEATED_CASES}, "
        f"warmup={WARMUP_ITERS}, stress_rounds={STRESS_ROUNDS}, "
        f"trace_every_launch={TRACE_EVERY_LAUNCH}",
        flush=True,
    )

    launch_idx = 0
    for tag, n_loop_num, case in cases:
        for warmup_idx in range(WARMUP_ITERS):
            launch(tag, n_loop_num, case, "warmup", warmup_idx, launch_idx)
            launch_idx += 1
    torch.cuda.synchronize()
    print("warmup PASS", flush=True)

    for round_idx in range(STRESS_ROUNDS):
        if round_idx % 100 == 0:
            print(f"stress_round={round_idx}/{STRESS_ROUNDS}", flush=True)
        for tag, n_loop_num, case in cases:
            if round_idx % 100 == 0:
                print(f"  run {tag}", flush=True)
            launch(tag, n_loop_num, case, "stress", round_idx, launch_idx)
            launch_idx += 1
        torch.cuda.synchronize()

    print("ALL PASS", flush=True)


if __name__ == "__main__":
    main()
