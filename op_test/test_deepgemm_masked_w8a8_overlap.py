import math
import os
import subprocess
import sys
from pathlib import Path

PASS_MARKER = "W8A8_OVERLAP_PRECISION_PASS"


def _run_worker():
    import torch

    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root))
    sys.path.insert(1, str(Path(__file__).parent))
    from deepgemm import m_grouped_w8a8_gemm_nt_masked
    from deepgemm_marlin_quant import weight8bit_nt_kpack2_marlin2

    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    experts, max_m, size_n, size_k = 4, 128, 256, 128
    expected_m = 16
    masked_m = torch.tensor([0, 1, 64, 65], device="cuda", dtype=torch.int32)

    input_q = torch.randint(
        -16, 17, (experts, max_m, size_k), device="cuda", dtype=torch.int8
    )
    input_scale = torch.empty(
        (experts, max_m, 1), device="cuda", dtype=torch.float32
    ).uniform_(0.01, 0.05)
    weight = torch.randint(
        -16, 17, (experts, size_n, size_k), device="cuda", dtype=torch.int8
    )
    weight_scale = torch.empty(
        (experts, size_n, 1), device="cuda", dtype=torch.float32
    ).uniform_(0.01, 0.05)
    weight_marlin = weight8bit_nt_kpack2_marlin2(weight)

    overlap_out = torch.full(
        (experts, max_m, size_n),
        float("nan"),
        device="cuda",
        dtype=torch.bfloat16,
    )
    signal_slots = math.ceil(max_m / 64)
    signal = torch.zeros(experts * signal_slots, device="cuda", dtype=torch.int32)

    m_grouped_w8a8_gemm_nt_masked(
        (input_q, input_scale),
        (weight_marlin, weight_scale),
        overlap_out,
        masked_m,
        expected_m,
        enable_overlap=True,
        signal=signal,
    )
    torch.cuda.synchronize()

    for expert, valid_m in enumerate(masked_m.tolist()):
        if valid_m == 0:
            continue
        reference = input_q[expert, :valid_m].float() @ weight[expert].float().T
        reference = (
            reference * input_scale[expert, :valid_m] * weight_scale[expert].T
        ).to(torch.bfloat16)
        actual = overlap_out[expert, :valid_m]
        assert torch.allclose(reference, actual, rtol=1e-2, atol=1e-2)

    expected_signal = torch.tensor(
        [[0, 0], [1, 0], [1, 0], [1, 1]], device="cuda", dtype=torch.int32
    )
    assert torch.equal(signal.view(experts, signal_slots), expected_signal)
    print(PASS_MARKER)


def test_w8a8_masked_overlap_matches_reference():
    result = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--worker"],
        cwd=Path(__file__).resolve().parent,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=120,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0 and PASS_MARKER in output, output


if __name__ == "__main__":
    if "--worker" in sys.argv:
        _run_worker()
    else:
        test_w8a8_masked_overlap_matches_reference()
        print(PASS_MARKER)
