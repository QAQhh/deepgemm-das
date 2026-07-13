import torch

from deepgemm import m_grouped_i8_gemm_nt_masked, marlin_i8_masked_weight
from masked_w8a8_int8_common import (
    check_w8a8_precision,
    generate_m_grouped_masked_w8a8,
    iter_masked_w8a8_int8_cases,
    quantize_activation,
    torch_gemm,
)

SHUFFLE_UNIQUE = 0


def run_masked_w8a8_int8_non_shuffle_unique():
    out_dtype = torch.bfloat16
    for num_groups, m, expected_m_per_group, n, k in iter_masked_w8a8_int8_cases():
        hidden_states, weight, w_scale, masked_m, d = generate_m_grouped_masked_w8a8(
            m=m,
            n=n,
            k=k,
            num_groups=num_groups,
            expected_m_per_group=expected_m_per_group,
            out_dtype=out_dtype,
        )
        q_a, a_scale = quantize_activation(hidden_states)
        ref_d = torch_gemm(q_a, weight.to(torch.int32), a_scale, w_scale, output_dtype=out_dtype)

        packed_weight = marlin_i8_masked_weight(
            weight,
            shuffle_unique=SHUFFLE_UNIQUE,
            low_memory=True,
        )
        a = [q_a, a_scale]
        b = [packed_weight, w_scale]
        launch_expected_m_per_group = int(masked_m.max().item())

        m_grouped_i8_gemm_nt_masked(
            a,
            b,
            d,
            masked_m,
            launch_expected_m_per_group,
            shuffle_unique=SHUFFLE_UNIQUE,
        )
        torch.cuda.synchronize()

        ok = check_w8a8_precision(ref_d, d, masked_m)
        if not ok:
            raise AssertionError(
                f"W8A8 masked precision check failed: M={m}, N={n}, K={k}"
            )
        print(
            f"W8A8 masked int8 non_shuffle_unique passed: "
            f"M={m}, N={n}, K={k}, shuffle_unique={SHUFFLE_UNIQUE}"
        )


def test_m_grouped_gemm_masked_w8a8_non_shuffle_unique():
    run_masked_w8a8_int8_non_shuffle_unique()


if __name__ == "__main__":
    run_masked_w8a8_int8_non_shuffle_unique()
