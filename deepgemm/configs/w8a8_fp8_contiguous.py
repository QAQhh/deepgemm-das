from typing import Tuple


MARLIN_PREFILL_DOWN_BLOCK_M = 32
MARLIN_CONTIG_BLOCK_N = 128
DEFAULT_FP8_CONTIG_CONFIG = {"MODE": 64, "N_LOOP_NUM": 2}
LARGE_M_FP8_CONTIG_CONFIG = {"MODE": 64, "N_LOOP_NUM": 4}
FP8_CONTIG_NLOOP4_M_THRESHOLD = 8192 + 4096
VALID_FP8_CONTIG_BLOCK_M = (32, 64, 128)

FP8_CONTIG_HIPC_SMALL_M_THRESHOLD = 6400
FP8_CONTIG_HIPC_OPTIMIZED = (64, 256, 2)
FP8_CONTIG_HIPC_V75 = (128, 256, 4)


def select_fp8_contig_hipc_config(size_m: int) -> Tuple[int, int, int]:
    # Tuned on gfx938 for E=16, N=2048, K=4096 over 10 random token layouts.
    # Keep runtime overhead tiny: one padded-M comparison, no GPU sync or file IO.
    if int(size_m) <= FP8_CONTIG_HIPC_SMALL_M_THRESHOLD:
        return FP8_CONTIG_HIPC_OPTIMIZED
    return FP8_CONTIG_HIPC_V75
