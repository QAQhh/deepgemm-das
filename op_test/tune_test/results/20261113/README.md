# Masked INT8 tuning, 2026-11-13

Source: `791bbe35757acebea1bb5bc6d6f1fb8875078550`, branch `fp8/int8_opt`.
This run tunes INT8 only. FP8 kernels and kernel source code are unchanged.

| Host | Architecture | Physical GPU | CU | Candidates | Cases |
| --- | --- | ---: | ---: | --- | ---: |
| 10.16.1.65 | gfx936 | 3 | 80 | 1000, 1001 | 714 |
| 10.16.1.19 | gfx938 | 1 | 64 | 1000, 1001, 1002 | 714 |
| 10.16.1.27 | gfx938 | 2 | 72 | 1000, 1001, 1002 | 714 |

Actual device properties, source SHA256 values, measurement coverage and winner counts are in `manifest.json`. The gfx936 CSV CU value is the original tuner's sentinel 0; the physical device has 80 CU. gfx938 tables use independent `_CU64` and `_CU72` suffixes. The unsuffixed gfx938 fallback is unchanged.

## Sweep and selection

All combinations from `masked_cases.yml` were tested: E = 8, 9, 16, 18, 28, 32, 56; (N,K) = (4096,2048), (4096,4096), (4096,6144), (6144,2048), (2048,6144), (6144,1024); expected M = 1, 2, 4, 6, 8, 14, 16, 32, 56, 64, 84, 112, 128, 256, 512, 1024, 2048. Allocated M=2048, `hipc_pair32`, `shuffle_unique=0`, warmup 8 ms, measurement 40 ms, three repeats per candidate.

Each `*_best.csv` contains all candidate median latencies and the winning mode for 714 combinations. The 42 expert-specific JSON files per device select the minimum median latency for each case. Six shape-level files and DEFAULT follow the original tuner's majority aggregation rule; they are aggregated choices rather than independent global optimum measurements. Each device generates 49 files, 147 total. Small timing differences may reflect measurement noise; no minimum improvement threshold is applied.

Validation recomputes each median from raw measurements, checks finite positive timings and exact case/mode/repeat coverage, and verifies every expert-specific JSON selection. Emitted files are compared byte-for-byte with the production copies before commit.

| Device | MODE 1000 wins | MODE 1001 wins | MODE 1002 wins | Measurements |
| --- | ---: | ---: | ---: | ---: |
| gfx936 CU80 | 50 | 664 | excluded | 4,284 |
| gfx938 CU64 | 26 | 687 | 1 | 6,426 |
| gfx938 CU72 | 50 | 660 | 4 | 6,426 |

Total: 2,142 case winners and 17,136 measurements. The parallel run and validation completed within one hour.

## Build and correctness

The requested `op_test/tune_test/tune_w8a8_int8.py` is used unchanged. To avoid a full-library rebuild, a small PyTorch extension builds the current BM64/BM128/BM256 headers, with modes 1000/1001/1002 respectively. A runtime adapter supplies those launches and equivalent pair32 weight packing to the original tuner. Timing, masks, sweep, CSV writing and JSON aggregation remain in the original tuner. This measures the candidate kernel launches; it does not measure full dispatcher overhead.

The hosts use clang 18 / PyTorch 2.9.0 on gfx936 and clang 22 / PyTorch 2.11.0 on gfx938. Build flags: `-O3 -w -mllvm -support-768-vgprs=true -mllvm -amdgpu-early-inline-all=true -mllvm -amdgpu-function-calls=false`. Snapshot transformations adapt host-side PyTorch launch-check macros and HIP device-property API spelling. Original header hashes agree across all three builds. The 64CU wrapper also supplies the HIP launch-check macro alias needed by its PyTorch headers. Exact build adapters are in `reproduce/`.

All included candidates pass a small exact BF16 preflight test with unequal masks and unchanged-padding checks. Additional checks use E=2, M=2048, N=256, four K values 1024/2048/4096/6144, and all 17 expected M values: 136 combinations on gfx936 and 204 on each gfx938. This is sampled correctness validation, not exhaustive validation of every tuning tensor shape.

**gfx936 MODE 1002 is excluded because it fails correctness in this build/environment.** Failures occur with both M=272 and M=2048. A separate BM256 build using only the project's baseline optimization flags (`-O3 -w -mllvm -support-768-vgprs=true`) also fails. See `gfx936_mode1002_check_masks*.txt`; the root cause was not investigated in this tuning task. Modes 1000/1001 pass all additional checks. No BM256 candidate is selected by the generated gfx936 tables.

## Reproduction and artifacts

Full raw measurements, logs, copied tuner, build commands and source snapshots are retained outside Git under `/public2/home/fuzheng/workplace/benchmarks/tune_int8_20261113/{gfx936,gfx938_cu64,gfx938_cu72}/`. The corresponding container workspace prefix is `/home/fuzheng/workplace`. The 64CU machine ran in `fuzheng_opt` under `/tmp/tune93864_run` and its artifacts were copied back after completion; other devices used `fuzheng_deepgemm`.

The committed `*_tune.yml` files preserve original settings and run paths; adjust paths for replay. Copy the repository's original tuner plus the committed `masked_cases.yml` to a new RUN_ROOT. Set REPO_ROOT to the repository, RUN_ROOT to the new artifact directory, PYTORCH_NVCC to the absolute `reproduce/hipcc.sh` path, PYTORCH_ROCM_ARCH to the target architecture, MAX_JOBS=2, OMP_NUM_THREADS=8, and TUNE_GPU to the physical GPU index. Avoid remapping device IDs because the tuner also queries the physical GPU via the system monitor.

Build with `reproduce/build.py`, then run `reproduce/run.py --config <adjusted tune.yml>` and `reproduce/validate.py <RUN_ROOT>`. For gfx936 use `gfx936_build_extension.py` and `gfx936_run_supported.py`; for gfx938 64CU use `gfx938_cu64_build.py` and `gfx938_cu64_run.py`. The gfx938 extra correctness script is `check_gfx938.py`; gfx936 uses `gfx936_check_supported_shapes.py`. These scripts retain the exact adapters used for this run.
