import argparse
import math
import random
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.multiprocessing as mp

# Repo checkout shadows pip-installed ``deepgemm`` when cwd or PYTHONPATH includes it:
# local ``deepgemm/`` has no ``op*.so``. Prefer wheel / site-packages.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_rp = str(_REPO_ROOT)
while _rp in sys.path:
    sys.path.remove(_rp)
if Path.cwd().resolve() == _REPO_ROOT and "" in sys.path:
    sys.path.remove("")

from deepgemm.m_group_gemm import m_grouped_i8_gemm_nt_contiguous


NUM_EXPERTS = 32
OUT_FEATURES = 3072
IN_FEATURES = [3072, 1536]

N_TILE = 16
K_TILE = 16

DEFAULT_POOL_SIZE = 64
REGEN_COUNT = 16
REGEN_EVERY = 600
VALIDATE_EVERY = 120
REPORT_EVERY = 10

M_CANDIDATES = [
    32,
    48,
    64,
    96,
    128,
    192,
    256,
    320,
    384,
    512,
    640,
    768,
    1024,
    1280,
    1536,
    1792,
    2048,
    2304,
    2560,
    2816,
    3072,
    3328,
    3584,
    3840,
    4096,
]

PATTERNS = [
    "uniform",
    "random",
    "power_law",
    "reverse_power_law",
    "single_hot",
    "two_hot",
    "bell_curve",
    "bimodal",
    "alternating",
    "step",
]
PATTERN_WEIGHTS = [10, 14, 14, 10, 13, 10, 8, 8, 7, 6]

RANGE_MODES = ["single", "few", "quarter", "half", "three_quarter", "all", "arbitrary"]
RANGE_WEIGHTS = [8, 14, 12, 12, 10, 8, 36]


def _proportional(n: int, extra: int, weights: List[float]) -> List[int]:
    total_w = sum(weights)
    exact = [extra * w / total_w for w in weights]
    floored = [int(e) for e in exact]
    rem = extra - sum(floored)
    order = sorted(range(n), key=lambda i: -(exact[i] - floored[i]))
    for j in range(rem):
        floored[order[j]] += 1
    return floored


def make_counts(n_active: int, m: int, pattern: str, rng: random.Random) -> List[int]:
    assert m >= n_active
    base = [1] * n_active
    extra = m - n_active
    if extra == 0:
        return base

    if pattern == "uniform":
        per, rem = divmod(extra, n_active)
        add = [per + (1 if i < rem else 0) for i in range(n_active)]

    elif pattern == "random":
        w = [rng.random() + 0.05 for _ in range(n_active)]
        add = _proportional(n_active, extra, w)

    elif pattern == "power_law":
        alpha = rng.uniform(0.8, 2.5)
        w = [1.0 / (i + 1) ** alpha for i in range(n_active)]
        add = _proportional(n_active, extra, w)

    elif pattern == "reverse_power_law":
        alpha = rng.uniform(0.8, 2.5)
        w = [1.0 / (n_active - i) ** alpha for i in range(n_active)]
        add = _proportional(n_active, extra, w)

    elif pattern == "single_hot":
        hot = rng.randint(0, n_active - 1)
        frac = rng.uniform(0.70, 0.95)
        hot_cnt = int(extra * frac)
        rest = extra - hot_cnt
        add = [0] * n_active
        add[hot] = hot_cnt
        if rest > 0:
            others = [i for i in range(n_active) if i != hot]
            if others:
                sub = _proportional(len(others), rest, [1.0] * len(others))
                for j, o in enumerate(others):
                    add[o] = sub[j]
            else:
                add[hot] += rest

    elif pattern == "two_hot":
        if n_active >= 2:
            h1, h2 = rng.sample(range(n_active), 2)
            lo = max(0, int(extra * 0.35))
            hi = min(extra, int(extra * 0.65))
            s1 = rng.randint(lo, max(lo, hi))
            add = [0] * n_active
            add[h1] = s1
            add[h2] = extra - s1
        else:
            add = [extra]

    elif pattern == "bell_curve":
        mid = (n_active - 1) / 2.0
        sigma = max(0.5, n_active / 4.0)
        w = [math.exp(-0.5 * ((i - mid) / sigma) ** 2) + 0.01 for i in range(n_active)]
        add = _proportional(n_active, extra, w)

    elif pattern == "bimodal":
        p1 = max(0, n_active // 4)
        p2 = min(n_active - 1, 3 * n_active // 4)
        sigma = max(0.5, n_active / 8.0)
        w = [
            math.exp(-0.5 * ((i - p1) / sigma) ** 2)
            + math.exp(-0.5 * ((i - p2) / sigma) ** 2)
            + 0.01
            for i in range(n_active)
        ]
        add = _proportional(n_active, extra, w)

    elif pattern == "alternating":
        ratio = rng.uniform(2.0, 6.0)
        w = [ratio if i % 2 == 0 else 1.0 for i in range(n_active)]
        add = _proportional(n_active, extra, w)

    elif pattern == "step":
        half = max(1, n_active // 2)
        ratio = rng.uniform(2.0, 6.0)
        w = [ratio if i < half else 1.0 for i in range(n_active)]
        add = _proportional(n_active, extra, w)

    else:
        per, rem = divmod(extra, n_active)
        add = [per + (1 if i < rem else 0) for i in range(n_active)]

    return [base[i] + add[i] for i in range(n_active)]


def make_m_indices(
    m: int, s: int, e: int, pattern: str, rng: random.Random, device: torch.device
) -> torch.Tensor:
    n_active = e - s + 1
    counts = make_counts(n_active, m, pattern, rng)
    indices: List[int] = []
    for i, cnt in enumerate(counts):
        indices.extend([s + i] * cnt)
    assert len(indices) == m
    return torch.tensor(indices, dtype=torch.int32, device=device)


def random_pattern(rng: random.Random) -> str:
    return rng.choices(PATTERNS, weights=PATTERN_WEIGHTS, k=1)[0]


def random_expert_range(rng: random.Random) -> Tuple[int, int]:
    mode = rng.choices(RANGE_MODES, weights=RANGE_WEIGHTS, k=1)[0]

    if mode == "single":
        s = rng.randint(0, NUM_EXPERTS - 1)
        return s, s
    elif mode == "few":
        n = rng.randint(2, 5)
        s = rng.randint(0, NUM_EXPERTS - n)
        return s, s + n - 1
    elif mode == "quarter":
        s = rng.randint(0, NUM_EXPERTS - 8)
        return s, s + 7
    elif mode == "half":
        s = rng.randint(0, NUM_EXPERTS - 16)
        return s, s + 15
    elif mode == "three_quarter":
        s = rng.randint(0, NUM_EXPERTS - 24)
        return s, s + 23
    elif mode == "all":
        return 0, NUM_EXPERTS - 1
    else:  # arbitrary
        s = rng.randint(0, NUM_EXPERTS - 2)
        e = rng.randint(s + 1, NUM_EXPERTS - 1)
        return s, e


def random_m(n_active: int, rng: random.Random) -> int:
    valid = [v for v in M_CANDIDATES if v >= n_active]
    if not valid:
        return max(n_active, M_CANDIDATES[-1])
    return rng.choice(valid)


@dataclass
class PoolEntry:
    x: torch.Tensor  # (m, in_f)           int8
    x_scale: torch.Tensor  # (m, 1)              float32
    m_indices: torch.Tensor  # (m,)                int32，升序
    out: torch.Tensor  # (m, OUT_FEATURES)   bfloat16，原地写入
    m: int
    in_f: int
    s: int
    e: int
    n_active: int
    pattern: str


def build_pool_entry(device: torch.device, rng: random.Random) -> PoolEntry:
    in_f = rng.choice(IN_FEATURES)
    s, e = random_expert_range(rng)
    n_active = e - s + 1
    m = random_m(n_active, rng)
    pattern = random_pattern(rng)

    x = torch.randint(-128, 127, (m, in_f), dtype=torch.int8, device=device)
    x_scale = torch.randn(m, 1, dtype=torch.float32, device=device)
    m_indices = make_m_indices(m, s, e, pattern, rng, device)
    out = torch.empty(m, OUT_FEATURES, dtype=torch.bfloat16, device=device)

    return PoolEntry(
        x=x,
        x_scale=x_scale,
        m_indices=m_indices,
        out=out,
        m=m,
        in_f=in_f,
        s=s,
        e=e,
        n_active=n_active,
        pattern=pattern,
    )


def build_pool(size: int, device: torch.device, rng: random.Random) -> List[PoolEntry]:
    return [build_pool_entry(device, rng) for _ in range(size)]


def make_weight_banks(
    device: torch.device,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    weight_banks: Dict[int, torch.Tensor] = {}
    wscale_banks: Dict[int, torch.Tensor] = {}
    n_outer = OUT_FEATURES // N_TILE
    for in_f in IN_FEATURES:
        out_cols = in_f * N_TILE
        weight_banks[in_f] = torch.randint(
            -128,
            127,
            (NUM_EXPERTS, n_outer, out_cols),
            dtype=torch.int8,
            device=device,
        )
        wscale_banks[in_f] = torch.randn(
            NUM_EXPERTS,
            OUT_FEATURES,
            dtype=torch.float32,
            device=device,
        )
    return weight_banks, wscale_banks


def worker_continuous(
    rank: int,
    device_id: int,
    duration: int,
    pool_size: int,
    result_queue: mp.Queue,
    stop_event,
) -> None:
    device = torch.device(f"cuda:{device_id}")
    torch.cuda.set_device(device)

    rng = random.Random(rank * 0x9E3779B9 ^ 0xDEADC0DE)

    weight_banks, wscale_banks = make_weight_banks(device)

    pool: List[PoolEntry] = build_pool(pool_size, device, rng)

    total_calls: int = 0
    total_tokens: int = 0
    total_errors: int = 0
    pattern_hits: Dict[str, int] = {p: 0 for p in PATTERNS}
    nactive_hist: Dict[int, int] = {}
    fail_details: List[dict] = []

    t_start = time.time()
    t_last_report = t_start
    pool_idx = 0

    while True:
        if stop_event.is_set():
            break
        if 0 < duration <= (time.time() - t_start):
            break

        entry = pool[pool_idx % pool_size]
        pool_idx += 1

        try:
            m_grouped_i8_gemm_nt_contiguous(
                (entry.x, entry.x_scale),
                (weight_banks[entry.in_f], wscale_banks[entry.in_f]),
                entry.out,
                entry.m_indices,
            )

            if entry.out.shape != (entry.m, OUT_FEATURES):
                raise AssertionError(
                    f"out.shape 异常：expected ({entry.m}, {OUT_FEATURES}), "
                    f"got {tuple(entry.out.shape)}"
                )
            if entry.out.dtype != torch.bfloat16:
                raise AssertionError(
                    f"out.dtype 异常：expected bfloat16, got {entry.out.dtype}"
                )

            total_calls += 1
            total_tokens += entry.m
            pattern_hits[entry.pattern] = pattern_hits.get(entry.pattern, 0) + 1
            nactive_hist[entry.n_active] = nactive_hist.get(entry.n_active, 0) + 1

        except Exception:
            total_errors += 1
            if len(fail_details) < 40:
                fail_details.append(
                    {
                        "call_id": total_calls,
                        "m": entry.m,
                        "in_f": entry.in_f,
                        "s": entry.s,
                        "e": entry.e,
                        "n_active": entry.n_active,
                        "pattern": entry.pattern,
                        "tb": traceback.format_exc(),
                    }
                )

        if total_calls > 0 and total_calls % VALIDATE_EVERY == 0:
            torch.cuda.synchronize(device)
            try:
                nan_n = int(torch.isnan(entry.out).sum())
                inf_n = int(torch.isinf(entry.out).sum())
                if nan_n or inf_n:
                    total_errors += 1
                    if len(fail_details) < 40:
                        fail_details.append(
                            {
                                "call_id": total_calls,
                                "m": entry.m,
                                "in_f": entry.in_f,
                                "s": entry.s,
                                "e": entry.e,
                                "n_active": entry.n_active,
                                "pattern": entry.pattern,
                                "tb": f"NaN={nan_n}, Inf={inf_n} in out",
                            }
                        )
            except Exception:
                pass

        if pool_idx % REGEN_EVERY == 0:
            torch.cuda.synchronize(device)
            idxs = rng.sample(range(pool_size), min(REGEN_COUNT, pool_size))
            for idx in idxs:
                pool[idx] = build_pool_entry(device, rng)
            n_outer = OUT_FEATURES // N_TILE
            for in_f in IN_FEATURES:
                out_cols = in_f * N_TILE
                weight_banks[in_f] = torch.randint(
                    -128,
                    127,
                    (NUM_EXPERTS, n_outer, out_cols),
                    dtype=torch.int8,
                    device=device,
                )
                wscale_banks[in_f].normal_()

        now = time.time()
        if now - t_last_report >= REPORT_EVERY:
            elapsed = now - t_start
            kps = total_calls / max(elapsed, 1e-9)
            tps = total_tokens / max(elapsed, 1e-9)
            print(
                f"  [GPU {device_id:>2}] "
                f"{elapsed:>6.0f}s | "
                f"calls={total_calls:>9,} ({kps:>8.1f}/s) | "
                f"tokens={total_tokens / 1e6:>8.2f}M "
                f"({tps / 1e6:>6.2f}M tok/s) | "
                f"err={total_errors}",
                flush=True,
            )
            t_last_report = now

    torch.cuda.synchronize(device)
    elapsed = time.time() - t_start

    result_queue.put(
        {
            "rank": rank,
            "device": device_id,
            "total_calls": total_calls,
            "total_tokens": total_tokens,
            "total_errors": total_errors,
            "pattern_hits": pattern_hits,
            "nactive_hist": nactive_hist,
            "fail_details": fail_details,
            "elapsed": elapsed,
            "mem_peak_mb": torch.cuda.max_memory_allocated(device) / 1024**2,
        }
    )


def print_final_report(results: List[dict]) -> bool:
    sep = "═" * 80
    print(f"\n{sep}")
    print("  最终汇总报告  —  m_grouped_i8_gemm_nt_contiguous")
    print(sep)

    total_calls = sum(r["total_calls"] for r in results)
    total_errors = sum(r["total_errors"] for r in results)
    total_tokens = sum(r["total_tokens"] for r in results)
    all_ok = total_errors == 0

    for r in results:
        status = "✓" if r["total_errors"] == 0 else f"✗ {r['total_errors']} ERR"
        elapsed = max(r["elapsed"], 1)
        kps = r["total_calls"] / elapsed
        print(
            f"  GPU {r['device']:>2}  [{status:<13}]  "
            f"calls={r['total_calls']:>9,}  ({kps:>8.0f}/s)  "
            f"tokens={r['total_tokens'] / 1e6:>8.2f}M  "
            f"peak_mem={r['mem_peak_mb']:>7.0f} MB"
        )

    print(
        f"\n  全局合计：calls={total_calls:,}  "
        f"tokens={total_tokens / 1e6:.2f}M  "
        f"errors={total_errors}"
    )

    agg_pat: Dict[str, int] = {}
    for r in results:
        for p, cnt in r["pattern_hits"].items():
            agg_pat[p] = agg_pat.get(p, 0) + cnt

    print(f"\n  专家 token 分配模式分布 (10 种)：")
    for p in PATTERNS:
        cnt = agg_pat.get(p, 0)
        pct = cnt / max(total_calls, 1) * 100
        bar = "█" * int(pct / 1.5)
        print(f"    {p:<22}  {cnt:>9,}  ({pct:>5.1f}%)  {bar}")

    agg_na: Dict[int, int] = {}
    for r in results:
        for na, cnt in r["nactive_hist"].items():
            agg_na[na] = agg_na.get(na, 0) + cnt

    print(f"\n  活跃 expert 数 (n_active) 分布：")
    buckets = {
        "1": range(1, 2),
        "2-5": range(2, 6),
        "6-8": range(6, 9),
        "9-16": range(9, 17),
        "17-24": range(17, 25),
        "25-31": range(25, 32),
        "32": range(32, 33),
    }
    for label, rng_obj in buckets.items():
        cnt = sum(agg_na.get(na, 0) for na in rng_obj)
        pct = cnt / max(total_calls, 1) * 100
        bar = "█" * int(pct / 1.5)
        print(f"    n_active {label:<6}  {cnt:>9,}  ({pct:>5.1f}%)  {bar}")

    print(f"\n  权重 bank layout（已预生成为 tile_permute 后的 shape）：")
    for in_f in IN_FEATURES:
        n_o = OUT_FEATURES // N_TILE
        oc = in_f * N_TILE
        print(
            f"    in_f={in_f:<4}  shape=({NUM_EXPERTS}, {n_o}, {oc})  "
            f"[N_TILE={N_TILE}, K_TILE={K_TILE}]"
        )

    if not all_ok:
        print(f"\n{'─' * 80}")
        print("  失败详情（最多 5 条/GPU）：")
        for r in results:
            if not r["fail_details"]:
                continue
            print(f"\n  ── GPU {r['device']} ──")
            for item in r["fail_details"][:5]:
                print(
                    f"    call_id={item['call_id']}  "
                    f"m={item['m']}  in_f={item['in_f']}  "
                    f"experts=[{item['s']},{item['e']}]  "
                    f"n_active={item['n_active']}  "
                    f"pattern={item['pattern']}"
                )
                lines = str(item["tb"]).strip().splitlines()
                for ln in lines[-6:]:
                    print(f"      {ln}")

    print(f"\n  结论：{'ALL PASSED ✓' if all_ok else 'FAILED ✗'}")
    print(f"{sep}\n")
    return all_ok


def main():
    parser = argparse.ArgumentParser(
        description="8-GPU 持续压力测试 m_grouped_i8_gemm_nt_contiguous"
    )
    parser.add_argument(
        "--gpus",
        default="0,1,2,3,4,5,6,7",
        help="逗号分隔的 GPU id（默认 0-7）",
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=300,
        help="运行时长（秒），0 = 无限运行（Ctrl-C 停止），默认 300",
    )
    parser.add_argument(
        "--pool-size",
        type=int,
        default=DEFAULT_POOL_SIZE,
        help=f"每卡 tensor 池大小（默认 {DEFAULT_POOL_SIZE}）",
    )
    args = parser.parse_args()

    device_ids = [int(x) for x in args.gpus.split(",")]
    avail = torch.cuda.device_count()
    for d in device_ids:
        if d >= avail:
            print(f"[ERROR] cuda:{d} 不可用（系统共 {avail} 张 GPU）")
            sys.exit(1)

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    stop_event = ctx.Event()

    sep = "═" * 80
    dur_str = "无限运行（Ctrl-C 停止）" if args.duration == 0 else f"{args.duration}s"

    print(sep)
    print(f"  m_grouped_i8_gemm_nt_contiguous  ──  8-GPU 持续压力测试")
    print(f"  GPUs       : {device_ids}")
    print(f"  运行时长   : {dur_str}")
    print(f"  Pool 大小  : {args.pool_size} entries/GPU")
    print(
        f"  分配模式   : {len(PATTERNS)} 种  ×  expert range 策略 "
        f"{len(RANGE_MODES)} 种"
    )
    print(f"  M 范围     : {M_CANDIDATES[0]} ~ {M_CANDIDATES[-1]}")
    print(
        f"  权重 shape : 已预生成为 permuted layout "
        f"(E, {OUT_FEATURES // N_TILE}, in_f×{N_TILE})"
    )
    print(
        f"  REGEN_EVERY={REGEN_EVERY}  VALIDATE_EVERY={VALIDATE_EVERY}  "
        f"REPORT_EVERY={REPORT_EVERY}s"
    )
    print(sep)
    print()

    procs = []
    for rank, dev_id in enumerate(device_ids):
        p = ctx.Process(
            target=worker_continuous,
            args=(rank, dev_id, args.duration, args.pool_size, queue, stop_event),
        )
        p.start()
        procs.append(p)

    try:
        for p in procs:
            p.join()
    except KeyboardInterrupt:
        print("\n[主进程] 收到 Ctrl-C，通知所有 worker 停止...")
        stop_event.set()
        for p in procs:
            p.join(timeout=30)
        for p in procs:
            if p.is_alive():
                p.terminate()

    results = []
    while not queue.empty():
        results.append(queue.get_nowait())
    results.sort(key=lambda r: r["rank"])

    if results:
        ok = print_final_report(results)
        sys.exit(0 if ok else 1)
    else:
        print("[WARN] 没有收到任何 worker 的结果，可能被强制终止。")
        sys.exit(1)


if __name__ == "__main__":
    main()
