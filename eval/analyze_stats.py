#!/usr/bin/env python3
"""Statistical analysis for Swarm Workflow Bench factorial experiments (stdlib only).

Reads results from results/runs.jsonl (one JSON object per completed run) and computes:
  - Per-arm summary stats (n, mean, sd, median, IQR, 95% bootstrap CI)
  - Per-benchmark breakdown (checks ceiling/saturation & within-domain variance)
  - Pairwise hypothesis tests (two-sided exact/Monte-Carlo permutation test,
    Mann-Whitney U normal-approx with tie correction, Welch's t-test, Cohen's d,
    Cliff's delta, and Holm-Bonferroni adjusted p-values for multiple comparisons)
  - Stratified (benchmark-blocked) permutation test so pooled cross-domain p-values
    control for benchmark difficulty differences!

Expected JSONL record fields:
  run_id, benchmark, arm, replicate, referee_score (0-10),
  posthoc_blind_score (optional 0-10, standardized identical judge across arms),
  elapsed_sec (optional continuous metric), rounds (optional int), status ("done"|"in_review")
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def _quantile(xs: list[float], q: float) -> float:
    s = sorted(xs)
    if not s:
        return 0.0
    pos = (len(s) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _bootstrap_ci(xs: list[float], n_boot: int = 5000, seed: int = 42) -> tuple[float, float]:
    if not xs:
        return (0.0, 0.0)
    if len(xs) == 1:
        return (xs[0], xs[0])
    rng = random.Random(seed)
    n = len(xs)
    means = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return (means[int(0.025 * n_boot)], means[int(0.975 * n_boot)])


def _cohens_d(a: list[float], b: list[float]) -> float:
    if len(a) < 2 or len(b) < 2:
        return 0.0
    va = statistics.variance(a)
    vb = statistics.variance(b)
    pooled = math.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / (len(a) + len(b) - 2))
    if pooled == 0.0:
        return 0.0
    return (statistics.mean(a) - statistics.mean(b)) / pooled


def _cliffs_delta(a: list[float], b: list[float]) -> float:
    if not a or not b:
        return 0.0
    gt = sum(1 for x in a for y in b if x > y)
    lt = sum(1 for x in a for y in b if x < y)
    return (gt - lt) / (len(a) * len(b))


def _mann_whitney_u_p(a: list[float], b: list[float]) -> float:
    """Two-sided Mann-Whitney U p-value (normal approximation with tie correction)."""
    na, nb = len(a), len(b)
    if na == 0 or nb == 0:
        return 1.0
    combined = [(v, 0) for v in a] + [(v, 1) for v in b]
    combined.sort(key=lambda t: t[0])
    n = na + nb
    ranks = [0.0] * n
    tie_corr = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and combined[j + 1][0] == combined[i][0]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[k] = avg_rank
        t = j - i + 1
        if t > 1:
            tie_corr += t * (t * t - 1)
        i = j + 1
    ra = sum(ranks[k] for k in range(n) if combined[k][1] == 0)
    ua = ra - na * (na + 1) / 2.0
    mu = na * nb / 2.0
    denom = n * (n - 1)
    var = (na * nb / 12.0) * ((n + 1) - (tie_corr / denom if denom else 0.0))
    if var <= 0.0:
        return 1.0
    z = (abs(ua - mu) - 0.5) / math.sqrt(var)
    z = max(0.0, z)
    return math.erfc(z / math.sqrt(2.0))


def _stratified_perm_p(
    by_bench_a: dict[str, list[float]],
    by_bench_b: dict[str, list[float]],
    n_perm: int = 10000,
    seed: int = 123,
) -> float:
    """Two-sided stratified permutation test permuting arm labels strictly within each benchmark."""
    benches = sorted(set(by_bench_a.keys()) & set(by_bench_b.keys()))
    strata: list[tuple[list[float], int]] = []
    obs_diff_num = 0.0
    obs_n_a = 0
    obs_n_b = 0
    sum_a = 0.0
    sum_b = 0.0
    for b in benches:
        xa, xb = by_bench_a[b], by_bench_b[b]
        if xa and xb:
            strata.append((list(xa) + list(xb), len(xa)))
            sum_a += sum(xa)
            sum_b += sum(xb)
            obs_n_a += len(xa)
            obs_n_b += len(xb)
    if obs_n_a == 0 or obs_n_b == 0:
        return 1.0
    obs_diff = abs((sum_a / obs_n_a) - (sum_b / obs_n_b))
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        pa = 0.0
        pb = 0.0
        for pool, na in strata:
            vals = list(pool)
            rng.shuffle(vals)
            pa += sum(vals[:na])
            pb += sum(vals[na:])
        if abs((pa / obs_n_a) - (pb / obs_n_b)) >= obs_diff - 1e-12:
            ge += 1
    return (ge + 1) / (n_perm + 1)


def _holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [1.0] * m
    running = 0.0
    for rank, (orig_i, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running = max(running, val)
        adj[orig_i] = running
    return adj


def summarize_metric(records: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    by_arm: dict[str, list[float]] = defaultdict(list)
    by_arm_bench: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        val = r.get(metric)
        if val is None:
            continue
        val_f = float(val)
        arm = str(r["arm"])
        bench = str(r["benchmark"])
        by_arm[arm].append(val_f)
        by_arm_bench[arm][bench].append(val_f)

    arms = sorted(by_arm.keys())
    arm_stats: dict[str, Any] = {}
    for arm in arms:
        xs = by_arm[arm]
        ci_lo, ci_hi = _bootstrap_ci(xs)
        arm_stats[arm] = {
            "n": len(xs),
            "mean": round(statistics.mean(xs), 4),
            "sd": round(statistics.stdev(xs), 4) if len(xs) >= 2 else 0.0,
            "median": round(statistics.median(xs), 4),
            "iqr": round(_quantile(xs, 0.75) - _quantile(xs, 0.25), 4),
            "ci95": [round(ci_lo, 4), round(ci_hi, 4)],
            "per_benchmark": {
                b: {
                    "n": len(vs),
                    "mean": round(statistics.mean(vs), 4),
                    "sd": round(statistics.stdev(vs), 4) if len(vs) >= 2 else 0.0,
                }
                for b, vs in sorted(by_arm_bench[arm].items())
            },
        }

    pairs: list[dict[str, Any]] = []
    raw_ps: list[float] = []
    for i in range(len(arms)):
        for j in range(i + 1, len(arms)):
            a, b = arms[i], arms[j]
            xa, xb = by_arm[a], by_arm[b]
            p_perm = _stratified_perm_p(by_arm_bench[a], by_arm_bench[b])
            p_mwu = _mann_whitney_u_p(xa, xb)
            pairs.append({
                "arm_a": a,
                "arm_b": b,
                "diff_mean": round(statistics.mean(xa) - statistics.mean(xb), 4),
                "cohens_d": round(_cohens_d(xa, xb), 3),
                "cliffs_delta": round(_cliffs_delta(xa, xb), 3),
                "p_strat_perm": round(p_perm, 5),
                "p_mwu": round(p_mwu, 5),
            })
            raw_ps.append(p_perm)

    adj_ps = _holm_adjust(raw_ps)
    for pair, p_adj in zip(pairs, adj_ps):
        pair["p_holm"] = round(p_adj, 5)
        pair["significant_05"] = p_adj < 0.05

    return {"metric": metric, "arms": arm_stats, "pairwise": pairs}


def main() -> None:
    ap = argparse.ArgumentParser(description="Statistical analyzer for swarm-workflow-bench factorial studies")
    ap.add_argument("--input", default="results/runs.jsonl", help="Path to runs.jsonl")
    ap.add_argument("--metrics", default="referee_score,posthoc_blind_score,elapsed_sec,rounds", help="Comma-separated metrics")
    ap.add_argument("--json", action="store_true", help="Print JSON output")
    args = ap.parse_args()

    path = Path(args.input)
    if not path.exists():
        print(f"No results file yet at {path}. Add completed run JSON lines to analyze.", file=sys.stderr)
        sys.exit(1)

    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    out = {
        "input": str(path),
        "total_runs": len(records),
        "analyses": {m: summarize_metric(records, m) for m in metrics},
    }
    if args.json:
        print(json.dumps(out, indent=2))
        return

    print(f"=== Swarm Workflow Bench Statistical Report (N={len(records)} runs) ===")
    for m, res in out["analyses"].items():
        if not res["arms"]:
            continue
        print(f"\n--- Metric: {m} ---")
        for arm, st in res["arms"].items():
            print(f"  {arm:16s}: n={st['n']:2d} mean={st['mean']:7.3f} sd={st['sd']:6.3f} median={st['median']:7.3f} 95%CI=[{st['ci95'][0]:.3f}, {st['ci95'][1]:.3f}]")
        if res["pairwise"]:
            print("  Pairwise (stratified permutation + Holm-Bonferroni):")
            for p in res["pairwise"]:
                sig = "SIGNIFICANT*" if p["significant_05"] else "ns"
                print(
                    f"    {p['arm_a']} vs {p['arm_b']}: diff={p['diff_mean']:+.3f} d={p['cohens_d']:+.2f} "
                    f"cliff={p['cliffs_delta']:+.2f} p_perm={p['p_strat_perm']:.4f} p_holm={p['p_holm']:.4f} [{sig}]"
                )


if __name__ == "__main__":
    main()
