"""Stratified paired bootstrap and asymmetric 2D route-x-seed sensitivity for Stage 32B."""

from __future__ import annotations

import math
import random
from statistics import mean, median


GAIN_TOL = 1e-9
FLAGS = ("unfinished", "collisions", "teleports")


def quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    n = len(sorted_vals)
    pos = max(0.0, min(n - 1.0, q * (n - 1)))
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def trimmed_mean(vals: list[float], proportion: float = 0.05) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    k = int(math.floor(len(s) * proportion))
    if 2 * k >= len(s):
        return mean(s)
    return mean(s[k : len(s) - k])


def stratified_bootstrap_ci(
    rows: list[dict],
    value_key: str,
    strata_keys: tuple[str, ...] = ("profile", "orientation"),
    reps: int = 10000,
    seed: int = 321731,
) -> dict:
    if not rows:
        return {"ci_low_95": None, "ci_high_95": None, "one_sided_low_95": None}
    groups: dict[tuple, list[float]] = {}
    for row in rows:
        key = tuple(row[k] for k in strata_keys)
        groups.setdefault(key, []).append(float(row[value_key]))
    ordered = [groups[k] for k in sorted(groups)]
    total = sum(len(g) for g in ordered)
    rng = random.Random(seed)
    draws = []
    for _ in range(reps):
        acc = 0.0
        for g in ordered:
            m = len(g)
            for _ in range(m):
                acc += g[rng.randrange(m)]
        draws.append(acc / total)
    draws.sort()
    return {
        "ci_low_95": quantile(draws, 0.025),
        "ci_high_95": quantile(draws, 0.975),
        "one_sided_low_95": quantile(draws, 0.05),
    }


def asymmetric_joint_bootstrap(
    routes: list[dict],
    raw_index: dict[tuple[str, str, int], dict],
    cand: str,
    ctrl: str,
    cand_batches: list[int],
    ctrl_batches: list[int],
    paired_seeds: bool,
    reps: int = 10000,
    seed: int = 321731,
) -> dict:
    """Simultaneously resample stratified routes AND training seeds/batches on both arms."""
    if len(cand_batches) < 2 and len(ctrl_batches) < 2:
        return {
            "joint_ci_low_95": None,
            "joint_ci_high_95": None,
            "joint_one_sided_low_95": None,
        }

    # Build per-route arrays grouped by (profile, orientation)
    groups: dict[tuple, list[tuple[list[float], list[float]]]] = {}
    for rt in routes:
        sha = rt["sha256"]
        c_vec = [float(raw_index[(sha, cand, b)]["cost_1800"]) for b in cand_batches]
        b_vec = [float(raw_index[(sha, ctrl, b)]["cost_1800"]) for b in ctrl_batches]
        groups.setdefault((rt["profile"], int(rt["orient"])), []).append((c_vec, b_vec))

    ordered = [groups[k] for k in sorted(groups)]
    total_routes = sum(len(g) for g in ordered)
    nc = len(cand_batches)
    nb = len(ctrl_batches)
    rng = random.Random(seed + 997)
    draws = []

    for _ in range(reps):
        if paired_seeds and nc == nb and nc >= 2:
            s_idx = [rng.randrange(nc) for _ in range(nc)]
            sc, sb = s_idx, s_idx
        else:
            sc = [rng.randrange(nc) for _ in range(nc)] if nc >= 2 else [0]
            sb = [rng.randrange(nb) for _ in range(nb)] if nb >= 2 else [0]
        acc = 0.0
        for g in ordered:
            m = len(g)
            for _ in range(m):
                c_vec, b_vec = g[rng.randrange(m)]
                c_mean = sum(c_vec[i] for i in sc) / len(sc)
                b_mean = sum(b_vec[i] for i in sb) / len(sb)
                acc += b_mean - c_mean
        draws.append(acc / total_routes)

    draws.sort()
    return {
        "joint_ci_low_95": quantile(draws, 0.025),
        "joint_ci_high_95": quantile(draws, 0.975),
        "joint_one_sided_low_95": quantile(draws, 0.05),
    }


def aggregate_site_routes(
    routes: list[dict],
    eval_rows: list[dict],
    arm_batches: dict[str, list[int]],
) -> tuple[dict[tuple[str, str], dict], dict[tuple[str, str, int], dict]]:
    """Index raw rows by (route_sha, arm, batch) and average across each arm's batches/seeds."""
    raw_index: dict[tuple[str, str, int], dict] = {}
    for r in eval_rows:
        key = (r["route_sha256"], r["arm"], int(r["train_batch"]))
        if key in raw_index:
            raise ValueError(f"Duplicate rollout record for key={key}")
        raw_index[key] = r

    agg_index: dict[tuple[str, str], dict] = {}
    for rt in routes:
        sha = rt["sha256"]
        for arm, batches in arm_batches.items():
            sub = [raw_index[(sha, arm, b)] for b in batches]
            agg_index[(sha, arm)] = {
                "site": sub[0]["site"],
                "category": sub[0]["category"],
                "arm": arm,
                "seed": int(rt["seed"]),
                "profile": rt["profile"],
                "orientation": int(rt["orient"]),
                "route_sha256": sha,
                "vehicles": int(rt["vehicles"]),
                "cost_600": mean(float(x["cost_600"]) for x in sub),
                "arrived_600": mean(float(x["arrived_600"]) for x in sub),
                "cost_900": mean(float(x["cost_900"]) for x in sub),
                "arrived_900": mean(float(x["arrived_900"]) for x in sub),
                "cost_1800": mean(float(x["cost_1800"]) for x in sub),
                "arrived_1800": mean(float(x["arrived_1800"]) for x in sub),
                "unfinished": sum(int(x["unfinished"]) for x in sub),
                "collisions": sum(int(x["collisions"]) for x in sub),
                "teleports": sum(int(x["teleports"]) for x in sub),
                "opportunities": mean(float(x["opportunities"]) for x in sub),
                "overrides": mean(float(x["overrides"]) for x in sub),
                "switches": mean(float(x["switches"]) for x in sub),
                "any_flag": int(any(int(x[k]) > 0 for x in sub for k in FLAGS)),
            }
    return agg_index, raw_index


def paired_comparison(
    routes: list[dict],
    agg_index: dict[tuple[str, str], dict],
    raw_index: dict[tuple[str, str, int], dict],
    cand: str,
    ctrl: str,
    arm_batches: dict[str, list[int]],
    paired_seeds: bool,
    reps: int,
    seed: int,
) -> tuple[list[dict], dict]:
    prows = []
    for rt in routes:
        sha = rt["sha256"]
        mc = agg_index[(sha, cand)]
        mb = agg_index[(sha, ctrl)]
        prows.append(
            {
                "site": mc["site"],
                "candidate": cand,
                "control": ctrl,
                "seed": int(rt["seed"]),
                "profile": rt["profile"],
                "orientation": int(rt["orient"]),
                "route_sha256": sha,
                "candidate_cost_1800": float(mc["cost_1800"]),
                "control_cost_1800": float(mb["cost_1800"]),
                "gain_600": float(mb["cost_600"]) - float(mc["cost_600"]),
                "gain_900": float(mb["cost_900"]) - float(mc["cost_900"]),
                "gain_1800": float(mb["cost_1800"]) - float(mc["cost_1800"]),
                "candidate_overrides": float(mc["overrides"]),
                "control_overrides": float(mb["overrides"]),
                "flagged_pair": int(bool(mc["any_flag"] or mb["any_flag"])),
            }
        )

    gains = [r["gain_1800"] for r in prows]
    wins = sum(1 for x in gains if x > GAIN_TOL)
    losses = sum(1 for x in gains if x < -GAIN_TOL)
    ties = len(gains) - wins - losses
    ci = stratified_bootstrap_ci(prows, "gain_1800", ("profile", "orientation"), reps=reps, seed=seed)

    clean_rows = [r for r in prows if r["flagged_pair"] == 0]
    clean_mean = mean(r["gain_1800"] for r in clean_rows) if clean_rows else None
    clean_ci = (
        stratified_bootstrap_ci(clean_rows, "gain_1800", ("profile", "orientation"), reps=reps, seed=seed + 17)
        if clean_rows
        else {"ci_low_95": None, "ci_high_95": None, "one_sided_low_95": None}
    )

    joint_ci = asymmetric_joint_bootstrap(
        routes,
        raw_index,
        cand,
        ctrl,
        arm_batches[cand],
        arm_batches[ctrl],
        paired_seeds=paired_seeds,
        reps=reps,
        seed=seed,
    )

    ctrl_mean = mean(r["control_cost_1800"] for r in prows)
    stat = {
        "routes": len(prows),
        "mean_candidate_cost_1800": mean(r["candidate_cost_1800"] for r in prows),
        "mean_control_cost_1800": ctrl_mean,
        "mean_gain_1800": mean(gains),
        "gain_pct_of_control": 100.0 * mean(gains) / max(1e-12, ctrl_mean),
        "median_gain_1800": median(gains),
        "trimmed5_gain_1800": trimmed_mean(gains, 0.05),
        "ci_low_95": ci["ci_low_95"],
        "ci_high_95": ci["ci_high_95"],
        "one_sided_low_95": ci["one_sided_low_95"],
        "worst_gain_1800": min(gains),
        "best_gain_1800": max(gains),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "mean_gain_600": mean(r["gain_600"] for r in prows),
        "mean_gain_900": mean(r["gain_900"] for r in prows),
        "mean_candidate_overrides": mean(r["candidate_overrides"] for r in prows),
        "mean_control_overrides": mean(r["control_overrides"] for r in prows),
        "flagged_pairs": sum(r["flagged_pair"] for r in prows),
        "clean_routes": len(clean_rows),
        "clean_mean_gain_1800": clean_mean,
        "clean_ci_low_95": clean_ci["ci_low_95"],
        "clean_ci_high_95": clean_ci["ci_high_95"],
        **joint_ci,
    }
    return prows, stat
