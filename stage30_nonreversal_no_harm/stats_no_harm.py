"""Stratified paired bootstrap, 2D route-x-batch sensitivity, and No-Harm evaluation for Stage 30."""

from __future__ import annotations

import math
import random
from statistics import mean, median


GAIN_TOL = 1e-9
FLAGS = ("unfinished", "collisions", "teleports")
NO_HARM_MARGIN = 1.5  # s/veh pre-registered non-inferiority / no-harm bound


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
    seed: int = 300731,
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


def joint_route_batch_bootstrap(
    batch_route_rows: list[dict],
    batches: list[int],
    strata_keys: tuple[str, ...] = ("profile", "orientation"),
    reps: int = 10000,
    seed: int = 300731,
) -> dict:
    if not batch_route_rows or len(batches) < 2:
        return {
            "joint_ci_low_95": None,
            "joint_ci_high_95": None,
            "joint_one_sided_low_95": None,
        }
    by_route: dict[str, dict] = {}
    for r in batch_route_rows:
        sha = r["route_sha256"]
        entry = by_route.setdefault(
            sha,
            {"strata": tuple(r[k] for k in strata_keys), "gains": {}},
        )
        entry["gains"][int(r["train_batch"])] = float(r["gain_1800"])

    groups: dict[tuple, list[list[float]]] = {}
    for entry in by_route.values():
        vec = [entry["gains"][b] for b in batches]
        groups.setdefault(entry["strata"], []).append(vec)
    ordered = [groups[k] for k in sorted(groups)]
    total_routes = sum(len(g) for g in ordered)
    n_b = len(batches)
    rng = random.Random(seed + 997)
    draws = []
    for _ in range(reps):
        sampled_b = [rng.randrange(n_b) for _ in range(n_b)]
        acc = 0.0
        for g in ordered:
            m = len(g)
            for _ in range(m):
                vec = g[rng.randrange(m)]
                for bi in sampled_b:
                    acc += vec[bi]
        draws.append(acc / (total_routes * n_b))
    draws.sort()
    return {
        "joint_ci_low_95": quantile(draws, 0.025),
        "joint_ci_high_95": quantile(draws, 0.975),
        "joint_one_sided_low_95": quantile(draws, 0.05),
    }


def aggregate_site_routes(
    routes: list[dict],
    eval_rows: list[dict],
    arms: list[str],
    rule_arms: set[str],
    batches: list[int],
) -> tuple[dict[tuple[str, str], dict], dict[tuple[str, str, int], dict]]:
    """Index raw rows by (route_sha, arm, batch) and compute route-level averages across batches."""
    raw_index: dict[tuple[str, str, int], dict] = {}
    for r in eval_rows:
        key = (r["route_sha256"], r["arm"], int(r["train_batch"]))
        if key in raw_index:
            raise ValueError(f"Duplicate rollout record for key={key}")
        raw_index[key] = r

    agg_index: dict[tuple[str, str], dict] = {}
    for rt in routes:
        sha = rt["sha256"]
        for arm in arms:
            if arm in rule_arms:
                row = raw_index[(sha, arm, -1)]
                agg_index[(sha, arm)] = {
                    **row,
                    "any_flag": int(any(int(row[k]) > 0 for k in FLAGS)),
                }
            else:
                sub = [raw_index[(sha, arm, b)] for b in batches]
                agg_index[(sha, arm)] = {
                    "site": sub[0]["site"],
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
    rule_arms: set[str],
    batches: list[int],
    reps: int,
    seed: int,
) -> tuple[list[dict], dict]:
    """Compute per-route paired rows and overall summary (including 2D joint CI when applicable)."""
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
                "candidate_opportunities": float(mc["opportunities"]),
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

    joint_ci = {
        "joint_ci_low_95": None,
        "joint_ci_high_95": None,
        "joint_one_sided_low_95": None,
    }
    if len(batches) >= 2 and (cand not in rule_arms or ctrl not in rule_arms):
        b_rows = []
        for rt in routes:
            sha = rt["sha256"]
            for b in batches:
                rc = raw_index[(sha, cand, -1 if cand in rule_arms else b)]
                rb = raw_index[(sha, ctrl, -1 if ctrl in rule_arms else b)]
                b_rows.append(
                    {
                        "route_sha256": sha,
                        "profile": rt["profile"],
                        "orientation": int(rt["orient"]),
                        "train_batch": b,
                        "gain_1800": float(rb["cost_1800"]) - float(rc["cost_1800"]),
                    }
                )
        joint_ci = joint_route_batch_bootstrap(b_rows, batches, ("profile", "orientation"), reps=reps, seed=seed)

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


def classify_no_harm(stat: dict, margin: float = NO_HARM_MARGIN) -> dict:
    """Classify a candidate-vs-control paired result against the pre-registered no-harm bound."""
    ci_lo = stat["ci_low_95"]
    ci_hi = stat["ci_high_95"]
    one_lo = stat["one_sided_low_95"]
    j_one_lo = stat.get("joint_one_sided_low_95")

    superior = int(ci_lo is not None and ci_lo > 0.0)
    non_inferior = int(one_lo is not None and one_lo > -margin)
    joint_non_inferior = (
        int(j_one_lo > -margin) if j_one_lo is not None else None
    )
    severe_harm = int(ci_hi is not None and ci_hi < -margin)

    if superior:
        status = "SUPERIOR"
    elif non_inferior:
        status = "NO_HARM_PASS"
    elif severe_harm:
        status = "SEVERE_HARM"
    else:
        status = "BORDERLINE"

    return {
        "no_harm_margin_s": margin,
        "superior_95": superior,
        "no_harm_1sided_95_pass": non_inferior,
        "joint_no_harm_1sided_95_pass": joint_non_inferior,
        "severe_harm_flag": severe_harm,
        "status": status,
    }
