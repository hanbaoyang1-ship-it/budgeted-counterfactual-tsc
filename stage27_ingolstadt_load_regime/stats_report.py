"""Stratified paired bootstrap, 2D route-x-seed sensitivity, orientation/override
diagnostics, and pre-registered Go/Pivot/Stop decision evaluator for Stage 27."""

from __future__ import annotations

import math
import random
from statistics import mean, median


GAIN_TOL = 1e-9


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


def pearson_corr(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mx, my = mean(xs), mean(ys)
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    dx = math.sqrt(sum((a - mx) ** 2 for a in xs))
    dy = math.sqrt(sum((b - my) ** 2 for b in ys))
    if dx < 1e-12 or dy < 1e-12:
        return None
    return num / (dx * dy)


def stratified_bootstrap_ci(
    rows: list[dict],
    value_key: str,
    strata_keys: tuple[str, ...] = ("profile", "orientation"),
    reps: int = 10000,
    seed: int = 270731,
) -> dict:
    if not rows:
        return {
            "ci_low_95": None,
            "ci_high_95": None,
            "one_sided_low_95": None,
        }
    groups: dict[tuple, list[float]] = {}
    for row in rows:
        key = tuple(row[k] for k in strata_keys)
        groups.setdefault(key, []).append(float(row[value_key]))
    ordered_groups = [groups[k] for k in sorted(groups)]
    total = sum(len(g) for g in ordered_groups)
    rng = random.Random(seed)
    draws = []
    for _ in range(reps):
        acc = 0.0
        for g in ordered_groups:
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
    seed: int = 270731,
) -> dict:
    """Simultaneously resample stratified routes and paired training batches."""
    if not batch_route_rows or not batches:
        return {
            "joint_ci_low_95": None,
            "joint_ci_high_95": None,
            "joint_one_sided_low_95": None,
        }
    # Index gains[route_sha][batch] = gain_1800
    by_route: dict[str, dict] = {}
    for r in batch_route_rows:
        sha = r["route_sha256"]
        entry = by_route.setdefault(
            sha,
            {
                "strata": tuple(r[k] for k in strata_keys),
                "gains": {},
            },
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


def orientation_interaction_ci(
    rows: list[dict],
    reps: int = 10000,
    seed: int = 270731,
) -> dict:
    """Estimate mean_gain(orient=1) - mean_gain(orient=0) with profile-stratified bootstrap."""
    g0: dict[str, list[float]] = {}
    g1: dict[str, list[float]] = {}
    for r in rows:
        prof = str(r["profile"])
        if int(r["orientation"]) == 0:
            g0.setdefault(prof, []).append(float(r["gain_1800"]))
        else:
            g1.setdefault(prof, []).append(float(r["gain_1800"]))
    if not g0 or not g1:
        return {
            "orient0_mean": None,
            "orient1_mean": None,
            "interaction_1_minus_0": None,
            "interaction_ci_low_95": None,
            "interaction_ci_high_95": None,
        }
    all0 = [x for vs in g0.values() for x in vs]
    all1 = [x for vs in g1.values() for x in vs]
    obs = mean(all1) - mean(all0)
    rng = random.Random(seed + 131)
    profs0 = [g0[k] for k in sorted(g0)]
    profs1 = [g1[k] for k in sorted(g1)]
    n0, n1 = len(all0), len(all1)
    draws = []
    for _ in range(reps):
        s0 = 0.0
        for vs in profs0:
            m = len(vs)
            for _ in range(m):
                s0 += vs[rng.randrange(m)]
        s1 = 0.0
        for vs in profs1:
            m = len(vs)
            for _ in range(m):
                s1 += vs[rng.randrange(m)]
        draws.append(s1 / n1 - s0 / n0)
    draws.sort()
    return {
        "orient0_mean": mean(all0),
        "orient1_mean": mean(all1),
        "interaction_1_minus_0": obs,
        "interaction_ci_low_95": quantile(draws, 0.025),
        "interaction_ci_high_95": quantile(draws, 0.975),
    }


def summarize_paired_rows(
    rows: list[dict],
    reps: int = 10000,
    seed: int = 270731,
) -> dict:
    gains = [float(r["gain_1800"]) for r in rows]
    wins = sum(1 for x in gains if x > GAIN_TOL)
    losses = sum(1 for x in gains if x < -GAIN_TOL)
    ties = len(gains) - wins - losses
    ci = stratified_bootstrap_ci(rows, "gain_1800", ("profile", "orientation"), reps, seed)
    clean_rows = [r for r in rows if int(r["flagged_pair"]) == 0]
    clean_mean = mean(float(r["gain_1800"]) for r in clean_rows) if clean_rows else None
    clean_ci = (
        stratified_bootstrap_ci(clean_rows, "gain_1800", ("profile", "orientation"), reps, seed + 17)
        if clean_rows
        else {"ci_low_95": None, "ci_high_95": None, "one_sided_low_95": None}
    )
    return {
        "routes": len(rows),
        "mean_candidate_cost_1800": mean(float(r["candidate_cost_1800"]) for r in rows),
        "mean_control_cost_1800": mean(float(r["control_cost_1800"]) for r in rows),
        "mean_gain_1800": mean(gains),
        "gain_pct_of_control": 100.0 * mean(gains) / max(1e-12, mean(float(r["control_cost_1800"]) for r in rows)),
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
        "mean_gain_600": mean(float(r["gain_600"]) for r in rows),
        "mean_gain_900": mean(float(r["gain_900"]) for r in rows),
        "mean_candidate_overrides": mean(float(r["candidate_overrides"]) for r in rows),
        "mean_control_overrides": mean(float(r["control_overrides"]) for r in rows),
        "flagged_pairs": sum(int(r["flagged_pair"]) for r in rows),
        "clean_routes": len(clean_rows),
        "clean_mean_gain_1800": clean_mean,
        "clean_ci_low_95": clean_ci["ci_low_95"],
        "clean_ci_high_95": clean_ci["ci_high_95"],
    }


def build_override_diagnostics(rows: list[dict], candidate: str, control: str) -> list[dict]:
    """Stratified override and zero-override abstention diagnostics."""
    out = []
    groups = [("all", "all", rows)]
    for prof in sorted({str(r["profile"]) for r in rows}):
        for orient in sorted({int(r["orientation"]) for r in rows}):
            sub = [r for r in rows if str(r["profile"]) == prof and int(r["orientation"]) == orient]
            if sub:
                groups.append((prof, str(orient), sub))
    for prof, orient, sub in groups:
        zero_ov = [r for r in sub if float(r["candidate_overrides"]) <= 1e-9]
        pos_ov = [r for r in sub if float(r["candidate_overrides"]) > 1e-9]
        out.append(
            {
                "candidate": candidate,
                "control": control,
                "profile": prof,
                "orientation": orient,
                "routes": len(sub),
                "mean_gain_1800": mean(float(r["gain_1800"]) for r in sub),
                "mean_cand_opportunities": mean(float(r["candidate_opportunities"]) for r in sub),
                "mean_cand_overrides": mean(float(r["candidate_overrides"]) for r in sub),
                "mean_ctrl_overrides": mean(float(r["control_overrides"]) for r in sub),
                "zero_override_routes": len(zero_ov),
                "zero_override_mean_gain": mean(float(r["gain_1800"]) for r in zero_ov) if zero_ov else None,
                "nonzero_override_routes": len(pos_ov),
                "nonzero_override_mean_gain": mean(float(r["gain_1800"]) for r in pos_ov) if pos_ov else None,
                "corr_gain_cand_overrides": pearson_corr(
                    [float(r["gain_1800"]) for r in sub],
                    [float(r["candidate_overrides"]) for r in sub],
                ),
                "corr_gain_ctrl_overrides": pearson_corr(
                    [float(r["gain_1800"]) for r in sub],
                    [float(r["control_overrides"]) for r in sub],
                ),
            }
        )
    return out


def compute_decision_verdict(
    summary_by_pair: dict[tuple[str, str], dict],
    orient_by_pair: dict[tuple[str, str, int], dict],
    query_reduction_pct: float,
    max_unfinished_rate: float,
    mde_superiority: float = 2.0,
    ni_margin: float = 1.5,
    even_margin: float = 0.5,
) -> dict:
    """Apply pre-registered Go / Pivot / Stop criteria from Stage 27 protocol."""
    h1 = summary_by_pair[("retrain_budget_greedy", "queue_gate")]
    h2a = summary_by_pair[("retrain_budget_greedy", "retrain_full_query")]
    h2b = summary_by_pair[("retrain_budget_greedy", "retrain_budget_even")]
    o0 = orient_by_pair.get(("retrain_budget_greedy", "queue_gate", 0))
    o1 = orient_by_pair.get(("retrain_budget_greedy", "queue_gate", 1))

    quality_ok = max_unfinished_rate <= 0.02
    no_orient_flip = True
    if o0 and o0["ci_high_95"] is not None and o0["ci_high_95"] < 0.0:
        no_orient_flip = False
    if o1 and o1["ci_high_95"] is not None and o1["ci_high_95"] < 0.0:
        no_orient_flip = False

    h1_pass = (
        h1["mean_gain_1800"] >= mde_superiority
        and h1["ci_low_95"] is not None
        and h1["ci_low_95"] > 0.0
        and no_orient_flip
    )
    h2a_pass = (
        h2a["one_sided_low_95"] is not None
        and h2a["one_sided_low_95"] > -ni_margin
        and query_reduction_pct >= 70.0
    )
    h2b_pass = (
        h2b["mean_gain_1800"] >= even_margin
        or (h2b["ci_low_95"] is not None and h2b["ci_low_95"] > 0.0)
    )

    if not quality_ok:
        verdict = "QUALITY_CHECK_REQUIRED"
        action = "Unfinished rate exceeded 2%; inspect load saturation before interpreting means."
    elif h1_pass and h2a_pass and h2b_pass:
        verdict = "GO_METHOD_PAPER"
        action = (
            "H1 (superiority vs queue_gate), H2a (non-inferiority vs full_query with >=70% query savings), "
            "and H2b (advantage over equal-budget even cuts) all passed. Proceed to ITS journal method manuscript."
        )
    elif h1_pass and h2a_pass and not h2b_pass:
        verdict = "PIVOT_COARSE_BUDGET_PAPER"
        action = (
            "Budgeted bidirectional querying beat queue_gate and stayed non-inferior to full_query, "
            "but did not separate from equal-budget even cuts. Frame contribution around coarse-grid "
            "bidirectional counterfactual efficiency rather than cut-placement optimality."
        )
    else:
        verdict = "STOP_DIAGNOSTIC_PAPER"
        action = (
            "Budgeted local model failed superiority vs queue_gate or non-inferiority vs full_query under "
            "calibrated congestion. Stop algorithm iteration and write the empirical failure-boundary & "
            "open-loop/closed-loop mismatch paper."
        )

    return {
        "verdict": verdict,
        "recommended_action": action,
        "checks": {
            "quality_ok": quality_ok,
            "max_unfinished_rate": max_unfinished_rate,
            "h1_superiority_pass": h1_pass,
            "h1_mean_gain": h1["mean_gain_1800"],
            "h1_ci_95": [h1["ci_low_95"], h1["ci_high_95"]],
            "h1_no_negative_orient_flip": no_orient_flip,
            "h2a_non_inferiority_pass": h2a_pass,
            "h2a_mean_gain": h2a["mean_gain_1800"],
            "h2a_one_sided_low_95": h2a["one_sided_low_95"],
            "query_reduction_pct": query_reduction_pct,
            "h2b_beats_even_pass": h2b_pass,
            "h2b_mean_gain": h2b["mean_gain_1800"],
            "h2b_ci_95": [h2b["ci_low_95"], h2b["ci_high_95"]],
        },
    }
