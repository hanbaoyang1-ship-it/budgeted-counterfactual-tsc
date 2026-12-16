"""Stage 30: Dual-Site Non-Reversal "No-Harm" Generalization Check (steady & pulse).

Evaluates 6 frozen arms (proposal, queue_gate, full_query, budget_dp, budget_greedy,
budget_even) on 120 fresh non-overlapping non-reversal routes per site (steady 60 +
pulse 60) on cologne1 (421 veh, 1 training batch) and ingolstadt1 (760 veh, 3 batches).

In --smoke mode, evaluates 4 fresh non-reversal routes/site PLUS verifies <1e-11
numerical parity of budget_dp (batch 0) against Stage 29 ground truth on 4 reversal
routes/site before proceeding.

If Stage 27, Stage 28, and Stage 29 formal archives are found on disk, automatically
assembles a unified 4-regime generalization table (gradual, late, steady, pulse)
across both sites.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import csv
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

from rollout_no_harm import (
    HORIZON,
    QUEUE_GATE_THRESHOLD,
    generate_demand,
    load_stage18_traffic,
    read_json,
    run_rollout,
    save_json,
    sha256_file,
    verify_accounting,
)
from stats_no_harm import (
    FLAGS,
    NO_HARM_MARGIN,
    aggregate_site_routes,
    classify_no_harm,
    paired_comparison,
)


ROOT = Path(__file__).resolve().parent
FROZEN_PATH = ROOT / "frozen_no_harm_models.json"
ALL_SITES = ("cologne1", "ingolstadt1")
PROFILES = ("steady", "pulse")
RULE_ARMS = {"proposal", "queue_gate"}
LEARNED_ARMS = ("full_query", "budget_dp", "budget_greedy", "budget_even")
ALL_ARMS = ("proposal", "queue_gate", *LEARNED_ARMS)
BOOTSTRAP_SEED = 300731

# Fresh non-overlapping seed blocks (disjoint from all Stages 18-29)
SEED_CFG = {
    "formal": {
        "cologne1": {"seed_base": 301000000, "routes_per_cell": 30},  # 120 routes (60 steady + 60 pulse)
        "ingolstadt1": {"seed_base": 302000000, "routes_per_cell": 30},  # 120 routes
    },
    "smoke": {
        "cologne1": {"seed_base": 300100000, "routes_per_cell": 1},  # 4 routes (2 steady + 2 pulse)
        "ingolstadt1": {"seed_base": 300200000, "routes_per_cell": 1},  # 4 routes
    },
}

COMPARISONS = (
    ("budget_dp", "queue_gate", 1),
    ("budget_dp", "proposal", 1),
    ("budget_dp", "full_query", 1),
    ("budget_dp", "budget_greedy", 1),
    ("budget_dp", "budget_even", 1),
    ("budget_greedy", "queue_gate", 1),
    ("budget_greedy", "proposal", 1),
    ("budget_greedy", "full_query", 1),
    ("budget_greedy", "budget_even", 0),
    ("full_query", "queue_gate", 0),
    ("full_query", "proposal", 0),
    ("budget_even", "queue_gate", 0),
    ("budget_even", "proposal", 0),
    ("proposal", "queue_gate", 0),
)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


@contextmanager
def output_lock(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    lock_path = out / ".run.lock"
    fd = None
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"pid={os.getpid()}\n".encode("utf-8"))
        os.close(fd)
        fd = None
        yield
    except FileExistsError:
        raise RuntimeError(
            f"Output directory is locked ({lock_path}). Ensure no other run is active, "
            f"or remove stale lock file."
        )
    finally:
        if fd is not None:
            os.close(fd)
        if lock_path.exists():
            try:
                lock_path.unlink()
            except OSError:
                pass


def freeze_study(out: Path, study: dict) -> None:
    p = out / "study.json"
    if p.exists():
        existing = read_json(p)
        if existing != study:
            raise ValueError(
                f"Existing study.json in {out} differs from current settings/hashes. "
                f"Use a new --out directory."
            )
    else:
        save_json(p, study)


def locate_sumo(project: Path, frozen: dict, allow_diff_sha: bool) -> tuple[Path, Path, str, str]:
    home = Path(
        os.environ.get("SUMO_HOME", project / "runs" / "sumo_128_manylinux2014" / "sumo")
    ).resolve()
    binary = Path(os.environ.get("SUMO_BINARY", home / "bin" / "sumo")).resolve()
    os.environ["SUMO_HOME"] = str(home)
    if not (home / "tools" / "traci").is_dir():
        raise FileNotFoundError(f"SUMO_HOME/tools/traci missing at {home}")
    if not binary.is_file():
        raise FileNotFoundError(f"SUMO binary not found at {binary}")
    proc = subprocess.run([str(binary), "--version"], capture_output=True, text=True, timeout=20)
    if proc.returncode != 0:
        raise RuntimeError(f"SUMO --version failed ({proc.returncode}): {proc.stderr}")
    version = proc.stdout.splitlines()[0].strip()
    if not version.startswith("Eclipse SUMO sumo 1.28.0"):
        raise ValueError(f"Expected Eclipse SUMO 1.28.0, got: {version}")
    b_sha = sha256_file(binary)
    if not allow_diff_sha and b_sha != frozen["sumo_binary_sha256"]:
        raise ValueError(
            f"SUMO binary SHA256 mismatch: {b_sha} vs {frozen['sumo_binary_sha256']}. "
            f"Pass --allow-different-sumo-sha only if intentionally running on another build."
        )
    return home, binary, version, b_sha


def make_policy_spec(arm: str, weights: list[float] | None = None) -> dict:
    if arm == "proposal":
        return {"kind": "proposal"}
    if arm == "queue_gate":
        return {"kind": "queue_gate", "threshold": QUEUE_GATE_THRESHOLD}
    if weights is None:
        raise ValueError(f"Missing weights for linear arm {arm}")
    return {"kind": "linear", "weights": weights}


def build_nonreversal_routes(
    site: str,
    geo: dict,
    site_frozen: dict,
    out_routes_dir: Path,
    prior_seeds: set[int],
    smoke: bool,
) -> list[dict]:
    n_veh = int(site_frozen["vehicles"])
    cfg = SEED_CFG["smoke" if smoke else "formal"][site]
    seed_base = int(cfg["seed_base"])
    per_cell = int(cfg["routes_per_cell"])
    routes = []
    idx = 0
    for _ in range(per_cell):
        for prof in PROFILES:
            for orient in (0, 1):
                seed = seed_base + idx
                idx += 1
                if seed in prior_seeds:
                    raise ValueError(f"Stage 30 seed overlap with historical studies: {seed}")
                dest = out_routes_dir / f"{prof}_n{n_veh}_{seed}.rou.xml"
                r = generate_demand(geo, prof, seed, orient, dest, n_veh)
                routes.append(r)
    if len({r["sha256"] for r in routes}) != len(routes):
        raise ValueError(f"Duplicate route SHA256 generated for {site}")
    return routes


def build_smoke_parity_routes(
    site: str,
    geo: dict,
    site_frozen: dict,
    out_routes_dir: Path,
) -> list[dict]:
    n_veh = int(site_frozen["vehicles"])
    routes = []
    for sp in site_frozen["smoke4_parity_budget_dp_b0"]:
        dest = out_routes_dir / f"parity_{sp['profile']}_n{n_veh}_{sp['seed']}.rou.xml"
        r = generate_demand(geo, sp["profile"], int(sp["seed"]), int(sp["orient"]), dest, n_veh)
        if r["sha256"] != sp["sha256"]:
            raise ValueError(
                f"Smoke parity route SHA256 mismatch for {site} seed={sp['seed']}: "
                f"{r['sha256']} vs {sp['sha256']}"
            )
        routes.append(r)
    return routes


def verify_smoke_parity(site: str, parity_results: list[dict], site_frozen: dict) -> list[dict]:
    refs = {int(r["seed"]): r for r in site_frozen["smoke4_parity_budget_dp_b0"]}
    rows = []
    for res in parity_results:
        seed = int(res["seed"])
        ref = refs[seed]
        diffs = {
            f"diff_cost_{cp}": abs(float(res[f"cost_{cp}"]) - float(ref[f"cost_{cp}"]))
            for cp in (600, 900, 1800)
        }
        int_checks = ("arrived_600", "arrived_900", "arrived_1800", "opportunities", "overrides", "switches")
        int_mm = {k: int(res[k]) - int(ref[k]) for k in int_checks if int(res[k]) != int(ref[k])}
        rows.append(
            {
                "site": site,
                "seed": seed,
                "profile": res["profile"],
                "orientation": res["orientation"],
                **diffs,
                "int_mismatches": len(int_mm),
                "matched": int(max(diffs.values()) < 1e-11 and not int_mm),
            }
        )
        if max(diffs.values()) >= 1e-11 or int_mm:
            raise RuntimeError(
                f"Smoke parity FAILED on {site} seed={seed}: diffs={diffs}, int_mismatches={int_mm}"
            )
    if len(rows) != len(refs):
        raise RuntimeError(f"Smoke parity checked {len(rows)}/{len(refs)} routes for {site}.")
    print(f"[SmokeParity/{site}] ALL {len(rows)} budget_dp routes matched Stage 29 ground truth (<1e-11)!", flush=True)
    return rows


def run_batch(pool: ProcessPoolExecutor, jobs: list[dict], label: str, runner_fn=run_rollout) -> list[dict]:
    cached = sum(1 for j in jobs if Path(j["cache"]).is_file())
    print(f"[{label}] {len(jobs)} rollouts ({cached} cached, {len(jobs) - cached} to simulate)", flush=True)
    if not jobs:
        return []
    results = []
    step = max(1, min(40, len(jobs) // 8 or 1))
    for i, res in enumerate(pool.map(runner_fn, jobs, chunksize=1), 1):
        results.append(res)
        if i == 1 or i % step == 0 or i == len(jobs):
            print(f"[{label}] progress: {i}/{len(jobs)}", flush=True)
    return results


def _load_reversal_regime_stats(
    site: str,
    site_frozen: dict,
    traffic_sha: str,
    binary_sha: str,
    s27_dir: Path,
    s28_dir: Path,
    s29_dir: Path,
) -> list[dict]:
    """Read verified formal reversal (gradual, late) stats from Stage 27/28/29 if available."""
    rows = []

    def _valid_study(d: Path) -> bool:
        sp = d / "study.json"
        if not sp.is_file():
            return False
        st = read_json(sp)
        if st.get("smoke") is not False:
            return False
        if st.get("sumo_binary_sha256") != binary_sha or st.get("stage18_traffic_sha256") != traffic_sha:
            return False
        if "network_sha256" in st and st["network_sha256"] != site_frozen["network_sha256"]:
            return False
        if "networks_sha256" in st and st["networks_sha256"].get(site) != site_frozen["network_sha256"]:
            return False
        return True

    # 1. Primary 5-arm reversal stats from Stage 28 (Cologne N=108/prof) or Stage 27 (Ingolstadt N=60/prof)
    if site == "cologne1" and _valid_study(s28_dir) and (s28_dir / "controller_summary.csv").is_file():
        with (s28_dir / "controller_summary.csv").open(encoding="utf-8-sig", newline="") as f:
            c28 = list(csv.DictReader(f))
        for prof in ("gradual", "late"):
            by_pol = {r["policy"]: r for r in c28 if r["profile"] == prof}
            if "queue_gate" not in by_pol or "proposal" not in by_pol:
                continue
            qg_c = float(by_pol["queue_gate"]["mean_cost_1800"])
            pr_c = float(by_pol["proposal"]["mean_cost_1800"])
            for arm in ("proposal", "queue_gate", "full_query", "budget_greedy", "budget_even"):
                if arm not in by_pol:
                    continue
                r = by_pol[arm]
                c18 = float(r["mean_cost_1800"])
                rows.append(
                    {
                        "site": site,
                        "vehicles": int(site_frozen["vehicles"]),
                        "regime": prof,
                        "arm": arm,
                        "source_stage": "stage28",
                        "routes": int(r["routes"]),
                        "mean_cost_1800": c18,
                        "gain_vs_queue_gate": qg_c - c18,
                        "gain_vs_proposal": pr_c - c18,
                        "mean_arrival_frac_600": float(r["mean_arrival_frac_600"]),
                        "mean_overrides": float(r["mean_overrides"]),
                    }
                )
    elif site == "ingolstadt1" and _valid_study(s27_dir) and (s27_dir / "controller_summary.csv").is_file():
        with (s27_dir / "controller_summary.csv").open(encoding="utf-8-sig", newline="") as f:
            c27 = list(csv.DictReader(f))
        arm_map = {
            "proposal": "proposal",
            "queue_gate": "queue_gate",
            "retrain_full_query": "full_query",
            "retrain_budget_greedy": "budget_greedy",
            "retrain_budget_even": "budget_even",
        }
        for prof in ("gradual", "late"):
            by_arm = {arm_map[r["arm"]]: r for r in c27 if r["profile"] == prof and r["arm"] in arm_map}
            if "queue_gate" not in by_arm or "proposal" not in by_arm:
                continue
            qg_c = float(by_arm["queue_gate"]["mean_cost_1800"])
            pr_c = float(by_arm["proposal"]["mean_cost_1800"])
            for arm in ("proposal", "queue_gate", "full_query", "budget_greedy", "budget_even"):
                if arm not in by_arm:
                    continue
                r = by_arm[arm]
                c18 = float(r["mean_cost_1800"])
                rows.append(
                    {
                        "site": site,
                        "vehicles": int(site_frozen["vehicles"]),
                        "regime": prof,
                        "arm": arm,
                        "source_stage": "stage27",
                        "routes": int(r["routes"]),
                        "mean_cost_1800": c18,
                        "gain_vs_queue_gate": qg_c - c18,
                        "gain_vs_proposal": pr_c - c18,
                        "mean_arrival_frac_600": float(r["mean_arrival_frac_600"]),
                        "mean_overrides": float(r["mean_overrides"]),
                    }
                )

    # 2. Add budget_dp reversal stats from Stage 29 (N=30/prof, exact paired vs Stage 29 queue_gate/proposal)
    if _valid_study(s29_dir) and (s29_dir / "evaluation.csv").is_file():
        with (s29_dir / "evaluation.csv").open(encoding="utf-8-sig", newline="") as f:
            ev29 = [
                r
                for r in csv.DictReader(f)
                if r["site"] == site and r["arm"] in ("queue_gate", "proposal", "b25_dp")
            ]
        if ev29:
            for prof in ("gradual", "late"):
                sub = [r for r in ev29 if r["profile"] == prof]
                if not sub:
                    continue
                # Route-level mean across batches for b25_dp
                def _route_means(target_arm: str) -> dict[str, dict]:
                    by_sha: dict[str, list[dict]] = {}
                    for r in sub:
                        if r["arm"] == target_arm:
                            by_sha.setdefault(r["route_sha256"], []).append(r)
                    return {
                        sha: {
                            "cost_1800": mean(float(x["cost_1800"]) for x in grp),
                            "arr600_frac": mean(float(x["arrived_600"]) / float(x["vehicles"]) for x in grp),
                            "overrides": mean(float(x["overrides"]) for x in grp),
                        }
                        for sha, grp in by_sha.items()
                    }

                m_dp = _route_means("b25_dp")
                m_qg = _route_means("queue_gate")
                m_pr = _route_means("proposal")
                if m_dp and m_dp.keys() == m_qg.keys() == m_pr.keys():
                    c_dp = mean(v["cost_1800"] for v in m_dp.values())
                    c_qg = mean(v["cost_1800"] for v in m_qg.values())
                    c_pr = mean(v["cost_1800"] for v in m_pr.values())
                    rows.append(
                        {
                            "site": site,
                            "vehicles": int(site_frozen["vehicles"]),
                            "regime": prof,
                            "arm": "budget_dp",
                            "source_stage": "stage29_n60_subset",
                            "routes": len(m_dp),
                            "mean_cost_1800": c_dp,
                            "gain_vs_queue_gate": c_qg - c_dp,
                            "gain_vs_proposal": c_pr - c_dp,
                            "mean_arrival_frac_600": mean(v["arr600_frac"] for v in m_dp.values()),
                            "mean_overrides": mean(v["overrides"] for v in m_dp.values()),
                        }
                    )
    return rows


def execute_no_harm(
    pool: ProcessPoolExecutor,
    out: Path,
    sites: list[str],
    site_assets: dict,
    frozen: dict,
    stage18_dir: Path,
    home: Path,
    binary: Path,
    binary_sha: str,
    smoke: bool,
    s27_dir: Path,
    s28_dir: Path,
    s29_dir: Path,
    runner_fn=run_rollout,
) -> dict:
    reps = 200 if smoke else 10000
    prior_seeds = set(int(s) for s in frozen["prior_seeds"])

    all_eval_rows = []
    ctrl_rows = []
    paired_routes_all = []
    paired_summary_all = []
    no_harm_rows = []
    batch_breakdown_rows = []
    worst_rows_all = []
    parity_rows_all = []
    four_regime_rows = []
    routes_manifest = {}
    quality_sites = {}

    for site in sites:
        sf = frozen["sites"][site]
        geo = site_assets[site]["geo"]
        net = site_assets[site]["net"]
        batches_data = sf["batches"][:1] if smoke else sf["batches"]
        batch_ids = [int(b["train_batch"]) for b in batches_data]

        # In smoke mode, verify <1e-11 parity on budget_dp (batch 0) against Stage 29 ground truth
        if smoke and runner_fn is run_rollout:
            p_routes = build_smoke_parity_routes(site, geo, sf, out / "routes" / site / "parity")
            p_jobs = [
                {
                    "site": site,
                    "split": "smoke_parity",
                    "arm": "budget_dp",
                    "policy": "budget_dp_b0",
                    "train_batch": 0,
                    "policy_spec": make_policy_spec("budget_dp", sf["batches"][0]["models"]["budget_dp"]),
                    "route": rt,
                    "stage18_dir": str(stage18_dir),
                    "network": str(net),
                    "sumo_home": str(home),
                    "binary": str(binary),
                    "cache": str(out / "parity_cache" / site / str(rt["seed"]) / "budget_dp_b0.json"),
                }
                for rt in p_routes
            ]
            p_res = run_batch(pool, p_jobs, f"Stage30-SmokeParity/{site}", runner_fn=runner_fn)
            parity_rows_all.extend(verify_smoke_parity(site, p_res, sf))

        routes = build_nonreversal_routes(site, geo, sf, out / "routes" / site, prior_seeds, smoke)
        routes_manifest[site] = routes

        jobs = []
        for rt in routes:
            for r_arm in ("proposal", "queue_gate"):
                jobs.append(
                    {
                        "site": site,
                        "split": "eval",
                        "arm": r_arm,
                        "policy": r_arm,
                        "train_batch": -1,
                        "policy_spec": make_policy_spec(r_arm),
                        "route": rt,
                        "stage18_dir": str(stage18_dir),
                        "network": str(net),
                        "sumo_home": str(home),
                        "binary": str(binary),
                        "cache": str(out / "cache" / site / str(rt["seed"]) / f"{r_arm}.json"),
                    }
                )
            for bd in batches_data:
                b = int(bd["train_batch"])
                for arm in LEARNED_ARMS:
                    pol = f"{arm}_b{b}"
                    jobs.append(
                        {
                            "site": site,
                            "split": "eval",
                            "arm": arm,
                            "policy": pol,
                            "train_batch": b,
                            "policy_spec": make_policy_spec(arm, bd["models"][arm]),
                            "route": rt,
                            "stage18_dir": str(stage18_dir),
                            "network": str(net),
                            "sumo_home": str(home),
                            "binary": str(binary),
                            "cache": str(out / "cache" / site / str(rt["seed"]) / f"{pol}.json"),
                        }
                    )

        res = run_batch(pool, jobs, f"Stage30-NoHarm/{site}", runner_fn=runner_fn)
        all_eval_rows.extend(res)

        agg_idx, raw_idx = aggregate_site_routes(routes, res, list(ALL_ARMS), RULE_ARMS, batch_ids)

        # Controller summary per profile
        for arm in ALL_ARMS:
            raw_arm = [r for r in res if r["arm"] == arm]
            for prof in ("all", *PROFILES):
                sub = [agg_idx[(rt["sha256"], arm)] for rt in routes if prof == "all" or rt["profile"] == prof]
                ctrl_rows.append(
                    {
                        "site": site,
                        "vehicles": int(sf["vehicles"]),
                        "arm": arm,
                        "profile": prof,
                        "routes": len(sub),
                        "train_batches": 1 if arm in RULE_ARMS else len(batch_ids),
                        "mean_cost_600": mean(r["cost_600"] for r in sub),
                        "mean_cost_900": mean(r["cost_900"] for r in sub),
                        "mean_cost_1800": mean(r["cost_1800"] for r in sub),
                        "mean_arrival_frac_600": mean(r["arrived_600"] / r["vehicles"] for r in sub),
                        "mean_arrival_frac_900": mean(r["arrived_900"] / r["vehicles"] for r in sub),
                        "mean_arrival_frac_1800": mean(r["arrived_1800"] / r["vehicles"] for r in sub),
                        "mean_opportunities": mean(r["opportunities"] for r in sub),
                        "mean_overrides": mean(r["overrides"] for r in sub),
                        "zero_override_routes": sum(1 for r in sub if r["overrides"] <= 1e-9),
                        "mean_switches": mean(r["switches"] for r in sub),
                        "unfinished_raw_runs": sum(1 for r in raw_arm if int(r["unfinished"]) > 0) if prof == "all" else None,
                        "collisions_total": sum(int(r["collisions"]) for r in raw_arm) if prof == "all" else None,
                        "teleports_total": sum(int(r["teleports"]) for r in raw_arm) if prof == "all" else None,
                    }
                )

        # Per-batch breakdown
        for bd in batches_data:
            b = int(bd["train_batch"])
            for prof in ("all", *PROFILES):
                sub_rt = routes if prof == "all" else [rt for rt in routes if rt["profile"] == prof]
                qg_m = mean(float(raw_idx[(rt["sha256"], "queue_gate", -1)]["cost_1800"]) for rt in sub_rt)
                pr_m = mean(float(raw_idx[(rt["sha256"], "proposal", -1)]["cost_1800"]) for rt in sub_rt)
                fu_m = mean(float(raw_idx[(rt["sha256"], "full_query", b)]["cost_1800"]) for rt in sub_rt)
                for arm in LEARNED_ARMS:
                    sub_b = [raw_idx[(rt["sha256"], arm, b)] for rt in sub_rt]
                    c_m = mean(float(x["cost_1800"]) for x in sub_b)
                    batch_breakdown_rows.append(
                        {
                            "site": site,
                            "train_batch": b,
                            "profile": prof,
                            "arm": arm,
                            "mean_cost_1800": c_m,
                            "gain_vs_queue_gate": qg_m - c_m,
                            "gain_vs_proposal": pr_m - c_m,
                            "gain_vs_batch_full": fu_m - c_m,
                            "mean_overrides": mean(float(x["overrides"]) for x in sub_b),
                        }
                    )

        # Paired summaries, No-Harm table & worst routes
        for cand, ctrl, is_primary in COMPARISONS:
            prows_all, _ = paired_comparison(routes, agg_idx, raw_idx, cand, ctrl, RULE_ARMS, batch_ids, reps, BOOTSTRAP_SEED)
            if is_primary:
                paired_routes_all.extend(prows_all)
            if cand == "budget_dp" and ctrl in ("queue_gate", "proposal"):
                worst_rows_all.extend(sorted(prows_all, key=lambda r: r["gain_1800"])[:15])
            for prof in ("all", *PROFILES):
                sub_rt = routes if prof == "all" else [rt for rt in routes if rt["profile"] == prof]
                _, st = paired_comparison(sub_rt, agg_idx, raw_idx, cand, ctrl, RULE_ARMS, batch_ids, reps, BOOTSTRAP_SEED)
                rec = {
                    "site": site,
                    "profile": prof,
                    "primary": int(is_primary and prof == "all"),
                    "candidate": cand,
                    "control": ctrl,
                    **st,
                }
                paired_summary_all.append(rec)
                if cand in ("budget_dp", "budget_greedy") and ctrl in ("queue_gate", "proposal", "full_query", "budget_even"):
                    nh = classify_no_harm(st, margin=NO_HARM_MARGIN)
                    no_harm_rows.append(
                        {
                            "site": site,
                            "profile": prof,
                            "candidate": cand,
                            "control": ctrl,
                            "routes": st["routes"],
                            "mean_candidate_cost_1800": st["mean_candidate_cost_1800"],
                            "mean_control_cost_1800": st["mean_control_cost_1800"],
                            "mean_gain_1800": st["mean_gain_1800"],
                            "ci_low_95": st["ci_low_95"],
                            "ci_high_95": st["ci_high_95"],
                            "one_sided_low_95": st["one_sided_low_95"],
                            "joint_ci_low_95": st["joint_ci_low_95"],
                            "joint_ci_high_95": st["joint_ci_high_95"],
                            "joint_one_sided_low_95": st["joint_one_sided_low_95"],
                            "worst_gain_1800": st["worst_gain_1800"],
                            "wins": st["wins"],
                            "losses": st["losses"],
                            "ties": st["ties"],
                            **nh,
                        }
                    )

        # Build 4-regime generalization rows (formal mode only)
        if not smoke:
            rev_rows = _load_reversal_regime_stats(
                site, sf, frozen["traffic_sha256"], binary_sha, s27_dir, s28_dir, s29_dir
            )
            four_regime_rows.extend(rev_rows)
            for prof in PROFILES:
                sub_rt = [rt for rt in routes if rt["profile"] == prof]
                qg_c = mean(agg_idx[(rt["sha256"], "queue_gate")]["cost_1800"] for rt in sub_rt)
                pr_c = mean(agg_idx[(rt["sha256"], "proposal")]["cost_1800"] for rt in sub_rt)
                for arm in ALL_ARMS:
                    sub_a = [agg_idx[(rt["sha256"], arm)] for rt in sub_rt]
                    c18 = mean(r["cost_1800"] for r in sub_a)
                    four_regime_rows.append(
                        {
                            "site": site,
                            "vehicles": int(sf["vehicles"]),
                            "regime": prof,
                            "arm": arm,
                            "source_stage": "stage30",
                            "routes": len(sub_a),
                            "mean_cost_1800": c18,
                            "gain_vs_queue_gate": qg_c - c18,
                            "gain_vs_proposal": pr_c - c18,
                            "mean_arrival_frac_600": mean(r["arrived_600"] / r["vehicles"] for r in sub_a),
                            "mean_overrides": mean(r["overrides"] for r in sub_a),
                        }
                    )

        flags = [r for r in res if any(int(r[k]) > 0 for k in FLAGS)]
        quality_sites[site] = {
            "routes": len(routes),
            "train_batches": len(batch_ids),
            "total_rollouts": len(res),
            "flagged_rollouts": len(flags),
            "unfinished_rollouts": sum(1 for r in res if int(r["unfinished"]) > 0),
            "collisions_total": sum(int(r["collisions"]) for r in res),
            "teleports_total": sum(int(r["teleports"]) for r in res),
        }

    q_obj = {
        "stage": "stage30_nonreversal_no_harm",
        "smoke": smoke,
        "no_harm_margin_seconds": NO_HARM_MARGIN,
        "sites": quality_sites,
        "total_flagged": sum(v["flagged_rollouts"] for v in quality_sites.values()),
    }

    with TemporaryDirectory(dir=out) as td:
        tp = Path(td)
        tables = {
            "controller_summary.csv": ctrl_rows,
            "paired_summary.csv": paired_summary_all,
            "no_harm_summary.csv": no_harm_rows,
            "paired_routes.csv": paired_routes_all,
            "batch_breakdown.csv": batch_breakdown_rows,
            "worst_routes_no_harm.csv": worst_rows_all,
            "evaluation.csv": all_eval_rows,
        }
        if parity_rows_all:
            tables["smoke_parity_check.csv"] = parity_rows_all
        if four_regime_rows:
            tables["four_regime_matrix.csv"] = four_regime_rows
        for name, rows in tables.items():
            write_csv(tp / name, rows)
        save_json(tp / "routes.json", routes_manifest)
        save_json(tp / "quality.json", q_obj)
        for name in (*tables, "routes.json", "quality.json"):
            (tp / name).replace(out / name)

    print("\n================ STAGE 30 NON-REVERSAL NO-HARM SUMMARY ================", flush=True)
    for r in no_harm_rows:
        if r["control"] in ("queue_gate", "proposal", "full_query"):
            print(
                f"  {r['site']:11s} | {r['profile']:6s} | {r['candidate']:13s} vs {r['control']:10s}: "
                f"{r['mean_gain_1800']:+6.2f} [{r['ci_low_95']:+6.2f}, {r['ci_high_95']:+6.2f}] "
                f"(1s_lo={r['one_sided_low_95']:+6.2f}) -> {r['status']}",
                flush=True,
            )
    if four_regime_rows:
        print(f"\nAssembled four_regime_matrix.csv ({len(four_regime_rows)} rows).", flush=True)
    return q_obj


def run_self_test(project: Path) -> None:
    frozen = read_json(FROZEN_PATH)
    assert frozen["format"] == "stage30_nonreversal_no_harm_models_v1"
    s18_traffic = load_stage18_traffic(project / "stage18", expected_sha256=frozen["traffic_sha256"])

    # 1. Verify all 16 pre-fitted 18-dim weights & finite stats
    total_models = 0
    for site in ALL_SITES:
        sf = frozen["sites"][site]
        assert len(sf["smoke4_parity_budget_dp_b0"]) == 4
        assert len(sf["batches"]) == (1 if site == "cologne1" else 3)
        for bd in sf["batches"]:
            for arm in LEARNED_ARMS:
                w = bd["models"][arm]
                assert len(w) == 18 and all(math.isfinite(x) for x in w), f"Bad weights {site} {arm}"
                total_models += 1
    assert total_models == 16, f"Expected 16 models, got {total_models}"

    # 2. Verify demand XML byte-for-byte parity against stage18/traffic.py at N=421
    dummy_geo = {
        "routes": [
            [("e_ns_in", "e_ns_out"), ("e_sn_in", "e_sn_out")],
            [("e_ew_in", "e_ew_out"), ("e_we_in", "e_we_out")],
        ]
    }
    with TemporaryDirectory() as td:
        tp = Path(td)
        for prof in ("steady", "pulse", "gradual", "late"):
            r18 = s18_traffic.demand(dummy_geo, prof, 309999001, 1, tp / f"s18_{prof}.rou.xml")
            r30 = generate_demand(dummy_geo, prof, 309999001, 1, tp / f"s30_{prof}.rou.xml", 421)
            assert r18["sha256"] == r30["sha256"], f"XML parity failed for {prof}"
            assert r18["times"] == r30["times"], f"Depart times parity failed for {prof}"

    # 3. Verify strict seed disjointness from all 428 historical seeds & across internal blocks
    prior_seeds = set(int(s) for s in frozen["prior_seeds"])
    assert len(prior_seeds) >= 400
    blocks = []
    for mode in ("smoke", "formal"):
        for site in ALL_SITES:
            cfg = SEED_CFG[mode][site]
            n_tot = 4 * int(cfg["routes_per_cell"])
            s = set(range(int(cfg["seed_base"]), int(cfg["seed_base"]) + n_tot))
            assert s.isdisjoint(prior_seeds), f"Stage 30 {mode}/{site} overlaps historical seeds"
            blocks.append(s)
    for i in range(len(blocks)):
        for j in range(i + 1, len(blocks)):
            assert blocks[i].isdisjoint(blocks[j]), "Internal Stage 30 seed overlap"

    # 4. Verify choose_policy_action & classify_no_harm edge cases
    from rollout_no_harm import choose_policy_action
    x_ov = [0.0] * 18
    x_ov[10] = -0.11
    act, tk, ov = choose_policy_action({"kind": "queue_gate"}, base=True, offer=False, x=x_ov)
    assert act is True and tk == 0 and ov == 1
    x_zero = [0.0] * 18
    act, tk, ov = choose_policy_action({"kind": "linear", "weights": [1.0] + [0.0] * 17}, base=True, offer=False, x=x_zero)
    assert act is True and tk == 0 and ov == 1

    assert classify_no_harm({"ci_low_95": 0.5, "ci_high_95": 2.0, "one_sided_low_95": 0.7})["status"] == "SUPERIOR"
    assert classify_no_harm({"ci_low_95": -1.2, "ci_high_95": 0.8, "one_sided_low_95": -1.0})["status"] == "NO_HARM_PASS"
    assert classify_no_harm({"ci_low_95": -2.5, "ci_high_95": -0.2, "one_sided_low_95": -2.1})["status"] == "BORDERLINE"
    assert classify_no_harm({"ci_low_95": -4.0, "ci_high_95": -1.8, "one_sided_low_95": -3.5})["status"] == "SEVERE_HARM"

    print(
        f"Stage 30 self-test PASSED (models={total_models}, prior_seeds_checked={len(prior_seeds)}, "
        f"XML parity OK, no-harm logic OK).",
        flush=True,
    )


def launch(args) -> None:
    project = args.project.resolve()
    if args.self_test:
        run_self_test(project)
        return

    frozen = read_json(FROZEN_PATH)
    stage18_dir = (project / "stage18").resolve()
    s18_traffic = load_stage18_traffic(stage18_dir, expected_sha256=frozen["traffic_sha256"])

    home, binary, version, binary_sha = locate_sumo(project, frozen, args.allow_different_sumo_sha)

    sites = list(ALL_SITES) if args.sites == "both" else [args.sites]
    smoke = bool(args.smoke)

    site_assets = {}
    net_overrides = {"cologne1": args.cologne_net, "ingolstadt1": args.ingolstadt_net}
    for site in sites:
        net = s18_traffic.locate(SimpleNamespace(project=project, site=site, net=net_overrides[site]))
        net_sha = sha256_file(net)
        expected_net = frozen["sites"][site]["network_sha256"]
        if net_sha != expected_net:
            raise ValueError(f"{site} network SHA256 mismatch: {net_sha} vs {expected_net}")
        site_assets[site] = {"net": net, "net_sha": net_sha, "geo": s18_traffic.network(net)}

    default_dir = "nonreversal_no_harm_smoke" if smoke else "nonreversal_no_harm"
    out = (args.out or project / "runs" / "stage30" / default_dir).resolve()

    s27_dir = (args.stage27_results or project / "runs" / "stage27" / "ingolstadt_load_regime").resolve()
    s28_dir = (args.stage28_results or project / "runs" / "stage28" / "cologne_symmetric_panel").resolve()
    s29_dir = (args.stage29_results or project / "runs" / "stage29" / "budget_pareto").resolve()

    study = {
        "stage": "stage30_nonreversal_no_harm",
        "smoke": smoke,
        "sites": sites,
        "profiles": list(PROFILES),
        "arms": list(ALL_ARMS),
        "horizon": HORIZON,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "no_harm_margin_seconds": NO_HARM_MARGIN,
        "seed_cfg": {s: SEED_CFG["smoke" if smoke else "formal"][s] for s in sites},
        "sumo_version": version,
        "sumo_binary_sha256": binary_sha,
        "stage18_traffic_sha256": frozen["traffic_sha256"],
        "frozen_models_sha256": sha256_file(FROZEN_PATH),
        "networks_sha256": {s: site_assets[s]["net_sha"] for s in sites},
        "source_sha256": {
            f.name: sha256_file(f) for f in sorted(ROOT.iterdir()) if f.suffix in (".py", ".json")
        },
    }

    print(
        f"Stage 30 Non-Reversal No-Harm ({'SMOKE' if smoke else 'FORMAL'}) | "
        f"sites={sites} | workers={args.workers} -> {out}",
        flush=True,
    )

    with output_lock(out):
        freeze_study(out, study)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            execute_no_harm(
                pool, out, sites, site_assets, frozen,
                stage18_dir, home, binary, binary_sha, smoke,
                s27_dir, s28_dir, s29_dir,
            )

    print(f"Completed Stage 30 in {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--sites", choices=["both", "cologne1", "ingolstadt1"], default="both")
    parser.add_argument("--cologne-net", type=Path)
    parser.add_argument("--ingolstadt-net", type=Path)
    parser.add_argument("--stage27-results", type=Path)
    parser.add_argument("--stage28-results", type=Path)
    parser.add_argument("--stage29-results", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--allow-different-sumo-sha", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if args.smoke and args.formal:
        parser.error("Cannot pass both --smoke and --formal")
    try:
        launch(args)
    except (OSError, ValueError, KeyError, ImportError, RuntimeError, subprocess.SubprocessError) as err:
        parser.exit(1, f"Stage 30 error: {err}\n")


if __name__ == "__main__":
    main()
