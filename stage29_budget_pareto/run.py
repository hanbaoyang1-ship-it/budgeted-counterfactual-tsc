"""Stage 29: Dual-Site Query-Budget Pareto Sensitivity Curve (Zero Retraining).

Evaluates 5 query-budget tiers (endpoint, 10%, 25%, 50%, full) x 4 cut-selection
methods (random, even, greedy, dp) plus rule baselines (proposal, queue_gate) on
cologne1 (421 veh, 1 training batch) and ingolstadt1 (760 veh, 3 training batches),
using 60 stratified reversal routes per site (4 routes/site in --smoke mode with
strict <1e-11 parity verification against archived Stage 24/27 ground truth).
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

from rollout_pareto import (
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
from stats_pareto import (
    FLAGS,
    aggregate_site_routes,
    paired_comparison,
)


ROOT = Path(__file__).resolve().parent
FROZEN_PATH = ROOT / "frozen_pareto_models.json"
ALL_SITES = ("cologne1", "ingolstadt1")
RULE_ARMS = {"proposal", "queue_gate"}

PARETO_TIERS = ("b10", "b25", "b50")
PARETO_METHODS = ("random", "even", "greedy", "dp")
PARETO_LEARNED_ARMS = (
    "endpoint",
    *(f"{t}_{m}" for t in PARETO_TIERS for m in PARETO_METHODS),
    "full",
)
PARETO_ALL_ARMS = ("proposal", "queue_gate", *PARETO_LEARNED_ARMS)
BOOTSTRAP_SEED = 290731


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


def build_reversal_panel(
    site: str,
    geo: dict,
    site_frozen: dict,
    out_routes_dir: Path,
    smoke: bool,
) -> list[dict]:
    """Generate the exact 60-route (formal) or 4-route (smoke) reversal panel & assert SHA256."""
    n_veh = int(site_frozen["vehicles"])
    specs = site_frozen["smoke4_parity_b25_greedy_b0"] if smoke else site_frozen["panel60"]
    routes = []
    for sp in specs:
        dest = out_routes_dir / f"{sp['profile']}_n{n_veh}_{sp['seed']}.rou.xml"
        r = generate_demand(geo, sp["profile"], int(sp["seed"]), int(sp["orient"]), dest, n_veh)
        if r["sha256"] != sp["sha256"]:
            raise ValueError(
                f"Generated reversal route SHA256 mismatch for {site} seed={sp['seed']}: "
                f"{r['sha256']} vs {sp['sha256']}"
            )
        routes.append(r)
    return routes


def load_verified_archive_index(
    site: str,
    archive_dir: Path,
    site_frozen: dict,
    traffic_sha: str,
    binary_sha: str,
) -> dict[tuple[str, str, int], dict]:
    """Load verified clean formal archive rows from Stage 28 (cologne1) or Stage 27 (ingolstadt1)."""
    study_path = archive_dir / "study.json"
    if not study_path.is_file():
        return {}
    study = read_json(study_path)
    if study.get("smoke") is not False:
        return {}
    if (
        study.get("network_sha256") != site_frozen["network_sha256"]
        or study.get("sumo_binary_sha256") != binary_sha
        or study.get("stage18_traffic_sha256") != traffic_sha
    ):
        print(f"[WarmStart] Skipping {archive_dir}: study hashes differ.", flush=True)
        return {}

    index: dict[tuple[str, str, int], dict] = {}
    if site == "cologne1":
        csv_path = archive_dir / "evaluation_all6.csv"
        if not csv_path.is_file():
            return {}
        pol_to_key = {
            "proposal": ("proposal", -1),
            "queue_gate": ("queue_gate", -1),
            "full_query": ("full", 0),
            "budget_greedy": ("b25_greedy", 0),
            "budget_even": ("b25_even", 0),
        }
        with csv_path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                pol = row["policy"]
                if pol not in pol_to_key:
                    continue
                canonical_arm, batch = pol_to_key[pol]
                index[(row["route_sha256"], canonical_arm, batch)] = row
    elif site == "ingolstadt1":
        csv_path = archive_dir / "evaluation.csv"
        if not csv_path.is_file():
            return {}
        arm_map = {
            "proposal": "proposal",
            "queue_gate": "queue_gate",
            "retrain_full_query": "full",
            "retrain_budget_greedy": "b25_greedy",
            "retrain_budget_even": "b25_even",
        }
        with csv_path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                arm = row["arm"]
                if arm not in arm_map:
                    continue
                batch = int(row["train_batch"])
                index[(row["route_sha256"], arm_map[arm], batch)] = row
    return index


def try_warm_start_jobs(
    jobs: list[dict],
    archive_index: dict[tuple[str, str, int], dict],
    label: str,
) -> int:
    """Populate atomic cache from verified Stage 27/28 clean rows."""
    if not archive_index:
        return 0
    imported = 0
    for job in jobs:
        cache_path = Path(job["cache"])
        if cache_path.is_file():
            continue
        key = (job["route"]["sha256"], job["arm"], int(job["train_batch"]))
        src = archive_index.get(key)
        if src is None:
            continue
        rt = job["route"]
        opp = int(src["opportunities"])
        ov = int(src["overrides"])
        norm = {
            "site": job["site"],
            "arm": job["arm"],
            "policy": job["policy"],
            "train_batch": int(job["train_batch"]),
            "budget_tier": job["budget_tier"],
            "method": job["method"],
            "seed": int(src["seed"]),
            "profile": str(src["profile"]),
            "orientation": int(src["orientation"]),
            "route_sha256": str(src["route_sha256"]),
            "vehicles": int(src["vehicles"]),
            "horizon": HORIZON,
            "cost_600": float(src["cost_600"]),
            "arrived_600": int(src["arrived_600"]),
            "cost_900": float(src["cost_900"]),
            "arrived_900": int(src["arrived_900"]),
            "cost_1800": float(src["cost_1800"]),
            "arrived_1800": int(src["arrived_1800"]),
            "unfinished": int(src["unfinished"]),
            "collisions": int(src["collisions"]),
            "teleports": int(src["teleports"]),
            "opportunities": opp,
            "overrides": ov,
            "taken": opp - ov,
            "switches": int(src["switches"]),
            "wall": 0.0,
            "from_archive": 1,
        }
        if (
            norm["seed"] != int(rt["seed"])
            or norm["profile"] != rt["profile"]
            or norm["orientation"] != int(rt["orient"])
            or norm["vehicles"] != int(rt["vehicles"])
        ):
            raise ValueError(f"WarmStart metadata mismatch at seed={rt['seed']}")
        verify_accounting(norm, rt)
        save_json(cache_path, norm)
        imported += 1
    if imported:
        print(f"[WarmStart/{label}] Reused {imported} verified rollouts from prior archive.", flush=True)
    return imported


def verify_smoke_parity(site: str, results: list[dict], site_frozen: dict) -> list[dict]:
    refs = {int(r["seed"]): r for r in site_frozen["smoke4_parity_b25_greedy_b0"]}
    parity_rows = []
    for row in results:
        if row["site"] == site and row["arm"] == "b25_greedy" and int(row["train_batch"]) == 0:
            seed = int(row["seed"])
            ref = refs[seed]
            diffs = {
                f"diff_cost_{cp}": abs(float(row[f"cost_{cp}"]) - float(ref[f"cost_{cp}"]))
                for cp in (600, 900, 1800)
            }
            int_checks = ("arrived_600", "arrived_900", "arrived_1800", "opportunities", "overrides", "switches")
            int_mm = {k: int(row[k]) - int(ref[k]) for k in int_checks if int(row[k]) != int(ref[k])}
            parity_rows.append(
                {
                    "site": site,
                    "seed": seed,
                    "profile": row["profile"],
                    "orientation": row["orientation"],
                    **diffs,
                    "int_mismatches": len(int_mm),
                    "matched": int(max(diffs.values()) < 1e-11 and not int_mm),
                }
            )
            if max(diffs.values()) >= 1e-11 or int_mm:
                raise RuntimeError(
                    f"Smoke parity FAILED on {site} seed={seed}: diffs={diffs}, int_mismatches={int_mm}"
                )
    if len(parity_rows) != len(refs):
        raise RuntimeError(f"Smoke parity checked {len(parity_rows)}/{len(refs)} routes for {site}.")
    print(f"[SmokeParity/{site}] ALL {len(parity_rows)} routes matched archived ground truth (<1e-11)!", flush=True)
    return parity_rows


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


def execute_pareto(
    pool: ProcessPoolExecutor,
    out: Path,
    sites: list[str],
    site_assets: dict,
    frozen: dict,
    archive_indices: dict,
    stage18_dir: Path,
    home: Path,
    binary: Path,
    smoke: bool,
    warm_start: bool,
    runner_fn=run_rollout,
) -> dict:
    reps = 200 if smoke else 10000
    all_eval_rows = []
    pareto_summary_rows = []
    pareto_paired_rows = []
    batch_breakdown_rows = []
    parity_rows_all = []
    quality_sites = {}

    for site in sites:
        sf = frozen["sites"][site]
        geo = site_assets[site]["geo"]
        net = site_assets[site]["net"]
        routes = build_reversal_panel(site, geo, sf, out / "routes" / site, smoke)
        batches_data = sf["batches"][:1] if smoke else sf["batches"]
        batch_ids = [int(b["train_batch"]) for b in batches_data]

        jobs = []
        for rt in routes:
            for r_arm in ("proposal", "queue_gate"):
                jobs.append(
                    {
                        "site": site,
                        "arm": r_arm,
                        "policy": r_arm,
                        "train_batch": -1,
                        "budget_tier": "rule",
                        "method": r_arm,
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
                for arm in PARETO_LEARNED_ARMS:
                    st = bd["stats"][arm]
                    pol = f"{arm}_b{b}"
                    jobs.append(
                        {
                            "site": site,
                            "arm": arm,
                            "policy": pol,
                            "train_batch": b,
                            "budget_tier": st["budget_tier"],
                            "method": st["method"],
                            "policy_spec": make_policy_spec(arm, bd["models"][arm]),
                            "route": rt,
                            "stage18_dir": str(stage18_dir),
                            "network": str(net),
                            "sumo_home": str(home),
                            "binary": str(binary),
                            "cache": str(out / "cache" / site / str(rt["seed"]) / f"{pol}.json"),
                        }
                    )

        if warm_start and not smoke:
            try_warm_start_jobs(jobs, archive_indices.get(site, {}), site)

        res = run_batch(pool, jobs, f"Stage29-Pareto/{site}", runner_fn=runner_fn)
        all_eval_rows.extend(res)

        if smoke and runner_fn is run_rollout:
            parity_rows_all.extend(verify_smoke_parity(site, res, sf))

        agg_idx, raw_idx = aggregate_site_routes(routes, res, list(PARETO_ALL_ARMS), RULE_ARMS, batch_ids)

        # Per-batch breakdown for open-loop vs closed-loop analysis
        for bd in batches_data:
            b = int(bd["train_batch"])
            qg_mean = mean(float(raw_idx[(rt["sha256"], "queue_gate", -1)]["cost_1800"]) for rt in routes)
            full_mean = mean(float(raw_idx[(rt["sha256"], "full", b)]["cost_1800"]) for rt in routes)
            for arm in PARETO_LEARNED_ARMS:
                st = bd["stats"][arm]
                sub_b = [raw_idx[(rt["sha256"], arm, b)] for rt in routes]
                c_mean = mean(float(x["cost_1800"]) for x in sub_b)
                batch_breakdown_rows.append(
                    {
                        "site": site,
                        "train_batch": b,
                        "arm": arm,
                        "budget_tier": st["budget_tier"],
                        "method": st["method"],
                        "queries_total": st["queries_total"],
                        "query_frac_of_full": st["query_frac_of_full"],
                        "sim_wall_sum_sec": st["sim_wall_sum_sec"],
                        "design_loss": st["design_loss"],
                        "score_mse": st["score_mse"],
                        "label_mse": st["label_mse"],
                        "mean_cost_1800": c_mean,
                        "gain_vs_queue_gate": qg_mean - c_mean,
                        "gain_vs_batch_full": full_mean - c_mean,
                        "mean_overrides": mean(float(x["overrides"]) for x in sub_b),
                    }
                )

        # Main Pareto summary row per arm
        for arm in PARETO_ALL_ARMS:
            sub_agg = [agg_idx[(rt["sha256"], arm)] for rt in routes]
            raw_arm = [x for x in res if x["arm"] == arm]
            unfin_raw = sum(1 for x in raw_arm if int(x["unfinished"]) > 0)
            coll_raw = sum(int(x["collisions"]) for x in raw_arm)
            tele_raw = sum(int(x["teleports"]) for x in raw_arm)

            if arm in RULE_ARMS:
                tier = "rule"
                method = arm
                open_stats = {
                    "queries_total": 0.0,
                    "queries_interior": 0.0,
                    "full_queries": mean(float(bd["stats"]["full"]["queries_total"]) for bd in batches_data),
                    "query_frac_of_full": 0.0,
                    "query_reduction_pct": 100.0,
                    "sim_wall_sum_sec": 0.0,
                    "wall_reduction_pct": 100.0,
                    "design_loss": None,
                    "score_mse": None,
                    "label_mse": None,
                }
            else:
                tier = batches_data[0]["stats"][arm]["budget_tier"]
                method = batches_data[0]["stats"][arm]["method"]
                open_stats = {
                    k: mean(float(bd["stats"][arm][k]) for bd in batches_data)
                    for k in (
                        "queries_total",
                        "queries_interior",
                        "full_queries",
                        "query_frac_of_full",
                        "query_reduction_pct",
                        "sim_wall_sum_sec",
                        "wall_reduction_pct",
                        "design_loss",
                        "score_mse",
                        "label_mse",
                    )
                }

            _, vs_qg = paired_comparison(routes, agg_idx, raw_idx, arm, "queue_gate", RULE_ARMS, batch_ids, reps, BOOTSTRAP_SEED)
            _, vs_prop = paired_comparison(routes, agg_idx, raw_idx, arm, "proposal", RULE_ARMS, batch_ids, reps, BOOTSTRAP_SEED + 1)
            _, vs_full = paired_comparison(routes, agg_idx, raw_idx, arm, "full", RULE_ARMS, batch_ids, reps, BOOTSTRAP_SEED + 2)

            if tier in PARETO_TIERS:
                even_arm = f"{tier}_even"
                _, vs_even = paired_comparison(routes, agg_idx, raw_idx, arm, even_arm, RULE_ARMS, batch_ids, reps, BOOTSTRAP_SEED + 3)
                even_fields = {
                    "gain_vs_same_tier_even": vs_even["mean_gain_1800"],
                    "ci_low_vs_even": vs_even["ci_low_95"],
                    "ci_high_vs_even": vs_even["ci_high_95"],
                }
            else:
                even_fields = {
                    "gain_vs_same_tier_even": None,
                    "ci_low_vs_even": None,
                    "ci_high_vs_even": None,
                }

            pareto_summary_rows.append(
                {
                    "site": site,
                    "vehicles": int(sf["vehicles"]),
                    "routes": len(routes),
                    "train_batches": len(batch_ids),
                    "arm": arm,
                    "budget_tier": tier,
                    "method": method,
                    **open_stats,
                    "mean_cost_600": mean(r["cost_600"] for r in sub_agg),
                    "mean_cost_900": mean(r["cost_900"] for r in sub_agg),
                    "mean_cost_1800": mean(r["cost_1800"] for r in sub_agg),
                    "mean_arrival_frac_600": mean(r["arrived_600"] / r["vehicles"] for r in sub_agg),
                    "mean_arrival_frac_900": mean(r["arrived_900"] / r["vehicles"] for r in sub_agg),
                    "mean_arrival_frac_1800": mean(r["arrived_1800"] / r["vehicles"] for r in sub_agg),
                    "mean_opportunities": mean(r["opportunities"] for r in sub_agg),
                    "mean_overrides": mean(r["overrides"] for r in sub_agg),
                    "mean_switches": mean(r["switches"] for r in sub_agg),
                    "gain_vs_queue_gate": vs_qg["mean_gain_1800"],
                    "ci_low_vs_qg": vs_qg["ci_low_95"],
                    "ci_high_vs_qg": vs_qg["ci_high_95"],
                    "joint_ci_low_vs_qg": vs_qg["joint_ci_low_95"],
                    "joint_ci_high_vs_qg": vs_qg["joint_ci_high_95"],
                    "gain_vs_proposal": vs_prop["mean_gain_1800"],
                    "ci_low_vs_proposal": vs_prop["ci_low_95"],
                    "ci_high_vs_proposal": vs_prop["ci_high_95"],
                    "gain_vs_full": vs_full["mean_gain_1800"],
                    "ci_low_vs_full": vs_full["ci_low_95"],
                    "ci_high_vs_full": vs_full["ci_high_95"],
                    "one_sided_low_vs_full": vs_full["one_sided_low_95"],
                    "joint_one_sided_low_vs_full": vs_full["joint_one_sided_low_95"],
                    **even_fields,
                    "unfinished_raw_runs": unfin_raw,
                    "collisions_total": coll_raw,
                    "teleports_total": tele_raw,
                }
            )

        # Focused head-to-head paired table across tiers & methods
        for tier in PARETO_TIERS:
            for cand_m, ctrl_m in (
                ("greedy", "even"),
                ("greedy", "random"),
                ("dp", "greedy"),
                ("dp", "even"),
                ("dp", "random"),
            ):
                cand_a, ctrl_a = f"{tier}_{cand_m}", f"{tier}_{ctrl_m}"
                _, st_pair = paired_comparison(routes, agg_idx, raw_idx, cand_a, ctrl_a, RULE_ARMS, batch_ids, reps, BOOTSTRAP_SEED + 11)
                pareto_paired_rows.append(
                    {"site": site, "budget_tier": tier, "candidate": cand_a, "control": ctrl_a, **st_pair}
                )
        for cand_a in (
            "endpoint",
            "b10_random", "b10_even", "b10_greedy", "b10_dp",
            "b25_random", "b25_even", "b25_greedy", "b25_dp",
            "b50_random", "b50_even", "b50_greedy", "b50_dp",
        ):
            _, st_full = paired_comparison(routes, agg_idx, raw_idx, cand_a, "full", RULE_ARMS, batch_ids, reps, BOOTSTRAP_SEED + 23)
            pareto_paired_rows.append(
                {"site": site, "budget_tier": cand_a.split("_")[0], "candidate": cand_a, "control": "full", **st_full}
            )

        flags = [r for r in res if any(int(r[k]) > 0 for k in FLAGS)]
        quality_sites[site] = {
            "routes": len(routes),
            "train_batches": len(batch_ids),
            "total_rollouts": len(res),
            "from_archive_rollouts": sum(int(r.get("from_archive", 0)) for r in res),
            "newly_simulated_rollouts": sum(1 for r in res if int(r.get("from_archive", 0)) == 0),
            "flagged_rollouts": len(flags),
        }

    q_obj = {
        "stage": "stage29_budget_pareto",
        "smoke": smoke,
        "sites": quality_sites,
        "total_flagged": sum(v["flagged_rollouts"] for v in quality_sites.values()),
    }

    with TemporaryDirectory(dir=out) as td:
        tp = Path(td)
        tables = {
            "pareto_summary.csv": pareto_summary_rows,
            "pareto_paired_summary.csv": pareto_paired_rows,
            "pareto_batch_breakdown.csv": batch_breakdown_rows,
            "evaluation.csv": all_eval_rows,
        }
        if parity_rows_all:
            tables["smoke_parity_check.csv"] = parity_rows_all
        for name, rows in tables.items():
            write_csv(tp / name, rows)
        save_json(tp / "quality.json", q_obj)
        for name in (*tables, "quality.json"):
            (tp / name).replace(out / name)

    print("\n================ STAGE 29 QUERY-BUDGET PARETO SUMMARY ================", flush=True)
    for r in pareto_summary_rows:
        if r["method"] in ("queue_gate", "proposal", "endpoint", "random", "even", "greedy", "dp", "full"):
            print(
                f"  {r['site']:11s} | {r['arm']:12s} | q={r['queries_total']:5.1f} ({100*r['query_frac_of_full']:5.1f}%) | "
                f"cost={r['mean_cost_1800']:6.2f} | vs_qg={r['gain_vs_queue_gate']:+6.2f} | vs_full={r['gain_vs_full']:+6.2f}",
                flush=True,
            )
    return q_obj


def run_self_test(project: Path) -> None:
    frozen = read_json(FROZEN_PATH)
    assert frozen["format"] == "stage29_budget_pareto_models_v1"
    s18_traffic = load_stage18_traffic(project / "stage18", expected_sha256=frozen["traffic_sha256"])

    # 1. Verify all 56 pre-fitted 18-dim weights & finite open-loop stats
    total_models = 0
    for site in ALL_SITES:
        sf = frozen["sites"][site]
        assert len(sf["panel60"]) == 60
        assert len(sf["smoke4_parity_b25_greedy_b0"]) == 4
        assert len(sf["batches"]) == (1 if site == "cologne1" else 3)
        for bd in sf["batches"]:
            for arm in PARETO_LEARNED_ARMS:
                w = bd["models"][arm]
                assert len(w) == 18 and all(math.isfinite(x) for x in w), f"Bad weights {site} {arm}"
                st = bd["stats"][arm]
                assert st["queries_total"] > 0 and math.isfinite(st["score_mse"])
                total_models += 1
    assert total_models == 56, f"Expected 56 models, got {total_models}"

    # 2. Verify demand XML byte-for-byte parity against stage18/traffic.py at N=421
    dummy_geo = {
        "routes": [
            [("e_ns_in", "e_ns_out"), ("e_sn_in", "e_sn_out")],
            [("e_ew_in", "e_ew_out"), ("e_we_in", "e_we_out")],
        ]
    }
    with TemporaryDirectory() as td:
        tp = Path(td)
        for prof in ("gradual", "late", "steady", "pulse"):
            r18 = s18_traffic.demand(dummy_geo, prof, 299999001, 1, tp / f"s18_{prof}.rou.xml")
            r29 = generate_demand(dummy_geo, prof, 299999001, 1, tp / f"s29_{prof}.rou.xml", 421)
            assert r18["sha256"] == r29["sha256"], f"XML parity failed for {prof}"
            assert r18["times"] == r29["times"], f"Depart times parity failed for {prof}"

    # 3. Verify choose_policy_action sign & tie conventions
    from rollout_pareto import choose_policy_action
    x_ov = [0.0] * 18
    x_ov[10] = -0.11
    act, tk, ov = choose_policy_action({"kind": "queue_gate"}, base=True, offer=False, x=x_ov)
    assert act is True and tk == 0 and ov == 1
    x_zero = [0.0] * 18
    act, tk, ov = choose_policy_action({"kind": "linear", "weights": [1.0] + [0.0] * 17}, base=True, offer=False, x=x_zero)
    assert act is True and tk == 0 and ov == 1

    print(
        f"Stage 29 self-test PASSED (models={total_models}, stage18/traffic.py safe-load & XML parity OK, sign checks OK).",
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

    default_dir = "budget_pareto_smoke" if smoke else "budget_pareto"
    out = (args.out or project / "runs" / "stage29" / default_dir).resolve()

    warm_start = (not args.no_warm_start) and (not smoke)
    archive_indices = {}
    if warm_start:
        s28_dir = (args.stage28_results or project / "runs" / "stage28" / "cologne_symmetric_panel").resolve()
        s27_dir = (args.stage27_results or project / "runs" / "stage27" / "ingolstadt_load_regime").resolve()
        if "cologne1" in sites:
            archive_indices["cologne1"] = load_verified_archive_index(
                "cologne1", s28_dir, frozen["sites"]["cologne1"], frozen["traffic_sha256"], binary_sha
            )
        if "ingolstadt1" in sites:
            archive_indices["ingolstadt1"] = load_verified_archive_index(
                "ingolstadt1", s27_dir, frozen["sites"]["ingolstadt1"], frozen["traffic_sha256"], binary_sha
            )

    study = {
        "stage": "stage29_budget_pareto",
        "smoke": smoke,
        "sites": sites,
        "horizon": HORIZON,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "tiers": ["endpoint", *PARETO_TIERS, "full"],
        "methods": list(PARETO_METHODS),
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
        f"Stage 29 Budget Pareto ({'SMOKE' if smoke else 'FORMAL'}) | "
        f"sites={sites} | workers={args.workers} -> {out}",
        flush=True,
    )

    with output_lock(out):
        freeze_study(out, study)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            execute_pareto(
                pool, out, sites, site_assets, frozen, archive_indices,
                stage18_dir, home, binary, smoke, warm_start
            )

    print(f"Completed Stage 29 in {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--sites", choices=["both", "cologne1", "ingolstadt1"], default="both")
    parser.add_argument("--cologne-net", type=Path)
    parser.add_argument("--ingolstadt-net", type=Path)
    parser.add_argument("--stage27-results", type=Path)
    parser.add_argument("--stage28-results", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-warm-start", action="store_true")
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
        parser.exit(1, f"Stage 29 error: {err}\n")


if __name__ == "__main__":
    main()
