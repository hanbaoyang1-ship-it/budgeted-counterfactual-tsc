"""Stage 32A: External Classical Traffic Baselines & Internal Component Ablations.

Evaluates 18 arms on the exact dual-site 60-route reversal panel (cologne1 421 veh,
1 training batch; ingolstadt1 760 veh, 3 batches; 1800 s horizon):
  - 6 Reference Arms (100% warm-started from Stage 29 when available, 0 new sims):
      proposal, queue_gate, full_query, budget_dp, budget_greedy, budget_even
  - 5 External Classical Traffic Baselines (600 new sims):
      base, fixed_time, actuated_gap, max_pressure_cyclic, max_pressure_acyclic
  - 7 Internal Component Ablations at identical 25% query budget B (1,680 new sims):
      f_dp, r_dp, agree (direction), both_dp_ls (estimator),
      both_dp_lam02, both_dp_lam20 (regularization), both_dp_compact7 (features)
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

from rollout_stage32a import (
    EXTERNAL_KINDS,
    HORIZON,
    QUEUE_GATE_THRESHOLD,
    ExternalTrafficController,
    choose_policy_action,
    generate_demand,
    load_stage18_traffic,
    read_json,
    run_rollout,
    save_json,
    sha256_file,
    verify_accounting,
)
from stats_stage32a import (
    FLAGS,
    aggregate_site_routes,
    paired_comparison,
)


ROOT = Path(__file__).resolve().parent
FROZEN_PATH = ROOT / "frozen_stage32a_models.json"
ALL_SITES = ("cologne1", "ingolstadt1")
BOOTSTRAP_SEED = 320731

RULE_REF_ARMS = ("proposal", "queue_gate")
EXTERNAL_ARMS = ("base", "fixed_time", "actuated_gap", "max_pressure_cyclic", "max_pressure_acyclic")
ALL_RULE_ARMS = set(RULE_REF_ARMS) | set(EXTERNAL_ARMS)

LEARNED_REF_ARMS = ("full_query", "budget_dp", "budget_greedy", "budget_even")
ABLATION_ARMS = ("f_dp", "r_dp", "agree", "both_dp_ls", "both_dp_lam02", "both_dp_lam20", "both_dp_compact7")
ALL_LEARNED_ARMS = (*LEARNED_REF_ARMS, *ABLATION_ARMS)
ALL_ARMS = (*EXTERNAL_ARMS, *RULE_REF_ARMS, *LEARNED_REF_ARMS, *ABLATION_ARMS)

ABLATION_GROUP = {
    "budget_dp": "main_method",
    "full_query": "reference",
    "budget_greedy": "cut_selection",
    "budget_even": "cut_selection",
    "f_dp": "direction",
    "r_dp": "direction",
    "agree": "direction",
    "both_dp_ls": "estimator",
    "both_dp_lam02": "regularization",
    "both_dp_lam20": "regularization",
    "both_dp_compact7": "features",
}

ARM_CATEGORY = {
    **{a: "external_baseline" for a in EXTERNAL_ARMS},
    **{a: "rule_reference" for a in RULE_REF_ARMS},
    **{a: "learned_reference" for a in LEARNED_REF_ARMS},
    **{a: "internal_ablation" for a in ABLATION_ARMS},
}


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


def make_policy_spec(arm: str, model_obj=None) -> dict:
    if arm in EXTERNAL_KINDS:
        return {"kind": arm}
    if arm in ("proposal", "base"):
        return {"kind": arm}
    if arm == "queue_gate":
        return {"kind": "queue_gate", "threshold": QUEUE_GATE_THRESHOLD}
    if arm == "agree":
        if not isinstance(model_obj, dict) or "left" not in model_obj or "right" not in model_obj:
            raise ValueError("Invalid agree model object")
        return {"kind": "agree", "left": model_obj["left"], "right": model_obj["right"]}
    if not isinstance(model_obj, list):
        raise ValueError(f"Missing linear weight vector for arm {arm}")
    return {"kind": "linear", "weights": model_obj}


def build_reversal_panel(
    site: str,
    geo: dict,
    site_frozen: dict,
    out_routes_dir: Path,
    smoke: bool,
) -> list[dict]:
    n_veh = int(site_frozen["vehicles"])
    specs = site_frozen["smoke4_parity_budget_dp_b0"] if smoke else site_frozen["panel60"]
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


def load_ref_archive_index(
    site: str,
    site_frozen: dict,
    traffic_sha: str,
    binary_sha: str,
    s29_dir: Path,
    s28_dir: Path,
    s27_dir: Path,
) -> dict[tuple[str, str, int], dict]:
    """Load verified clean reference rows (6 arms) prioritizing Stage 29."""
    index: dict[tuple[str, str, int], dict] = {}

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

    if _valid_study(s29_dir) and (s29_dir / "evaluation.csv").is_file():
        arm_map_29 = {
            "proposal": "proposal",
            "queue_gate": "queue_gate",
            "full": "full_query",
            "b25_dp": "budget_dp",
            "b25_greedy": "budget_greedy",
            "b25_even": "budget_even",
        }
        with (s29_dir / "evaluation.csv").open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row["site"] != site or row["arm"] not in arm_map_29:
                    continue
                index[(row["route_sha256"], arm_map_29[row["arm"]], int(row["train_batch"]))] = row

    if site == "cologne1" and _valid_study(s28_dir) and (s28_dir / "evaluation_all6.csv").is_file():
        pol_map_28 = {
            "proposal": ("proposal", -1),
            "queue_gate": ("queue_gate", -1),
            "full_query": ("full_query", 0),
            "budget_greedy": ("budget_greedy", 0),
            "budget_even": ("budget_even", 0),
        }
        with (s28_dir / "evaluation_all6.csv").open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                pol = row["policy"]
                if pol not in pol_map_28:
                    continue
                index.setdefault((row["route_sha256"], *pol_map_28[pol]), row)
    elif site == "ingolstadt1" and _valid_study(s27_dir) and (s27_dir / "evaluation.csv").is_file():
        arm_map_27 = {
            "proposal": "proposal",
            "queue_gate": "queue_gate",
            "retrain_full_query": "full_query",
            "retrain_budget_greedy": "budget_greedy",
            "retrain_budget_even": "budget_even",
        }
        with (s27_dir / "evaluation.csv").open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                arm = row["arm"]
                if arm not in arm_map_27:
                    continue
                index.setdefault((row["route_sha256"], arm_map_27[arm], int(row["train_batch"])), row)

    return index


def try_warm_start_jobs(
    jobs: list[dict],
    archive_index: dict[tuple[str, str, int], dict],
    label: str,
) -> int:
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
            "category": job["category"],
            "arm": job["arm"],
            "policy": job["policy"],
            "train_batch": int(job["train_batch"]),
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
        print(f"[WarmStart/{label}] Reused {imported} verified reference rollouts from Stage 29.", flush=True)
    return imported


def verify_smoke_parity(site: str, results: list[dict], site_frozen: dict) -> list[dict]:
    refs = {int(r["seed"]): r for r in site_frozen["smoke4_parity_budget_dp_b0"]}
    parity_rows = []
    for row in results:
        if row["site"] == site and row["arm"] == "budget_dp" and int(row["train_batch"]) == 0:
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
    print(f"[SmokeParity/{site}] ALL {len(parity_rows)} budget_dp routes matched Stage 29 (<1e-11)!", flush=True)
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


def execute_stage32a(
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
    ctrl_rows = []
    ext_paired_rows = []
    abl_paired_rows = []
    batch_rows = []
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
            for r_arm in (*EXTERNAL_ARMS, *RULE_REF_ARMS):
                jobs.append(
                    {
                        "site": site,
                        "category": ARM_CATEGORY[r_arm],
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
                for arm in ALL_LEARNED_ARMS:
                    pol = f"{arm}_b{b}"
                    jobs.append(
                        {
                            "site": site,
                            "category": ARM_CATEGORY[arm],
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

        if warm_start and not smoke:
            try_warm_start_jobs(jobs, archive_indices.get(site, {}), site)

        res = run_batch(pool, jobs, f"Stage32A/{site}", runner_fn=runner_fn)
        all_eval_rows.extend(res)

        if smoke and runner_fn is run_rollout:
            parity_rows_all.extend(verify_smoke_parity(site, res, sf))

        agg_idx, raw_idx = aggregate_site_routes(routes, res, list(ALL_ARMS), ALL_RULE_ARMS, batch_ids)

        # 1. Controller summary across all 18 arms
        for arm in ALL_ARMS:
            sub = [agg_idx[(rt["sha256"], arm)] for rt in routes]
            raw_arm = [r for r in res if r["arm"] == arm]
            if arm in ALL_RULE_ARMS:
                q_tot = 0.0
                d_loss = None
                s_mse = None
                a_grp = ARM_CATEGORY[arm]
            else:
                q_tot = mean(float(bd["stats"][arm]["queries_total"]) for bd in batches_data)
                d_loss_vals = [bd["stats"][arm].get("design_loss") for bd in batches_data]
                d_loss = mean(float(v) for v in d_loss_vals) if all(v is not None for v in d_loss_vals) else None
                s_mse_vals = [bd["stats"][arm].get("score_mse") for bd in batches_data]
                s_mse = mean(float(v) for v in s_mse_vals) if all(v is not None for v in s_mse_vals) else None
                a_grp = ABLATION_GROUP[arm]

            _, vs_dp = paired_comparison(routes, agg_idx, raw_idx, arm, "budget_dp", ALL_RULE_ARMS, batch_ids, reps, BOOTSTRAP_SEED)
            ctrl_rows.append(
                {
                    "site": site,
                    "vehicles": int(sf["vehicles"]),
                    "category": ARM_CATEGORY[arm],
                    "ablation_group": a_grp,
                    "arm": arm,
                    "routes": len(sub),
                    "train_batches": 1 if arm in ALL_RULE_ARMS else len(batch_ids),
                    "queries_total": q_tot,
                    "design_loss": d_loss,
                    "score_mse": s_mse,
                    "mean_cost_600": mean(r["cost_600"] for r in sub),
                    "mean_cost_900": mean(r["cost_900"] for r in sub),
                    "mean_cost_1800": mean(r["cost_1800"] for r in sub),
                    "gain_vs_budget_dp": vs_dp["mean_gain_1800"],
                    "ci_low_vs_dp": vs_dp["ci_low_95"],
                    "ci_high_vs_dp": vs_dp["ci_high_95"],
                    "mean_arrival_frac_600": mean(r["arrived_600"] / r["vehicles"] for r in sub),
                    "mean_arrival_frac_900": mean(r["arrived_900"] / r["vehicles"] for r in sub),
                    "mean_arrival_frac_1800": mean(r["arrived_1800"] / r["vehicles"] for r in sub),
                    "mean_opportunities": mean(r["opportunities"] for r in sub),
                    "mean_overrides": mean(r["overrides"] for r in sub),
                    "mean_switches": mean(r["switches"] for r in sub),
                    "unfinished_raw_runs": sum(1 for r in raw_arm if int(r["unfinished"]) > 0),
                    "collisions_total": sum(int(r["collisions"]) for r in raw_arm),
                    "teleports_total": sum(int(r["teleports"]) for r in raw_arm),
                }
            )

        # 2. External Baselines Paired Table: budget_dp, budget_greedy, full_query vs all 7 rule/external baselines
        all_baseline_ctrls = (*EXTERNAL_ARMS, *RULE_REF_ARMS)
        for cand in ("budget_dp", "budget_greedy", "full_query"):
            for ctrl in all_baseline_ctrls:
                _, st = paired_comparison(routes, agg_idx, raw_idx, cand, ctrl, ALL_RULE_ARMS, batch_ids, reps, BOOTSTRAP_SEED + 11)
                ext_paired_rows.append(
                    {
                        "site": site,
                        "candidate": cand,
                        "control": ctrl,
                        "control_category": ARM_CATEGORY[ctrl],
                        "primary": int(cand == "budget_dp"),
                        **st,
                    }
                )

        # 3. Internal Component Ablations Paired Table:
        #    (a) budget_dp vs each ablation (positive = full method beats ablated variant)
        #    (b) each ablation vs queue_gate, proposal, and full_query
        for abl in (*ABLATION_ARMS, "budget_greedy", "budget_even"):
            _, st_vs_abl = paired_comparison(routes, agg_idx, raw_idx, "budget_dp", abl, ALL_RULE_ARMS, batch_ids, reps, BOOTSTRAP_SEED + 23)
            abl_paired_rows.append(
                {
                    "site": site,
                    "ablation_group": ABLATION_GROUP[abl],
                    "comparison_type": "main_vs_ablation",
                    "candidate": "budget_dp",
                    "control": abl,
                    **st_vs_abl,
                }
            )
            for ref_ctrl in ("queue_gate", "proposal", "full_query"):
                _, st_ref = paired_comparison(routes, agg_idx, raw_idx, abl, ref_ctrl, ALL_RULE_ARMS, batch_ids, reps, BOOTSTRAP_SEED + 37)
                abl_paired_rows.append(
                    {
                        "site": site,
                        "ablation_group": ABLATION_GROUP[abl],
                        "comparison_type": f"ablation_vs_{ref_ctrl}",
                        "candidate": abl,
                        "control": ref_ctrl,
                        **st_ref,
                    }
                )

        # 4. Per-batch breakdown for all learned arms
        for bd in batches_data:
            b = int(bd["train_batch"])
            qg_m = mean(float(raw_idx[(rt["sha256"], "queue_gate", -1)]["cost_1800"]) for rt in routes)
            dp_m = mean(float(raw_idx[(rt["sha256"], "budget_dp", b)]["cost_1800"]) for rt in routes)
            for arm in ALL_LEARNED_ARMS:
                sub_b = [raw_idx[(rt["sha256"], arm, b)] for rt in routes]
                c_m = mean(float(x["cost_1800"]) for x in sub_b)
                batch_rows.append(
                    {
                        "site": site,
                        "train_batch": b,
                        "ablation_group": ABLATION_GROUP[arm],
                        "arm": arm,
                        "queries_total": bd["stats"][arm]["queries_total"],
                        "design_loss": bd["stats"][arm].get("design_loss"),
                        "score_mse": bd["stats"][arm].get("score_mse"),
                        "mean_cost_1800": c_m,
                        "gain_vs_queue_gate": qg_m - c_m,
                        "gain_vs_batch_dp": dp_m - c_m,
                        "mean_overrides": mean(float(x["overrides"]) for x in sub_b),
                    }
                )

        flags = [r for r in res if any(int(r[k]) > 0 for k in FLAGS)]
        quality_sites[site] = {
            "routes": len(routes),
            "train_batches": len(batch_ids),
            "arms": len(ALL_ARMS),
            "total_rollouts": len(res),
            "from_archive_rollouts": sum(int(r.get("from_archive", 0)) for r in res),
            "newly_simulated_rollouts": sum(1 for r in res if int(r.get("from_archive", 0)) == 0),
            "flagged_rollouts": len(flags),
            "unfinished_rollouts": sum(1 for r in res if int(r["unfinished"]) > 0),
            "collisions_total": sum(int(r["collisions"]) for r in res),
            "teleports_total": sum(int(r["teleports"]) for r in res),
        }

    q_obj = {
        "stage": "stage32a_baselines_ablations",
        "smoke": smoke,
        "sites": quality_sites,
        "total_flagged": sum(v["flagged_rollouts"] for v in quality_sites.values()),
    }

    with TemporaryDirectory(dir=out) as td:
        tp = Path(td)
        tables = {
            "controller_summary.csv": ctrl_rows,
            "external_baselines_paired.csv": ext_paired_rows,
            "internal_ablations_paired.csv": abl_paired_rows,
            "batch_breakdown.csv": batch_rows,
            "evaluation.csv": all_eval_rows,
        }
        if parity_rows_all:
            tables["smoke_parity_check.csv"] = parity_rows_all
        for name, rows in tables.items():
            write_csv(tp / name, rows)
        save_json(tp / "quality.json", q_obj)
        for name in (*tables, "quality.json"):
            (tp / name).replace(out / name)

    print("\n================ STAGE 32A SUMMARY: BUDGET_DP VS EXTERNAL BASELINES ================", flush=True)
    for r in ext_paired_rows:
        if r["candidate"] == "budget_dp":
            print(
                f"  {r['site']:11s} | budget_dp vs {r['control']:21s}: "
                f"{r['mean_gain_1800']:+7.2f} [{r['ci_low_95']:+7.2f}, {r['ci_high_95']:+7.2f}] s/veh "
                f"(dp={r['mean_candidate_cost_1800']:.2f} vs ctrl={r['mean_control_cost_1800']:.2f})",
                flush=True,
            )
    print("\n================ STAGE 32A SUMMARY: BUDGET_DP VS INTERNAL ABLATIONS ================", flush=True)
    for r in abl_paired_rows:
        if r["comparison_type"] == "main_vs_ablation":
            print(
                f"  {r['site']:11s} | [{r['ablation_group']:14s}] budget_dp vs {r['control']:16s}: "
                f"{r['mean_gain_1800']:+7.2f} [{r['ci_low_95']:+7.2f}, {r['ci_high_95']:+7.2f}] s/veh "
                f"(dp={r['mean_candidate_cost_1800']:.2f} vs abl={r['mean_control_cost_1800']:.2f})",
                flush=True,
            )
    return q_obj


def run_self_test(project: Path) -> None:
    frozen = read_json(FROZEN_PATH)
    assert frozen["format"] == "stage32a_baselines_ablations_models_v1"
    s18_traffic = load_stage18_traffic(project / "stage18", expected_sha256=frozen["traffic_sha256"])

    # 1. Verify all 44 learned models (4 batches x 11 learned arms)
    total_models = 0
    for site in ALL_SITES:
        sf = frozen["sites"][site]
        assert len(sf["panel60"]) == 60
        assert len(sf["smoke4_parity_budget_dp_b0"]) == 4
        assert len(sf["batches"]) == (1 if site == "cologne1" else 3)
        for bd in sf["batches"]:
            for arm in ALL_LEARNED_ARMS:
                m = bd["models"][arm]
                if arm == "agree":
                    assert len(m["left"]) == 18 and len(m["right"]) == 18
                    assert all(math.isfinite(x) for x in m["left"] + m["right"])
                else:
                    assert len(m) == 18 and all(math.isfinite(x) for x in m), f"Bad weights {site} {arm}"
                    if arm == "both_dp_compact7":
                        nz = [i for i, v in enumerate(m) if abs(v) > 0.0]
                        assert set(nz).issubset(set(frozen["compact7_indices"])), f"Non-zero outside compact7: {nz}"
                total_models += 1
    assert total_models == 44

    # 2. Verify agree decision logic matches Stage 18 credit.js
    spec_agree = {"kind": "agree", "left": [1.0] + [0.0] * 17, "right": [-1.0] + [0.0] * 17}
    act, tk, ov = choose_policy_action(spec_agree, base=True, offer=False, x=[1.0] + [0.0] * 17)
    assert act is True and tk == 0 and ov == 1  # left>0, right<0 -> base
    spec_agree_both = {"kind": "agree", "left": [1.0] + [0.0] * 17, "right": [1.0] + [0.0] * 17}
    act, tk, ov = choose_policy_action(spec_agree_both, base=True, offer=False, x=[1.0] + [0.0] * 17)
    assert act is False and tk == 1 and ov == 0  # both>0 -> offer

    # 3. Unit test all 4 ExternalTrafficController modes on synthetic 3-phase geometry
    class _FakeLane:
        def __init__(self, v_map, h_map):
            self.v = v_map
            self.h = h_map
        def getLastStepVehicleNumber(self, l): return self.v[l]
        def getLastStepHaltingNumber(self, l): return self.h[l]

    class _FakeConn:
        def __init__(self, v_map, h_map):
            self.lane = _FakeLane(v_map, h_map)

    dummy_geo = {
        "tls": "J0",
        "phases": [("GGrr", 38.0), ("rrGr", 6.0), ("rrrG", 37.0)],
        "served": [["l0"], ["l1"], ["l2"]],
        "info": {"l0": (0, 20.0), "l1": (1, 20.0), "l2": (1, 20.0)},
        "routes": [[("e0", "e1")], [("e2", "e3")]],
    }

    # 3a. fixed_time: [40, 5, 35] -> holds 8 steps (age 0..35->40), switches on step 9 (age==40)
    ft = ExternalTrafficController(dummy_geo, "fixed_time")
    assert ft.green_durs == [40, 5, 35]
    fc = _FakeConn({"l0": 0, "l1": 0, "l2": 0}, {"l0": 0, "l1": 0, "l2": 0})
    for _ in range(8):
        segs = ft.step_colors(fc)
        assert segs == [(5, "GGrr")]
    assert ft.age == 40 and ft.phase == 0
    segs_sw = ft.step_colors(fc)
    assert segs_sw == [(3, "yyrr"), (2, "rrrr")] and ft.phase == 1 and ft.age == 0 and ft.changed == 1
    assert ft.step_colors(fc) == [(5, "rrGr")] and ft.age == 5
    assert ft.step_colors(fc) == [(3, "rryr"), (2, "rrrr")] and ft.phase == 2 and ft.age == 0

    # 3b. actuated_gap: extends while d>=0.025, gaps out when d<0.025 and alt>0, caps at 60 s
    ag = ExternalTrafficController(dummy_geo, "actuated_gap")
    fc_busy = _FakeConn({"l0": 2.0, "l1": 5.0, "l2": 0.0}, {"l0": 1.0, "l1": 3.0, "l2": 0.0})
    assert ag.step_colors(fc_busy) == [(5, "GGrr")]  # age 0 -> 5
    assert ag.step_colors(fc_busy) == [(5, "GGrr")]  # d0=0.10 >= 0.025 -> extend (age 5 -> 10)
    fc_gap = _FakeConn({"l0": 0.0, "l1": 5.0, "l2": 0.0}, {"l0": 0.0, "l1": 3.0, "l2": 0.0})
    assert ag.step_colors(fc_gap) == [(3, "yyrr"), (2, "rrrr")] and ag.phase == 1  # gap out!
    # Check max_green=60 cap
    ag2 = ExternalTrafficController(dummy_geo, "actuated_gap")
    for _ in range(12):
        assert ag2.step_colors(fc_busy) == [(5, "GGrr")]
    assert ag2.age == 60
    assert ag2.step_colors(fc_busy) == [(3, "yyrr"), (2, "rrrr")] and ag2.phase == 1

    # 3c. max_pressure_acyclic jumps directly from phase 0 -> phase 2 (skipping empty phase 1!)
    mpa = ExternalTrafficController(dummy_geo, "max_pressure_acyclic")
    fc_p2 = _FakeConn({"l0": 1.0, "l1": 0.0, "l2": 8.0}, {"l0": 1.0, "l1": 0.0, "l2": 8.0})
    assert mpa.step_colors(fc_p2) == [(5, "GGrr")]  # min_green 5 s
    assert mpa.step_colors(fc_p2) == [(3, "yyrr"), (2, "rrrr")] and mpa.phase == 2 and mpa.age == 0

    # 3d. max_pressure_cyclic advances cyclically 0 -> 1 under same state
    mpc = ExternalTrafficController(dummy_geo, "max_pressure_cyclic")
    assert mpc.step_colors(fc_p2) == [(5, "GGrr")]
    assert mpc.step_colors(fc_p2) == [(3, "yyrr"), (2, "rrrr")] and mpc.phase == 1 and mpc.age == 0

    # 4. XML parity check
    with TemporaryDirectory() as td:
        tp = Path(td)
        for prof in ("gradual", "late"):
            r18 = s18_traffic.demand(dummy_geo, prof, 329999001, 1, tp / f"s18_{prof}.rou.xml")
            r32 = generate_demand(dummy_geo, prof, 329999001, 1, tp / f"s32_{prof}.rou.xml", 421)
            assert r18["sha256"] == r32["sha256"]

    print(
        f"Stage 32A self-test PASSED (models={total_models}, agree logic OK, "
        f"all 4 external controllers unit-tested OK, XML parity OK).",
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

    default_dir = "baselines_and_ablations_smoke" if smoke else "baselines_and_ablations"
    out = (args.out or project / "runs" / "stage32a" / default_dir).resolve()

    warm_start = (not args.no_warm_start) and (not smoke)
    archive_indices = {}
    if warm_start:
        s29_dir = (args.stage29_results or project / "runs" / "stage29" / "budget_pareto").resolve()
        s28_dir = (args.stage28_results or project / "runs" / "stage28" / "cologne_symmetric_panel").resolve()
        s27_dir = (args.stage27_results or project / "runs" / "stage27" / "ingolstadt_load_regime").resolve()
        for site in sites:
            archive_indices[site] = load_ref_archive_index(
                site, frozen["sites"][site], frozen["traffic_sha256"], binary_sha, s29_dir, s28_dir, s27_dir
            )

    study = {
        "stage": "stage32a_baselines_ablations",
        "smoke": smoke,
        "sites": sites,
        "arms": list(ALL_ARMS),
        "horizon": HORIZON,
        "bootstrap_seed": BOOTSTRAP_SEED,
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
        f"Stage 32A External Baselines & Internal Ablations ({'SMOKE' if smoke else 'FORMAL'}) | "
        f"sites={sites} | workers={args.workers} -> {out}",
        flush=True,
    )

    with output_lock(out):
        freeze_study(out, study)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            execute_stage32a(
                pool, out, sites, site_assets, frozen, archive_indices,
                stage18_dir, home, binary, smoke, warm_start,
            )

    print(f"Completed Stage 32A in {out}", flush=True)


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
        parser.exit(1, f"Stage 32A error: {err}\n")


if __name__ == "__main__":
    main()
