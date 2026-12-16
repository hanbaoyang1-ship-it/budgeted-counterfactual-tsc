"""Stage 32B: Matched-Protocol Double-DQN Baseline (50-ep Equal Budget & 300-ep 6x Budget).

Trains standard 2-hidden-layer 64-wide Double-DQN controllers (5,506 parameters) under
the exact Stage 18 two-controller disagreement interface (18-dim observation x, binary
action 0=base / 1=proposal, exact J_1800-aligned SMDP rewards) on cologne1 (421 veh)
and ingolstadt1 (760 veh), across 3 independent random seeds per budget:
  - dqn_50ep:  50 full training episodes (~equal simulation budget to budget_dp's 43-53 rollouts)
  - dqn_300ep: 300 full training episodes (~6x budget_dp, >1.3x full_query)

Evaluates all trained checkpoints on the exact 60 stratified reversal routes per site
(full 1800 s horizon), automatically imports verified reference arms from Stage 29
(budget_dp, budget_greedy, budget_even, full_query, queue_gate, proposal) and Stage 32A
(fixed_time, base, actuated_gap, max_pressure_cyclic, max_pressure_acyclic) when present,
and produces the complete sample-efficiency & parameter-efficiency comparison tables.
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

import numpy as np
import torch

from dqn_core import (
    BATCH_SIZE,
    CKPT_EVERY_EPISODES,
    DoubleDQNAgent,
    HORIZON,
    INPUT_DIM,
    QNetwork,
    ReplayBuffer,
    epsilon_for_episode,
    generate_demand,
    load_stage18_traffic,
    read_json,
    run_eval_rollout,
    save_json,
    sha256_file,
    torch_load_safe,
    train_dqn_job,
    verify_accounting,
)
from stats_stage32b import (
    FLAGS,
    aggregate_site_routes,
    paired_comparison,
)


ROOT = Path(__file__).resolve().parent
FROZEN_PATH = ROOT / "frozen_stage32b_config.json"
ALL_SITES = ("cologne1", "ingolstadt1")
TRAIN_PROFILES = ("steady", "bias", "mid", "gradual")
DQN_ARMS = ("dqn_50ep", "dqn_300ep")
BOOTSTRAP_SEED = 321731

# Disjoint seed blocks for DQN training routes & torch seeds (100% disjoint from Stages 18-32A)
TRAIN_CFG = {
    "formal": {
        "n_seeds": 3,
        "episodes": {"dqn_50ep": 50, "dqn_300ep": 300},
        "route_seed_base": {
            "cologne1": {"dqn_50ep": 325000000, "dqn_300ep": 325100000},
            "ingolstadt1": {"dqn_50ep": 326000000, "dqn_300ep": 326100000},
        },
        "torch_seed_base": {
            "cologne1": {"dqn_50ep": 32501, "dqn_300ep": 32531},
            "ingolstadt1": {"dqn_50ep": 32601, "dqn_300ep": 32631},
        },
    },
    "smoke": {
        "n_seeds": 1,
        "episodes": {"dqn_50ep": 4, "dqn_300ep": 8},
        "route_seed_base": {
            "cologne1": {"dqn_50ep": 328000000, "dqn_300ep": 328050000},
            "ingolstadt1": {"dqn_50ep": 328100000, "dqn_300ep": 328150000},
        },
        "torch_seed_base": {
            "cologne1": {"dqn_50ep": 32801, "dqn_300ep": 32831},
            "ingolstadt1": {"dqn_50ep": 32861, "dqn_300ep": 32891},
        },
    },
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


def build_dqn_train_routes(
    site: str,
    arm: str,
    seed_idx: int,
    geo: dict,
    n_veh: int,
    out_routes_dir: Path,
    prior_seeds: set[int],
    smoke: bool,
) -> list[dict]:
    cfg = TRAIN_CFG["smoke" if smoke else "formal"]
    n_ep = int(cfg["episodes"][arm])
    base = int(cfg["route_seed_base"][site][arm]) + seed_idx * 10000
    routes = []
    for ep in range(n_ep):
        seed = base + ep
        if seed in prior_seeds:
            raise ValueError(f"DQN train seed overlap with historical studies: {seed}")
        prof = TRAIN_PROFILES[ep % len(TRAIN_PROFILES)]
        orient = (ep // len(TRAIN_PROFILES)) % 2
        dest = out_routes_dir / f"{prof}_n{n_veh}_{seed}.rou.xml"
        routes.append(generate_demand(geo, prof, seed, orient, dest, n_veh))
    if len({r["sha256"] for r in routes}) != len(routes):
        raise ValueError(f"Duplicate train route generated for {site}/{arm}/s{seed_idx}")
    return routes


def load_archived_comparisons(
    site: str,
    site_frozen: dict,
    routes: list[dict],
    traffic_sha: str,
    binary_sha: str,
    s29_dir: Path,
    s32a_dir: Path,
) -> tuple[list[dict], dict[str, list[int]]]:
    """Load verified clean reference & classical rows on panel60 from Stage 29 and Stage 32A."""
    route_by_sha = {r["sha256"]: r for r in routes}
    imported: dict[tuple[str, str, int], dict] = {}

    def _valid_study(d: Path) -> bool:
        sp = d / "study.json"
        if not sp.is_file():
            return False
        st = read_json(sp)
        if st.get("smoke") is not False:
            return False
        if st.get("sumo_binary_sha256") != binary_sha or st.get("stage18_traffic_sha256") != traffic_sha:
            return False
        if "networks_sha256" in st and st["networks_sha256"].get(site) != site_frozen["network_sha256"]:
            return False
        return True

    def _add_row(src: dict, arm: str, category: str) -> None:
        sha = str(src["route_sha256"])
        if sha not in route_by_sha:
            return
        rt = route_by_sha[sha]
        b = int(src["train_batch"])
        key = (sha, arm, b)
        if key in imported:
            return
        opp = int(src["opportunities"])
        ov = int(src["overrides"])
        norm = {
            "site": site,
            "category": category,
            "arm": arm,
            "policy": str(src["policy"]),
            "train_batch": b,
            "seed": int(src["seed"]),
            "profile": str(src["profile"]),
            "orientation": int(src["orientation"]),
            "route_sha256": sha,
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
        verify_accounting(norm, rt)
        imported[key] = norm

    # 1. Stage 32A has all 6 reference arms + 5 external classical baselines
    if _valid_study(s32a_dir) and (s32a_dir / "evaluation.csv").is_file():
        wanted_32a = {
            "base": "external_baseline",
            "fixed_time": "external_baseline",
            "actuated_gap": "external_baseline",
            "max_pressure_cyclic": "external_baseline",
            "max_pressure_acyclic": "external_baseline",
            "proposal": "rule_reference",
            "queue_gate": "rule_reference",
            "full_query": "learned_reference",
            "budget_dp": "learned_reference",
            "budget_greedy": "learned_reference",
            "budget_even": "learned_reference",
        }
        with (s32a_dir / "evaluation.csv").open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row["site"] == site and row["arm"] in wanted_32a:
                    _add_row(row, row["arm"], wanted_32a[row["arm"]])

    # 2. Stage 29 fallback for the 6 core reference arms
    if _valid_study(s29_dir) and (s29_dir / "evaluation.csv").is_file():
        arm_map_29 = {
            "proposal": ("proposal", "rule_reference"),
            "queue_gate": ("queue_gate", "rule_reference"),
            "full": ("full_query", "learned_reference"),
            "b25_dp": ("budget_dp", "learned_reference"),
            "b25_greedy": ("budget_greedy", "learned_reference"),
            "b25_even": ("budget_even", "learned_reference"),
        }
        with (s29_dir / "evaluation.csv").open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row["site"] == site and row["arm"] in arm_map_29:
                    arm32, cat = arm_map_29[row["arm"]]
                    _add_row(row, arm32, cat)

    # Keep only arms that have COMPLETE coverage across all 60 routes
    rows_by_arm: dict[str, list[dict]] = {}
    for row in imported.values():
        rows_by_arm.setdefault(row["arm"], []).append(row)

    complete_rows = []
    arm_batches: dict[str, list[int]] = {}
    for arm, arows in sorted(rows_by_arm.items()):
        batches = sorted({int(r["train_batch"]) for r in arows})
        expected = len(routes) * len(batches)
        if len(arows) == expected:
            complete_rows.extend(arows)
            arm_batches[arm] = batches
    if arm_batches:
        print(
            f"[Archive/{site}] Loaded {len(complete_rows)} verified comparison rows "
            f"across {len(arm_batches)} arms: {sorted(arm_batches.keys())}",
            flush=True,
        )
    return complete_rows, arm_batches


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
    print(f"[SmokeParity/{site}] ALL {len(rows)} budget_dp routes matched Stage 29 (<1e-11)!", flush=True)
    return rows


def execute_stage32b(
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
    s29_dir: Path,
    s32a_dir: Path,
    train_fn=train_dqn_job,
    eval_fn=run_eval_rollout,
) -> dict:
    cfg = TRAIN_CFG["smoke" if smoke else "formal"]
    n_seeds = int(cfg["n_seeds"])
    reps = 200 if smoke else 10000
    prior_seeds = set(int(s) for s in frozen["prior_seeds"])

    # Step 0 (smoke only): verify <1e-11 parity of budget_dp b0 against Stage 29
    parity_rows_all = []
    test_routes_by_site = {}
    for site in sites:
        sf = frozen["sites"][site]
        geo = site_assets[site]["geo"]
        test_routes_by_site[site] = build_reversal_panel(
            site, geo, sf, out / "routes" / site / "test", smoke
        )

    if smoke and eval_fn is run_eval_rollout:
        for site in sites:
            sf = frozen["sites"][site]
            p_jobs = [
                {
                    "site": site,
                    "category": "smoke_parity",
                    "arm": "budget_dp",
                    "policy": "budget_dp_b0",
                    "train_batch": 0,
                    "policy_spec": {"kind": "linear", "weights": sf["budget_dp_b0_weights"]},
                    "route": rt,
                    "stage18_dir": str(stage18_dir),
                    "network": str(site_assets[site]["net"]),
                    "sumo_home": str(home),
                    "binary": str(binary),
                    "cache": str(out / "parity_cache" / site / str(rt["seed"]) / "budget_dp_b0.json"),
                }
                for rt in test_routes_by_site[site]
            ]
            p_res = list(pool.map(eval_fn, p_jobs, chunksize=1))
            parity_rows_all.extend(verify_smoke_parity(site, p_res, sf))

    # Step 1: Build & execute all independent Double-DQN training jobs in parallel!
    train_jobs = []
    job_idx = 0
    for site in sites:
        sf = frozen["sites"][site]
        geo = site_assets[site]["geo"]
        net = site_assets[site]["net"]
        n_veh = int(sf["vehicles"])
        # Schedule longest (300ep) jobs first so parallel workers finish tightly together
        for arm in ("dqn_300ep", "dqn_50ep"):
            for s_idx in range(n_seeds):
                t_routes = build_dqn_train_routes(
                    site,
                    arm,
                    s_idx,
                    geo,
                    n_veh,
                    out / "routes" / site / f"train_{arm}_s{s_idx}",
                    prior_seeds,
                    smoke,
                )
                torch_seed = int(cfg["torch_seed_base"][site][arm]) + s_idx * 17
                run_dir = out / "models" / site / f"{arm}_s{s_idx}"
                train_jobs.append(
                    {
                        "tag": f"{site}/{arm}/s{s_idx}",
                        "site": site,
                        "arm": arm,
                        "train_seed_idx": s_idx,
                        "torch_seed": torch_seed,
                        "train_routes": t_routes,
                        "stage18_dir": str(stage18_dir),
                        "network": str(net),
                        "sumo_home": str(home),
                        "binary": str(binary),
                        "model_path": str(run_dir / "model.pt"),
                        "summary_path": str(run_dir / "train_summary.json"),
                        "log_path": str(run_dir / "train_log.csv"),
                        "ckpt_dir": str(run_dir / "ckpt"),
                        "stagger_sec": 0.15 * job_idx if not smoke else 0.0,
                    }
                )
                job_idx += 1

    print(
        f"[Step1-Train] Launching {len(train_jobs)} independent Double-DQN training runs "
        f"({sum(Path(j['summary_path']).is_file() for j in train_jobs)} already complete)",
        flush=True,
    )
    train_summaries = list(pool.map(train_fn, train_jobs, chunksize=1))

    # Merge episode-by-episode training logs
    learning_curves = []
    for j in train_jobs:
        lp = Path(j["log_path"])
        if lp.is_file():
            with lp.open(encoding="utf-8-sig", newline="") as f:
                learning_curves.extend(csv.DictReader(f))

    # Index trained model paths by (site, arm, seed_idx)
    model_map = {
        (s["site"], s["arm"], int(s["train_seed_idx"])): s for s in train_summaries
    }

    # Step 2: Evaluate all trained DQN models on the exact 60-route (or smoke 4-route) test panel
    eval_jobs = []
    for site in sites:
        net = site_assets[site]["net"]
        routes = test_routes_by_site[site]
        for arm in DQN_ARMS:
            for s_idx in range(n_seeds):
                m_info = model_map[(site, arm, s_idx)]
                pol = f"{arm}_s{s_idx}"
                for rt in routes:
                    eval_jobs.append(
                        {
                            "site": site,
                            "category": "drl_baseline",
                            "arm": arm,
                            "policy": pol,
                            "train_batch": s_idx,
                            "policy_spec": {"kind": "dqn", "model_path": m_info["model_path"]},
                            "route": rt,
                            "stage18_dir": str(stage18_dir),
                            "network": str(net),
                            "sumo_home": str(home),
                            "binary": str(binary),
                            "cache": str(out / "cache" / site / str(rt["seed"]) / f"{pol}.json"),
                        }
                    )

    cached_eval = sum(1 for j in eval_jobs if Path(j["cache"]).is_file())
    print(
        f"[Step2-Eval] {len(eval_jobs)} DQN evaluation rollouts "
        f"({cached_eval} cached, {len(eval_jobs) - cached_eval} to simulate)",
        flush=True,
    )
    dqn_eval_rows = []
    step = max(1, min(40, len(eval_jobs) // 8 or 1))
    for i, res in enumerate(pool.map(eval_fn, eval_jobs, chunksize=1), 1):
        dqn_eval_rows.append(res)
        if i == 1 or i % step == 0 or i == len(eval_jobs):
            print(f"[Step2-Eval] progress: {i}/{len(eval_jobs)}", flush=True)

    # Step 3: Merge with verified Stage 29 / Stage 32A archive arms & build reports
    ctrl_rows = []
    paired_rows = []
    master_rows = []
    seed_breakdown_rows = []
    quality_sites = {}

    for site in sites:
        sf = frozen["sites"][site]
        routes = test_routes_by_site[site]
        site_dqn_rows = [r for r in dqn_eval_rows if r["site"] == site]

        arch_rows: list[dict] = []
        arm_batches: dict[str, list[int]] = {
            arm: list(range(n_seeds)) for arm in DQN_ARMS
        }
        if not smoke:
            arch_rows, arch_batches = load_archived_comparisons(
                site, sf, routes, frozen["traffic_sha256"], binary_sha, s29_dir, s32a_dir
            )
            arm_batches.update(arch_batches)

        combined_rows = site_dqn_rows + arch_rows
        agg_idx, raw_idx = aggregate_site_routes(routes, combined_rows, arm_batches)

        # Per-seed DQN breakdown
        for arm in DQN_ARMS:
            for s_idx in range(n_seeds):
                sub_s = [raw_idx[(rt["sha256"], arm, s_idx)] for rt in routes]
                tr_s = model_map[(site, arm, s_idx)]
                qg_mean = (
                    mean(agg_idx[(rt["sha256"], "queue_gate")]["cost_1800"] for rt in routes)
                    if "queue_gate" in arm_batches
                    else None
                )
                dp_mean = (
                    mean(agg_idx[(rt["sha256"], "budget_dp")]["cost_1800"] for rt in routes)
                    if "budget_dp" in arm_batches
                    else None
                )
                c_m = mean(float(x["cost_1800"]) for x in sub_s)
                seed_breakdown_rows.append(
                    {
                        "site": site,
                        "arm": arm,
                        "train_seed_idx": s_idx,
                        "episodes": tr_s["episodes"],
                        "params": tr_s["params"],
                        "sim_wall_sum_sec": tr_s["sim_wall_sum_sec"],
                        "total_wall_sec": tr_s["total_wall_sec"],
                        "mean_cost_1800": c_m,
                        "gain_vs_queue_gate": (qg_mean - c_m) if qg_mean is not None else None,
                        "budget_dp_gain_over_this_seed": (c_m - dp_mean) if dp_mean is not None else None,
                        "mean_overrides": mean(float(x["overrides"]) for x in sub_s),
                        "unfinished_runs": sum(1 for x in sub_s if int(x["unfinished"]) > 0),
                    }
                )

        # Ordered arm list for controller_summary.csv & master_efficiency_table.csv
        preferred_order = [
            "fixed_time",
            "base",
            "actuated_gap",
            "max_pressure_cyclic",
            "max_pressure_acyclic",
            "proposal",
            "queue_gate",
            "dqn_50ep",
            "dqn_300ep",
            "budget_even",
            "budget_greedy",
            "budget_dp",
            "full_query",
        ]
        ordered_arms = [a for a in preferred_order if a in arm_batches] + [
            a for a in sorted(arm_batches) if a not in preferred_order
        ]

        ref_comp = frozen["ref_train_compute"][site]
        for arm in ordered_arms:
            sub = [agg_idx[(rt["sha256"], arm)] for rt in routes]
            raw_arm = [r for r in combined_rows if r["arm"] == arm]
            if arm in DQN_ARMS:
                t_list = [model_map[(site, arm, s)] for s in range(n_seeds)]
                params = int(t_list[0]["params"])
                tr_rollouts = float(t_list[0]["episodes"])
                tr_sim_wall = mean(float(x["sim_wall_sum_sec"]) for x in t_list)
                tr_tot_wall = mean(float(x["total_wall_sec"]) for x in t_list)
            elif arm in ref_comp:
                params = int(ref_comp[arm]["params"])
                tr_rollouts = float(ref_comp[arm]["train_rollouts_mean"])
                tr_sim_wall = float(ref_comp[arm]["train_sim_wall_sec_mean"])
                tr_tot_wall = tr_sim_wall + 0.55
            else:
                params = 0
                tr_rollouts = 0.0
                tr_sim_wall = 0.0
                tr_tot_wall = 0.0

            ctrl_rec = {
                "site": site,
                "vehicles": int(sf["vehicles"]),
                "category": sub[0]["category"],
                "arm": arm,
                "routes": len(sub),
                "n_seeds_or_batches": len(arm_batches[arm]),
                "params": params,
                "train_rollouts_mean": tr_rollouts,
                "train_sim_wall_sec_mean": tr_sim_wall,
                "train_total_wall_sec_mean": tr_tot_wall,
                "mean_cost_600": mean(r["cost_600"] for r in sub),
                "mean_cost_900": mean(r["cost_900"] for r in sub),
                "mean_cost_1800": mean(r["cost_1800"] for r in sub),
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
            ctrl_rows.append(ctrl_rec)

            # Master paper-ready efficiency row
            m_rec = {
                "site": site,
                "vehicles": int(sf["vehicles"]),
                "category": sub[0]["category"],
                "arm": arm,
                "params": params,
                "train_rollouts": tr_rollouts,
                "train_sim_wall_sec": tr_sim_wall,
                "mean_cost_600": ctrl_rec["mean_cost_600"],
                "mean_cost_1800": ctrl_rec["mean_cost_1800"],
                "mean_arrival_frac_600": ctrl_rec["mean_arrival_frac_600"],
                "mean_arrival_frac_1800": ctrl_rec["mean_arrival_frac_1800"],
            }
            for ref_a in ("queue_gate", "dqn_50ep", "dqn_300ep"):
                if ref_a in arm_batches:
                    _, st_r = paired_comparison(
                        routes, agg_idx, raw_idx, arm, ref_a, arm_batches,
                        paired_seeds=(arm == ref_a), reps=reps, seed=BOOTSTRAP_SEED + 7
                    )
                    m_rec[f"gain_vs_{ref_a}"] = st_r["mean_gain_1800"]
                    m_rec[f"ci_low_vs_{ref_a}"] = st_r["ci_low_95"]
                    m_rec[f"ci_high_vs_{ref_a}"] = st_r["ci_high_95"]
                else:
                    m_rec[f"gain_vs_{ref_a}"] = None
                    m_rec[f"ci_low_vs_{ref_a}"] = None
                    m_rec[f"ci_high_vs_{ref_a}"] = None
            master_rows.append(m_rec)

        # Focused DQN paired comparisons
        comp_specs = [
            ("dqn_300ep", "dqn_50ep", True, 1),
        ]
        if "budget_dp" in arm_batches:
            comp_specs.extend(
                [
                    ("budget_dp", "dqn_50ep", False, 1),
                    ("budget_dp", "dqn_300ep", False, 1),
                    ("budget_greedy", "dqn_50ep", False, 0),
                    ("budget_greedy", "dqn_300ep", False, 0),
                    ("budget_even", "dqn_50ep", False, 0),
                    ("budget_even", "dqn_300ep", False, 0),
                    ("full_query", "dqn_50ep", False, 0),
                    ("full_query", "dqn_300ep", False, 0),
                ]
            )
        if "queue_gate" in arm_batches:
            comp_specs.extend(
                [
                    ("dqn_50ep", "queue_gate", False, 1),
                    ("dqn_300ep", "queue_gate", False, 1),
                    ("dqn_50ep", "proposal", False, 0),
                    ("dqn_300ep", "proposal", False, 0),
                ]
            )

        for cand, ctrl, p_seeds, is_prim in comp_specs:
            if cand not in arm_batches or ctrl not in arm_batches:
                continue
            _, st = paired_comparison(
                routes, agg_idx, raw_idx, cand, ctrl, arm_batches,
                paired_seeds=p_seeds, reps=reps, seed=BOOTSTRAP_SEED + 19
            )
            paired_rows.append(
                {
                    "site": site,
                    "primary": is_prim,
                    "candidate": cand,
                    "control": ctrl,
                    **st,
                }
            )

        flags_dqn = [r for r in site_dqn_rows if any(int(r[k]) > 0 for k in FLAGS)]
        site_train_sums = [s for s in train_summaries if s["site"] == site]
        quality_sites[site] = {
            "routes": len(routes),
            "dqn_seeds": n_seeds,
            "dqn_train_episodes_total": sum(int(s["episodes"]) for s in site_train_sums),
            "dqn_train_unfinished_runs": sum(int(s["train_unfinished_runs"]) for s in site_train_sums),
            "dqn_train_collisions": sum(int(s["train_collisions_total"]) for s in site_train_sums),
            "dqn_train_teleports": sum(int(s["train_teleports_total"]) for s in site_train_sums),
            "dqn_eval_rollouts": len(site_dqn_rows),
            "dqn_eval_flagged": len(flags_dqn),
            "archived_comparison_arms": sorted(a for a in arm_batches if a not in DQN_ARMS),
        }

    q_obj = {
        "stage": "stage32b_dqn_baseline",
        "smoke": smoke,
        "dqn_params": QNetwork().count_parameters(),
        "sites": quality_sites,
        "total_dqn_eval_flagged": sum(v["dqn_eval_flagged"] for v in quality_sites.values()),
    }

    with TemporaryDirectory(dir=out) as td:
        tp = Path(td)
        tables = {
            "dqn_training_summary.csv": train_summaries,
            "dqn_learning_curves.csv": learning_curves,
            "dqn_seed_breakdown.csv": seed_breakdown_rows,
            "controller_summary.csv": ctrl_rows,
            "dqn_paired_summary.csv": paired_rows,
            "master_efficiency_table.csv": master_rows,
            "evaluation_dqn.csv": dqn_eval_rows,
        }
        if parity_rows_all:
            tables["smoke_parity_check.csv"] = parity_rows_all
        for name, rows in tables.items():
            write_csv(tp / name, rows)
        save_json(tp / "quality.json", q_obj)
        for name in (*tables, "quality.json"):
            if (tp / name).exists():
                (tp / name).replace(out / name)

    print("\n================ STAGE 32B SUMMARY: BUDGET_DP VS DOUBLE-DQN ================", flush=True)
    for r in paired_rows:
        if r["primary"]:
            jstr = (
                f" | 2D_CI=[{r['joint_ci_low_95']:+6.2f}, {r['joint_ci_high_95']:+6.2f}]"
                if r["joint_ci_low_95"] is not None
                else ""
            )
            print(
                f"  {r['site']:11s} | {r['candidate']:10s} vs {r['control']:10s}: "
                f"{r['mean_gain_1800']:+6.2f} [{r['ci_low_95']:+6.2f}, {r['ci_high_95']:+6.2f}]{jstr} "
                f"(cand={r['mean_candidate_cost_1800']:.2f} vs ctrl={r['mean_control_cost_1800']:.2f})",
                flush=True,
            )
    return q_obj


def run_self_test(project: Path) -> None:
    torch.set_num_threads(1)
    frozen = read_json(FROZEN_PATH)
    assert frozen["format"] == "stage32b_dqn_baseline_config_v1"
    s18_traffic = load_stage18_traffic(project / "stage18", expected_sha256=frozen["traffic_sha256"])

    # 1. Verify QNetwork exact parameter count (18*64+64 + 64*64+64 + 64*2+2 = 5,506)
    qnet = QNetwork()
    assert qnet.count_parameters() == 5506, f"Unexpected param count: {qnet.count_parameters()}"

    # 2. Verify all DQN training seeds are 100% disjoint from 676 historical seeds & internally disjoint
    prior_seeds = set(int(s) for s in frozen["prior_seeds"])
    assert len(prior_seeds) >= 600
    blocks = []
    for mode in ("smoke", "formal"):
        cfg = TRAIN_CFG[mode]
        for site in ALL_SITES:
            for arm in DQN_ARMS:
                n_ep = int(cfg["episodes"][arm])
                for s_idx in range(int(cfg["n_seeds"])):
                    base = int(cfg["route_seed_base"][site][arm]) + s_idx * 10000
                    s = set(range(base, base + n_ep))
                    assert s.isdisjoint(prior_seeds), f"Seed overlap with prior study: {mode}/{site}/{arm}/s{s_idx}"
                    blocks.append(s)
    for i in range(len(blocks)):
        for j in range(i + 1, len(blocks)):
            assert blocks[i].isdisjoint(blocks[j]), "Internal Stage 32B seed overlap"

    # 3. Verify Double-DQN real PyTorch learning convergence + exact checkpoint/resume parity
    agent = DoubleDQNAgent(seed=12345)
    rng = np.random.default_rng(77)
    # Synthetic linear-separable 2-action bandit: if x[10] > 0 then a=1 gives +1.0, a=0 gives -1.0; else vice versa
    for _ in range(300):
        x = rng.uniform(-1.0, 1.0, size=INPUT_DIM).astype(np.float32)
        a = int(rng.integers(0, 2))
        opt = 1 if x[10] > 0 else 0
        r = 1.0 if a == opt else -1.0
        agent.buffer.add(x.tolist(), a, r, [0.0] * INPUT_DIM, True)
    losses = [agent.update_step(BATCH_SIZE) for _ in range(150)]
    assert all(l is not None and math.isfinite(l) for l in losses)
    # Check accuracy on 200 fresh test points
    correct = 0
    for _ in range(200):
        x = rng.uniform(-1.0, 1.0, size=INPUT_DIM).astype(np.float32)
        pred = agent.select_action(x.tolist(), eps=0.0)
        if pred == (1 if x[10] > 0 else 0):
            correct += 1
    assert correct >= 180, f"DQN failed synthetic convergence test: {correct}/200"

    # Checkpoint + replay buffer roundtrip check
    with TemporaryDirectory() as td:
        tp = Path(td)
        agent.save_resume_ckpt(tp / "ckpt", 25, [{"ep": 1}], 12.3, 14.5)
        agent2 = DoubleDQNAgent(seed=99999)
        meta = agent2.load_resume_ckpt(tp / "ckpt")
        assert meta is not None and meta["completed_episodes"] == 25
        assert agent2.buffer.size == agent.buffer.size
        assert np.allclose(agent2.buffer.s[:agent.buffer.size], agent.buffer.s[:agent.buffer.size])
        for p1, p2 in zip(agent.online.parameters(), agent2.online.parameters()):
            assert torch.equal(p1, p2)
        agent.save_final_weights(tp / "final.pt")
        q2 = QNetwork()
        q2.load_state_dict(torch_load_safe(tp / "final.pt", weights_only=True))
        for p1, p2 in zip(agent.online.parameters(), q2.parameters()):
            assert torch.equal(p1, p2)

        # 4. XML parity check
        dummy_geo = {
            "routes": [
                [("e_ns_in", "e_ns_out"), ("e_sn_in", "e_sn_out")],
                [("e_ew_in", "e_ew_out"), ("e_we_in", "e_we_out")],
            ]
        }
        for prof in ("steady", "bias", "mid", "gradual"):
            r18 = s18_traffic.demand(dummy_geo, prof, 329999001, 1, tp / f"s18_{prof}.rou.xml")
            r32b = generate_demand(dummy_geo, prof, 329999001, 1, tp / f"s32b_{prof}.rou.xml", 421)
            assert r18["sha256"] == r32b["sha256"]

        # 5. Verify study.json serialization + freeze_study roundtrip for both smoke & formal
        for is_smoke in (True, False):
            test_study = {
                "stage": "stage32b_dqn_baseline",
                "smoke": is_smoke,
                "sites": list(ALL_SITES),
                "dqn_arms": list(DQN_ARMS),
                "dqn_params": QNetwork().count_parameters(),
                "train_cfg": TRAIN_CFG["smoke" if is_smoke else "formal"],
                "horizon": HORIZON,
                "bootstrap_seed": BOOTSTRAP_SEED,
            }
            sdir = tp / f"study_{int(is_smoke)}"
            sdir.mkdir(parents=True, exist_ok=True)
            freeze_study(sdir, test_study)
            freeze_study(sdir, test_study)  # verify idempotent resume check

    print(
        f"Stage 32B self-test PASSED (params=5506, prior_seeds_checked={len(prior_seeds)}, "
        f"synthetic_DQN_acc={correct}/200, ckpt+replay roundtrip OK, study.json & XML parity OK).",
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

    default_dir = "dqn_baseline_smoke" if smoke else "dqn_baseline"
    out = (args.out or project / "runs" / "stage32b" / default_dir).resolve()

    s29_dir = (args.stage29_results or project / "runs" / "stage29" / "budget_pareto").resolve()
    s32a_dir = (args.stage32a_results or project / "runs" / "stage32a" / "baselines_and_ablations").resolve()

    study = {
        "stage": "stage32b_dqn_baseline",
        "smoke": smoke,
        "sites": sites,
        "dqn_arms": list(DQN_ARMS),
        "dqn_params": QNetwork().count_parameters(),
        "train_cfg": TRAIN_CFG["smoke" if smoke else "formal"],
        "horizon": HORIZON,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "torch_version": torch.__version__,
        "sumo_version": version,
        "sumo_binary_sha256": binary_sha,
        "stage18_traffic_sha256": frozen["traffic_sha256"],
        "frozen_config_sha256": sha256_file(FROZEN_PATH),
        "networks_sha256": {s: site_assets[s]["net_sha"] for s in sites},
        "source_sha256": {
            f.name: sha256_file(f) for f in sorted(ROOT.iterdir()) if f.suffix in (".py", ".json")
        },
    }

    print(
        f"Stage 32B Double-DQN Baseline ({'SMOKE' if smoke else 'FORMAL'}) | "
        f"sites={sites} | workers={args.workers} | torch={torch.__version__} -> {out}",
        flush=True,
    )

    with output_lock(out):
        freeze_study(out, study)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            execute_stage32b(
                pool, out, sites, site_assets, frozen,
                stage18_dir, home, binary, binary_sha, smoke,
                s29_dir, s32a_dir,
            )

    print(f"Completed Stage 32B in {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--sites", choices=["both", "cologne1", "ingolstadt1"], default="both")
    parser.add_argument("--cologne-net", type=Path)
    parser.add_argument("--ingolstadt-net", type=Path)
    parser.add_argument("--stage29-results", type=Path)
    parser.add_argument("--stage32a-results", type=Path)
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
        parser.exit(1, f"Stage 32B error: {err}\n")


if __name__ == "__main__":
    main()
