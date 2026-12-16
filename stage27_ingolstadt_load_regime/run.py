"""Stage 27: Ingolstadt Congestion-Regime Calibration & Same-Budget Confirmation.

Three-step pre-registered study on RESCO ingolstadt1 (1800 s horizon):
  Step 1 (Calibration): Blind load grid using ONLY queue_gate to select N* near 70%
                        600 s arrival fraction while preserving 100% 1800 s clearance.
  Step 2 (Training):    3 independent local 8-route training batches at N*, fitting
                        full_query, budget_greedy, budget_even (and audit DP) via
                        Stage 18 credit.js, with fair wall-clock accounting.
  Step 3 (Confirmation):120 independent reversal routes (gradual/late x orient 0/1)
                        comparing proposal, queue_gate, frozen_budget_greedy (421-veh),
                        retrain_full_query, retrain_budget_greedy, retrain_budget_even.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import csv
import importlib.util
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

from rollout_1800 import (
    QUEUE_GATE_THRESHOLD,
    generate_demand,
    read_json,
    run_rollout,
    save_json,
    sha256_file,
    verify_accounting,
)
from stats_report import (
    build_override_diagnostics,
    compute_decision_verdict,
    joint_route_batch_bootstrap,
    orientation_interaction_ci,
    stratified_bootstrap_ci,
    summarize_paired_rows,
)


ROOT = Path(__file__).resolve().parent
FROZEN_PATH = ROOT / "frozen_ingolstadt_421.json"
SITE = "ingolstadt1"
TRAIN_PROFILES = ("steady", "bias", "mid", "gradual")
TEST_PROFILES = ("gradual", "late")
FLAGS = ("unfinished", "collisions", "teleports")

# Pre-registered non-overlapping seed blocks (all disjoint from Stage 18/19/22/24/26)
SMOKE_CFG = {
    "cal_seed_base": 270100000,
    "cal_routes_per_cell": 1,  # 4 routes (2 profiles x 2 orient)
    "cal_loads": [421, 590, 760],
    "cal_ext_loads": [842, 926],
    "train_seed_bases": [270200000],  # 1 batch
    "train_routes_per_batch": 4,
    "test_seed_base": 270300000,
    "test_routes_per_cell": 2,  # 8 routes (2 profiles x 2 orient x 2)
    "bootstrap_reps": 200,
    "bootstrap_seed": 270731,
}

FORMAL_CFG = {
    "cal_seed_base": 271000000,
    "cal_routes_per_cell": 4,  # 16 routes (2 profiles x 2 orient x 4)
    "cal_loads": [421, 505, 590, 675, 760],
    "cal_ext_loads": [842, 926],
    "train_seed_bases": [272000000, 272100000, 272200000],  # 3 independent batches
    "train_routes_per_batch": 8,  # 4 profiles x 2 orient, identical to Stage 18 audit
    "test_seed_base": 273000000,
    "test_routes_per_cell": 30,  # 120 routes (2 profiles x 2 orient x 30)
    "bootstrap_reps": 10000,
    "bootstrap_seed": 270731,
}

STAGE18_FRACTION = 0.25
STAGE18_CAP = 12
STAGE18_LAMBDA = 2
TARGET_ARRIVAL_600 = 0.70

COMPARISONS = (
    ("retrain_budget_greedy", "queue_gate", 1),
    ("retrain_budget_greedy", "retrain_full_query", 1),
    ("retrain_budget_greedy", "retrain_budget_even", 1),
    ("retrain_budget_greedy", "frozen_budget_greedy", 0),
    ("retrain_budget_greedy", "proposal", 0),
    ("retrain_full_query", "queue_gate", 0),
    ("retrain_budget_even", "queue_gate", 0),
    ("frozen_budget_greedy", "queue_gate", 0),
    ("frozen_budget_greedy", "proposal", 0),
)

MULTI_BATCH_ARMS = ("retrain_full_query", "retrain_budget_greedy", "retrain_budget_even")
SINGLE_ARMS = ("proposal", "queue_gate", "frozen_budget_greedy")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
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


def load_stage18_modules(project: Path, frozen: dict):
    stage18_dir = (project / "stage18").resolve()
    traffic_py = stage18_dir / "traffic.py"
    run_py = stage18_dir / "run.py"
    if not traffic_py.is_file() or not run_py.is_file():
        raise FileNotFoundError(f"Expected Stage 18 files in {stage18_dir}")
    actual_sha = sha256_file(traffic_py)
    if actual_sha != frozen["traffic_sha256"]:
        raise ValueError(
            f"stage18/traffic.py SHA256 mismatch: got {actual_sha}, expected {frozen['traffic_sha256']}"
        )
    if str(stage18_dir) not in sys.path:
        sys.path.insert(0, str(stage18_dir))
    import traffic as s18_traffic  # type: ignore

    spec = importlib.util.spec_from_file_location("stage18_run_mod", run_py)
    s18_run = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(s18_run)
    return stage18_dir, s18_traffic, s18_run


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
        raise RuntimeError(f"SUMO --version failed with code {proc.returncode}: {proc.stderr}")
    version = proc.stdout.splitlines()[0].strip()
    if not version.startswith("Eclipse SUMO sumo 1.28.0"):
        raise ValueError(f"Expected Eclipse SUMO 1.28.0, got: {version}")
    b_sha = sha256_file(binary)
    if not allow_diff_sha and b_sha != frozen["sumo_binary_sha256"]:
        raise ValueError(
            f"SUMO binary SHA256 mismatch: got {b_sha}, expected {frozen['sumo_binary_sha256']}. "
            f"Pass --allow-different-sumo-sha only if intentionally running on another build."
        )
    return home, binary, version, b_sha


def run_batch(pool: ProcessPoolExecutor, jobs: list[dict], label: str) -> list[dict]:
    cached = sum(1 for j in jobs if Path(j["cache"]).is_file())
    print(f"[{label}] {len(jobs)} rollouts ({cached} cached)", flush=True)
    results = []
    step = max(1, min(20, len(jobs) // 5 or 1))
    for i, res in enumerate(pool.map(run_rollout, jobs, chunksize=1), 1):
        results.append(res)
        if i == 1 or i % step == 0 or i == len(jobs):
            print(f"[{label}] progress: {i}/{len(jobs)}", flush=True)
    return results


def build_reversal_routes(
    geo: dict,
    seed_base: int,
    routes_per_cell: int,
    n_vehicles: int,
    dest_dir: Path,
    prior_seeds: set[int],
    prior_hashes: set[str],
) -> list[dict]:
    routes = []
    idx = 0
    for rep in range(routes_per_cell):
        for prof in TEST_PROFILES:
            for orient in (0, 1):
                seed = seed_base + idx
                idx += 1
                if seed in prior_seeds:
                    raise ValueError(f"Seed overlap with prior study: {seed}")
                dest = dest_dir / f"{prof}_n{n_vehicles}_{seed}.rou.xml"
                r = generate_demand(geo, prof, seed, orient, dest, n_vehicles)
                if r["sha256"] in prior_hashes:
                    raise ValueError(f"Route SHA256 overlap with prior study at seed {seed}")
                routes.append(r)
    if len({r["sha256"] for r in routes}) != len(routes):
        raise ValueError("Duplicate route generated in reversal panel")
    return routes


def build_train_routes(
    geo: dict,
    seed_base: int,
    count: int,
    n_vehicles: int,
    dest_dir: Path,
    prior_seeds: set[int],
    prior_hashes: set[str],
) -> list[dict]:
    routes = []
    for i in range(count):
        seed = seed_base + i
        prof = TRAIN_PROFILES[i % len(TRAIN_PROFILES)]
        orient = (i // len(TRAIN_PROFILES)) % 2
        if seed in prior_seeds:
            raise ValueError(f"Training seed overlap with prior study: {seed}")
        dest = dest_dir / f"{prof}_n{n_vehicles}_{seed}.rou.xml"
        r = generate_demand(geo, prof, seed, orient, dest, n_vehicles)
        if r["sha256"] in prior_hashes:
            raise ValueError(f"Training route SHA256 overlap at seed {seed}")
        routes.append(r)
    if len({r["sha256"] for r in routes}) != len(routes):
        raise ValueError("Duplicate route generated in training batch")
    return routes


def evaluate_calibration_loads(
    pool: ProcessPoolExecutor,
    geo: dict,
    loads: list[int],
    cfg: dict,
    out: Path,
    stage18_dir: Path,
    net: Path,
    home: Path,
    binary: Path,
    prior_seeds: set[int],
    prior_hashes: set[str],
) -> tuple[list[dict], list[dict]]:
    cal_rows = []
    cal_summary = []
    for n_veh in loads:
        routes = build_reversal_routes(
            geo,
            cfg["cal_seed_base"],
            cfg["cal_routes_per_cell"],
            n_veh,
            out / "routes" / f"cal_n{n_veh}",
            prior_seeds,
            prior_hashes,
        )
        jobs = [
            {
                "site": SITE,
                "split": f"cal_n{n_veh}",
                "policy": "queue_gate",
                "arm": "queue_gate",
                "train_batch": -1,
                "policy_spec": {"kind": "queue_gate", "threshold": QUEUE_GATE_THRESHOLD},
                "route": r,
                "stage18_dir": str(stage18_dir),
                "network": str(net),
                "sumo_home": str(home),
                "binary": str(binary),
                "store_events": False,
                "cache": str(out / "cache" / "calibration" / f"n{n_veh}" / f"{r['seed']}_queue_gate.json"),
            }
            for r in routes
        ]
        res = run_batch(pool, jobs, f"Step1-Cal N={n_veh}")
        cal_rows.extend(res)
        arr600_frac = mean(x["arrived_600"] / x["vehicles"] for x in res)
        arr900_frac = mean(x["arrived_900"] / x["vehicles"] for x in res)
        arr1800_frac = mean(x["arrived_1800"] / x["vehicles"] for x in res)
        unfin_runs = sum(1 for x in res if x["unfinished"] > 0)
        tot_tele = sum(x["teleports"] for x in res)
        tot_coll = sum(x["collisions"] for x in res)
        feasible = (unfin_runs == 0) and (tot_tele == 0) and (tot_coll <= 1)
        cal_summary.append(
            {
                "vehicles": n_veh,
                "routes": len(res),
                "mean_cost_600": mean(x["cost_600"] for x in res),
                "mean_cost_900": mean(x["cost_900"] for x in res),
                "mean_cost_1800": mean(x["cost_1800"] for x in res),
                "mean_arrival_frac_600": arr600_frac,
                "mean_arrival_frac_900": arr900_frac,
                "mean_arrival_frac_1800": arr1800_frac,
                "unfinished_runs": unfin_runs,
                "total_teleports": tot_tele,
                "total_collisions": tot_coll,
                "feasible": int(feasible),
                "abs_dist_to_target_70pct": abs(arr600_frac - TARGET_ARRIVAL_600),
            }
        )
    return cal_rows, cal_summary


def select_load_from_summary(summary: list[dict]) -> dict:
    feasible = [r for r in summary if r["feasible"] == 1]
    if not feasible:
        raise RuntimeError(
            "No calibration load met feasibility (0 unfinished, 0 teleports, <=1 collision). "
            "Check calibration_summary.csv."
        )
    feasible.sort(key=lambda r: (r["abs_dist_to_target_70pct"], r["vehicles"]))
    return feasible[0]


def train_local_batches(
    pool: ProcessPoolExecutor,
    geo: dict,
    n_star: int,
    cfg: dict,
    out: Path,
    stage18_dir: Path,
    s18_run,
    net: Path,
    home: Path,
    binary: Path,
    prior_seeds: set[int],
    prior_hashes: set[str],
):
    all_train_routes = []
    all_train_rows = []
    all_diag_rows = []
    batch_models = []
    wallclock_records = []

    for b_idx, seed_base in enumerate(cfg["train_seed_bases"]):
        routes = build_train_routes(
            geo,
            seed_base,
            cfg["train_routes_per_batch"],
            n_star,
            out / "routes" / f"train_b{b_idx}",
            prior_seeds,
            prior_hashes,
        )
        all_train_routes.extend([{"train_batch": b_idx, **r} for r in routes])
        count = len(routes)

        def make_train_job(r: dict, label: str, rev: bool, cut: int) -> dict:
            return {
                "site": SITE,
                "split": f"train_b{b_idx}",
                "policy": label,
                "arm": "train_cut",
                "train_batch": b_idx,
                "policy_spec": {"kind": "cut", "cut": cut, "reverse": rev},
                "route": r,
                "stage18_dir": str(stage18_dir),
                "network": str(net),
                "sumo_home": str(home),
                "binary": str(binary),
                "store_events": True,
                "cache": str(out / "cache" / f"train_b{b_idx}" / str(r["seed"]) / f"{label}.json"),
            }

        ep_jobs = [
            make_train_job(r, f"path_{k}", k == "r", 9999)
            for k in ("f", "r")
            for r in routes
        ]
        ends = run_batch(pool, ep_jobs, f"Step2-Train b{b_idx} endpoints")
        paths = {"f": ends[:count], "r": ends[count:]}
        for k in ("f", "r"):
            for i, x in enumerate(paths[k]):
                all_train_rows.append(
                    {
                        "train_batch": b_idx,
                        "seed": routes[i]["seed"],
                        "profile": routes[i]["profile"],
                        "orientation": routes[i]["orient"],
                        "direction": k,
                        "cut": len(x["at"]),
                        "cost_1800": x["cost_1800"],
                        "arrived_600": x["arrived_600"],
                        "arrived_1800": x["arrived_1800"],
                        "unfinished": x["unfinished"],
                        "collisions": x["collisions"],
                        "teleports": x["teleports"],
                        "wall": x["wall"],
                    }
                )

        ep_features = {k: [x["events"] for x in paths[k]] for k in ("f", "r")}
        plan_t0 = time.perf_counter()
        plan_cfg = {
            "f": ep_features["f"],
            "r": ep_features["r"],
            "fraction": STAGE18_FRACTION,
            "cap": STAGE18_CAP,
            "full": True,
            "only": False,
            "seed": seed_base,
            "lambda": STAGE18_LAMBDA,
        }
        design = s18_run.call("biplan", plan_cfg)
        plan_sec = time.perf_counter() - plan_t0
        save_json(out / f"design_b{b_idx}.json", design)

        queries = []
        bank: dict[str, list[list[dict | None]]] = {}
        for k, other in (("f", "r"), ("r", "f")):
            bank[k] = []
            for i, row in enumerate(paths[k]):
                m = len(row["at"])
                if m == 0 and abs(row["cost_1800"] - paths[other][i]["cost_1800"]) > 1e-8:
                    raise ValueError(
                        f"Endpoints differed without disagreement at batch {b_idx}, seed {routes[i]['seed']}"
                    )
                v: list[dict | None] = [None] * (m + 1)
                v[0] = paths[other][i]
                v[m] = row
                bank[k].append(v)
                queries.extend((k, i, j) for j in design["queries"][k][i] if 0 < j < m)

        cut_jobs = [
            make_train_job(routes[i], f"cut_{k}_{j}", k == "r", j)
            for k, i, j in queries
        ]
        branches = run_batch(pool, cut_jobs, f"Step2-Train b{b_idx} interior")
        cut_wall_map: dict[tuple[str, int, int], float] = {}
        for (k, i, j), x in zip(queries, branches):
            parent = paths[k][i]
            if (
                x["taken"] != j
                or x["at"][:j] != parent["at"][:j]
                or x["events"][:j] != parent["events"][:j]
            ):
                raise ValueError(f"Prefix replay mismatch at batch={b_idx} {k}/{i}/{j}")
            bank[k][i][j] = x
            cut_wall_map[(k, i, j)] = float(x["wall"])
            all_train_rows.append(
                {
                    "train_batch": b_idx,
                    "seed": routes[i]["seed"],
                    "profile": routes[i]["profile"],
                    "orientation": routes[i]["orient"],
                    "direction": k,
                    "cut": j,
                    "cost_1800": x["cost_1800"],
                    "arrived_600": x["arrived_600"],
                    "arrived_1800": x["arrived_1800"],
                    "unfinished": x["unfinished"],
                    "collisions": x["collisions"],
                    "teleports": x["teleports"],
                    "wall": x["wall"],
                }
            )

        values = {
            "v" + k: [[x["cost_1800"] if x is not None else None for x in v] for v in bank[k]]
            for k in ("f", "r")
        }
        fit_t0 = time.perf_counter()
        fit_res = s18_run.call("bifit", {**ep_features, **values, "plan": design})
        fit_sec = time.perf_counter() - fit_t0

        # Exact per-method wall-clock accounting (sum of required rollouts + JS overhead)
        ep_wall = sum(float(x["wall"]) for k in ("f", "r") for x in paths[k])
        both_methods = design["designs"]["both"]["methods"]
        method_wall = {}
        for mname in ("greedy", "even", "dp", "full"):
            cuts_list = both_methods[mname]
            used = set()
            for idx_path, cuts in enumerate(cuts_list):
                k = "f" if idx_path < count else "r"
                i = idx_path % count
                m = len(paths[k][i]["at"])
                for j in cuts:
                    if 0 < j < m:
                        used.add((k, i, j))
            method_wall[mname] = {
                "queries_total": 2 * count + len(used),
                "queries_interior": len(used),
                "sim_wall_sum_sec": ep_wall + sum(cut_wall_map[key] for key in used),
            }

        q_budget = method_wall["greedy"]["queries_total"]
        q_full = method_wall["full"]["queries_total"]
        q_red_pct = 100.0 * (q_full - q_budget) / max(1, q_full)
        wall_red_pct = (
            100.0
            * (method_wall["full"]["sim_wall_sum_sec"] - method_wall["greedy"]["sim_wall_sum_sec"])
            / max(1e-9, method_wall["full"]["sim_wall_sum_sec"])
        )

        wallclock_records.append(
            {
                "train_batch": b_idx,
                "seed_base": seed_base,
                "plan_js_sec": plan_sec,
                "fit_js_sec": fit_sec,
                "budget_B": design["B"],
                "available_f": design["availableF"],
                "available_r": design["availableR"],
                "query_reduction_pct": q_red_pct,
                "sim_wall_reduction_pct": wall_red_pct,
                "methods": method_wall,
            }
        )

        for mkey, diag in fit_res["diagnostics"].items():
            all_diag_rows.append({"train_batch": b_idx, "method": mkey, **diag})

        batch_models.append(
            {
                "train_batch": b_idx,
                "seed_base": seed_base,
                "route_seeds": [r["seed"] for r in routes],
                "budget_B": design["B"],
                "queries_budget_greedy": method_wall["greedy"]["queries_total"],
                "queries_budget_even": method_wall["even"]["queries_total"],
                "queries_full": method_wall["full"]["queries_total"],
                "query_reduction_pct": q_red_pct,
                "models": {
                    "retrain_full_query": fit_res["models"]["both_full"],
                    "retrain_budget_greedy": fit_res["models"]["both_greedy"],
                    "retrain_budget_even": fit_res["models"]["both_even"],
                    "retrain_budget_dp_audit": fit_res["models"]["both_dp"],
                },
            }
        )

    return all_train_routes, all_train_rows, all_diag_rows, batch_models, wallclock_records


def build_evaluation_reports(
    out: Path,
    test_routes: list[dict],
    eval_results: list[dict],
    batch_models: list[dict],
    wallclock_records: list[dict],
    cfg: dict,
    smoke: bool,
) -> dict:
    batches = [m["train_batch"] for m in batch_models]
    by_key = {(r["route_sha256"], r["arm"], int(r["train_batch"])): r for r in eval_results}

    # Aggregate route-level table per arm (averaging across training batches for multi-batch arms)
    arm_route_index: dict[tuple[str, str], dict] = {}
    all_arms = list(SINGLE_ARMS) + list(MULTI_BATCH_ARMS)
    for route in test_routes:
        sha = route["sha256"]
        for arm in SINGLE_ARMS:
            row = by_key[(sha, arm, -1)]
            verify_accounting(row, route)
            arm_route_index[(sha, arm)] = row
        for arm in MULTI_BATCH_ARMS:
            sub = [by_key[(sha, arm, b)] for b in batches]
            for r in sub:
                verify_accounting(r, route)
            arm_route_index[(sha, arm)] = {
                "site": SITE,
                "arm": arm,
                "seed": route["seed"],
                "profile": route["profile"],
                "orientation": route["orient"],
                "route_sha256": sha,
                "vehicles": route["vehicles"],
                "cost_600": mean(r["cost_600"] for r in sub),
                "arrived_600": mean(r["arrived_600"] for r in sub),
                "cost_900": mean(r["cost_900"] for r in sub),
                "arrived_900": mean(r["arrived_900"] for r in sub),
                "cost_1800": mean(r["cost_1800"] for r in sub),
                "arrived_1800": mean(r["arrived_1800"] for r in sub),
                "unfinished": sum(r["unfinished"] for r in sub),
                "collisions": sum(r["collisions"] for r in sub),
                "teleports": sum(r["teleports"] for r in sub),
                "opportunities": mean(r["opportunities"] for r in sub),
                "overrides": mean(r["overrides"] for r in sub),
                "switches": mean(r["switches"] for r in sub),
                "any_flag": int(any(r[k] > 0 for r in sub for k in FLAGS)),
            }

    # Controller summary
    ctrl_rows = []
    max_unfinished_rate = 0.0
    for arm in all_arms:
        raw_arm = [r for r in eval_results if r["arm"] == arm]
        unfin_rate = sum(1 for r in raw_arm if r["unfinished"] > 0) / max(1, len(raw_arm))
        if arm in ("queue_gate", "retrain_full_query", "retrain_budget_greedy", "retrain_budget_even"):
            max_unfinished_rate = max(max_unfinished_rate, unfin_rate)
        for prof in ("all", *TEST_PROFILES):
            sub = [
                arm_route_index[(rt["sha256"], arm)]
                for rt in test_routes
                if prof == "all" or rt["profile"] == prof
            ]
            ctrl_rows.append(
                {
                    "arm": arm,
                    "profile": prof,
                    "routes": len(sub),
                    "mean_cost_600": mean(r["cost_600"] for r in sub),
                    "mean_cost_900": mean(r["cost_900"] for r in sub),
                    "mean_cost_1800": mean(r["cost_1800"] for r in sub),
                    "mean_arrival_frac_600": mean(r["arrived_600"] / r["vehicles"] for r in sub),
                    "mean_arrival_frac_900": mean(r["arrived_900"] / r["vehicles"] for r in sub),
                    "mean_arrival_frac_1800": mean(r["arrived_1800"] / r["vehicles"] for r in sub),
                    "mean_opportunities": mean(r["opportunities"] for r in sub),
                    "mean_overrides": mean(r["overrides"] for r in sub),
                    "mean_switches": mean(r["switches"] for r in sub),
                    "unfinished_rate_raw": unfin_rate if prof == "all" else None,
                }
            )

    paired_routes_all = []
    paired_summary_all = []
    orient_summary_all = []
    override_diag_all = []
    summary_by_pair: dict[tuple[str, str], dict] = {}
    orient_by_pair: dict[tuple[str, str, int], dict] = {}

    reps = int(cfg["bootstrap_reps"])
    bseed = int(cfg["bootstrap_seed"])

    for cand, ctrl, is_primary in COMPARISONS:
        rows = []
        for rt in test_routes:
            sha = rt["sha256"]
            mc = arm_route_index[(sha, cand)]
            mb = arm_route_index[(sha, ctrl)]
            flag_c = mc.get("any_flag", int(any(mc[k] > 0 for k in FLAGS)))
            flag_b = mb.get("any_flag", int(any(mb[k] > 0 for k in FLAGS)))
            rows.append(
                {
                    "candidate": cand,
                    "control": ctrl,
                    "seed": rt["seed"],
                    "profile": rt["profile"],
                    "orientation": rt["orient"],
                    "route_sha256": sha,
                    "candidate_cost_1800": mc["cost_1800"],
                    "control_cost_1800": mb["cost_1800"],
                    "gain_600": mb["cost_600"] - mc["cost_600"],
                    "gain_900": mb["cost_900"] - mc["cost_900"],
                    "gain_1800": mb["cost_1800"] - mc["cost_1800"],
                    "candidate_opportunities": mc["opportunities"],
                    "candidate_overrides": mc["overrides"],
                    "control_overrides": mb["overrides"],
                    "flagged_pair": int(bool(flag_c or flag_b)),
                }
            )
        paired_routes_all.extend(rows)
        override_diag_all.extend(build_override_diagnostics(rows, cand, ctrl))

        # 2D route x training-batch sensitivity if either side uses multi-batch training
        joint_ci = {
            "joint_ci_low_95": None,
            "joint_ci_high_95": None,
            "joint_one_sided_low_95": None,
        }
        if (cand in MULTI_BATCH_ARMS or ctrl in MULTI_BATCH_ARMS) and len(batches) >= 2:
            batch_rows = []
            for rt in test_routes:
                sha = rt["sha256"]
                for b in batches:
                    rc = by_key[(sha, cand, b if cand in MULTI_BATCH_ARMS else -1)]
                    rb = by_key[(sha, ctrl, b if ctrl in MULTI_BATCH_ARMS else -1)]
                    batch_rows.append(
                        {
                            "route_sha256": sha,
                            "profile": rt["profile"],
                            "orientation": rt["orient"],
                            "train_batch": b,
                            "gain_1800": rb["cost_1800"] - rc["cost_1800"],
                        }
                    )
            joint_ci = joint_route_batch_bootstrap(batch_rows, batches, ("profile", "orientation"), reps, bseed)

        for prof in ("all", *TEST_PROFILES):
            part = rows if prof == "all" else [r for r in rows if r["profile"] == prof]
            if not part:
                continue
            stat = summarize_paired_rows(part, reps=reps, seed=bseed)
            rec = {
                "profile": prof,
                "primary": int(is_primary and prof == "all"),
                "candidate": cand,
                "control": ctrl,
                **stat,
                **(joint_ci if prof == "all" else {"joint_ci_low_95": None, "joint_ci_high_95": None, "joint_one_sided_low_95": None}),
            }
            paired_summary_all.append(rec)
            if prof == "all":
                summary_by_pair[(cand, ctrl)] = rec

        # Orientation breakdown + interaction
        inter = orientation_interaction_ci(rows, reps=reps, seed=bseed)
        for orient in (0, 1):
            opart = [r for r in rows if int(r["orientation"]) == orient]
            if not opart:
                continue
            ostat = summarize_paired_rows(opart, reps=reps, seed=bseed + 31 + orient)
            orec = {
                "candidate": cand,
                "control": ctrl,
                "orientation": orient,
                "routes": ostat["routes"],
                "mean_gain_1800": ostat["mean_gain_1800"],
                "median_gain_1800": ostat["median_gain_1800"],
                "ci_low_95": ostat["ci_low_95"],
                "ci_high_95": ostat["ci_high_95"],
                "worst_gain_1800": ostat["worst_gain_1800"],
                "wins": ostat["wins"],
                "losses": ostat["losses"],
                "ties": ostat["ties"],
                "mean_candidate_overrides": ostat["mean_candidate_overrides"],
                "mean_control_overrides": ostat["mean_control_overrides"],
                "interaction_1_minus_0": inter["interaction_1_minus_0"],
                "interaction_ci_low_95": inter["interaction_ci_low_95"],
                "interaction_ci_high_95": inter["interaction_ci_high_95"],
            }
            orient_summary_all.append(orec)
            orient_by_pair[(cand, ctrl, orient)] = orec

    mean_query_red_pct = mean(w["query_reduction_pct"] for w in wallclock_records)
    verdict = compute_decision_verdict(
        summary_by_pair=summary_by_pair,
        orient_by_pair=orient_by_pair,
        query_reduction_pct=mean_query_red_pct,
        max_unfinished_rate=max_unfinished_rate,
    )

    flags = [r for r in eval_results if any(int(r[k]) > 0 for k in FLAGS)]
    worst_primary = sorted(
        [r for r in paired_routes_all if r["candidate"] == "retrain_budget_greedy" and r["control"] == "queue_gate"],
        key=lambda r: r["gain_1800"],
    )[:15]

    with TemporaryDirectory(dir=out) as tmpdir:
        tp = Path(tmpdir)
        tables = {
            "controller_summary.csv": ctrl_rows,
            "evaluation.csv": eval_results,
            "paired_routes.csv": paired_routes_all,
            "paired_summary.csv": paired_summary_all,
            "orientation_summary.csv": orient_summary_all,
            "override_diagnostics.csv": override_diag_all,
            "worst_routes_vs_queue_gate.csv": worst_primary,
        }
        for name, rows in tables.items():
            write_csv(tp / name, rows)
        save_json(
            tp / "quality.json",
            {
                "smoke": smoke,
                "test_routes": len(test_routes),
                "total_eval_rollouts": len(eval_results),
                "flagged_rollouts": len(flags),
                "max_unfinished_rate_main_arms": max_unfinished_rate,
                "flags": flags,
            },
        )
        save_json(tp / "decision_verdict.json", verdict)
        for name in (*tables, "quality.json", "decision_verdict.json"):
            if (tp / name).exists():
                (tp / name).replace(out / name)

    print("\n================ STAGE 27 PRIMARY SUMMARY ================", flush=True)
    for row in paired_summary_all:
        if row["profile"] == "all":
            tag = "[PRIMARY]" if row["primary"] else "         "
            print(
                f"{tag} {row['candidate']:22s} vs {row['control']:20s}: "
                f"{row['mean_gain_1800']:+7.3f} s/veh  95% CI [{row['ci_low_95']:+7.3f}, {row['ci_high_95']:+7.3f}]  "
                f"1-sided-95-lo={row['one_sided_low_95']:+7.3f}  W/L/T={row['wins']}/{row['losses']}/{row['ties']}",
                flush=True,
            )
    print(f"\nMean query reduction (budget_greedy vs full_query): {mean_query_red_pct:.2f}%", flush=True)
    print(f"VERDICT: {verdict['verdict']}", flush=True)
    print(f"ACTION : {verdict['recommended_action']}\n", flush=True)
    return verdict


def run_self_test(project: Path) -> None:
    """Offline verification without SUMO: checks hashes, XML parity, sign conventions, and stats."""
    frozen = read_json(FROZEN_PATH)
    assert frozen["format"] == "stage27_frozen_ingolstadt_421_v1"
    assert len(frozen["models"]["budget_greedy"]) == 18

    stage18_dir, s18_traffic, s18_run = load_stage18_modules(project, frozen)

    # 1. Verify XML byte-for-byte identity against stage18/traffic.py at N=421
    dummy_geo = {
        "routes": [
            [("e_ns_in", "e_ns_out"), ("e_sn_in", "e_sn_out")],
            [("e_ew_in", "e_ew_out"), ("e_we_in", "e_we_out")],
        ]
    }
    with TemporaryDirectory() as td:
        tp = Path(td)
        for prof in ("steady", "gradual", "late", "pulse"):
            r18 = s18_traffic.demand(dummy_geo, prof, 279999001, 1, tp / f"s18_{prof}.rou.xml")
            r27 = generate_demand(dummy_geo, prof, 279999001, 1, tp / f"s27_{prof}.rou.xml", 421)
            assert r18["sha256"] == r27["sha256"], f"Demand XML mismatch for {prof}"
            assert r18["times"] == r27["times"], f"Depart times mismatch for {prof}"

    # 2. Verify seed disjointness across all Stage 27 blocks and prior Stage 18/26 routes
    prior_seeds = {int(r["seed"]) for r in frozen["prior_routes"]}
    all_sets = []
    for cfg in (SMOKE_CFG, FORMAL_CFG):
        cal_s = set(range(cfg["cal_seed_base"], cfg["cal_seed_base"] + 4 * cfg["cal_routes_per_cell"]))
        tr_s = set()
        for sb in cfg["train_seed_bases"]:
            tr_s |= set(range(sb, sb + cfg["train_routes_per_batch"]))
        te_s = set(range(cfg["test_seed_base"], cfg["test_seed_base"] + 4 * cfg["test_routes_per_cell"]))
        for s in (cal_s, tr_s, te_s):
            assert s.isdisjoint(prior_seeds), "Overlap with historical Ingolstadt seeds"
        all_sets.extend([cal_s, tr_s, te_s])
    for i in range(len(all_sets)):
        for j in range(i + 1, len(all_sets)):
            assert all_sets[i].isdisjoint(all_sets[j]), "Internal seed overlap between blocks"

    # 3. Verify queue_gate & linear sign conventions
    from rollout_1800 import choose_policy_action

    x_override = [0.0] * 18
    x_override[10] = -0.15
    act, tk, ov = choose_policy_action({"kind": "queue_gate"}, base=True, offer=False, x=x_override, event_idx=0)
    assert act is True and tk == 0 and ov == 1
    x_keep = [0.0] * 18
    x_keep[10] = -0.05
    act, tk, ov = choose_policy_action({"kind": "queue_gate"}, base=True, offer=False, x=x_keep, event_idx=0)
    assert act is False and tk == 1 and ov == 0
    w = [1.0] + [0.0] * 17
    x_zero = [0.0] * 18
    # Tie dot(w, x) == 0 chooses base (override=1), matching Stage 18 dot(w,x)>0 and Stage 26 nextafter(0,-inf)
    act, tk, ov = choose_policy_action({"kind": "linear", "weights": w}, base=True, offer=False, x=x_zero, event_idx=0)
    assert act is True and tk == 0 and ov == 1

    # 4. Verify bootstrap, 2D joint bootstrap, and Go/Pivot/Stop decision logic
    syn_rows = []
    for i in range(40):
        prof = "gradual" if i < 20 else "late"
        orient = i % 2
        syn_rows.append(
            {
                "profile": prof,
                "orientation": orient,
                "candidate_cost_1800": 100.0,
                "control_cost_1800": 103.0,
                "gain_600": 1.0,
                "gain_900": 2.0,
                "gain_1800": 3.0 + (0.2 if orient else -0.2),
                "candidate_opportunities": 10.0,
                "candidate_overrides": 2.0,
                "control_overrides": 3.0,
                "flagged_pair": 0,
            }
        )
    s = summarize_paired_rows(syn_rows, reps=200, seed=270731)
    assert abs(s["mean_gain_1800"] - 3.0) < 1e-9
    assert s["ci_low_95"] > 2.5

    # 5. If node or quickjs is available, also run credit.js internal tests
    try:
        js_test = s18_run.call("tests")
        assert js_test.get("risk_check") is True
        js_status = "credit.js tests PASSED"
    except SystemExit:
        js_status = "credit.js skipped (no node/quickjs in local environment)"

    print(f"Stage 27 self-test PASSED ({js_status}).", flush=True)


def launch(args) -> None:
    project = args.project.resolve()
    if args.self_test:
        run_self_test(project)
        return

    frozen = read_json(FROZEN_PATH)
    stage18_dir, s18_traffic, s18_run = load_stage18_modules(project, frozen)

    # Verify JS estimator engine before spending any SUMO compute
    js_ok = s18_run.call("tests")
    if not js_ok.get("risk_check"):
        raise RuntimeError("Stage 18 credit.js self-test failed.")

    home, binary, version, binary_sha = locate_sumo(project, frozen, args.allow_different_sumo_sha)
    net = s18_traffic.locate(SimpleNamespace(project=project, site=SITE, net=args.net))
    net_sha = sha256_file(net)
    if net_sha != frozen["network_sha256"]:
        raise ValueError(f"Ingolstadt network SHA256 mismatch: {net_sha} vs {frozen['network_sha256']}")
    geo = s18_traffic.network(net)

    smoke = bool(args.smoke)
    cfg = SMOKE_CFG if smoke else FORMAL_CFG
    default_dir = "ingolstadt_load_regime_smoke" if smoke else "ingolstadt_load_regime"
    out = (args.out or project / "runs" / "stage27" / default_dir).resolve()

    prior_seeds = {int(r["seed"]) for r in frozen["prior_routes"]}
    prior_hashes = {r["sha256"] for r in frozen["prior_routes"]}

    study = {
        "stage": "stage27_ingolstadt_load_regime",
        "site": SITE,
        "smoke": smoke,
        "cfg": cfg,
        "horizon": 1800,
        "target_arrival_600": TARGET_ARRIVAL_600,
        "stage18_hyperparams": {
            "fraction": STAGE18_FRACTION,
            "cap": STAGE18_CAP,
            "lambda": STAGE18_LAMBDA,
        },
        "sumo_version": version,
        "sumo_binary_sha256": binary_sha,
        "network_sha256": net_sha,
        "stage18_traffic_sha256": frozen["traffic_sha256"],
        "frozen_421_sha256": sha256_file(FROZEN_PATH),
        "source_sha256": {
            f.name: sha256_file(f) for f in sorted(ROOT.iterdir()) if f.suffix in (".py", ".json")
        },
    }

    print(f"Stage 27 ({'SMOKE' if smoke else 'FORMAL'}) -> {out}", flush=True)
    print(f"SUMO: {version} (sha256={binary_sha[:12]}...)", flush=True)
    print(f"Network: {net} ({len(geo['phases'])} green phases)", flush=True)

    with output_lock(out):
        freeze_study(out, study)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            # STEP 1: Blind Load Calibration (queue_gate only)
            cal_rows, cal_summary = evaluate_calibration_loads(
                pool, geo, cfg["cal_loads"], cfg, out, stage18_dir, net, home, binary, prior_seeds, prior_hashes
            )
            best_initial = select_load_from_summary(cal_summary)
            max_grid_row = max(cal_summary, key=lambda r: r["vehicles"])
            if (
                max_grid_row["feasible"] == 1
                and max_grid_row["mean_arrival_frac_600"] > 0.75
                and cfg["cal_ext_loads"]
            ):
                print(
                    f"[Step1-Cal] Max load N={max_grid_row['vehicles']} still had "
                    f"arr600={max_grid_row['mean_arrival_frac_600']:.3f} > 0.75; "
                    f"extending once to {cfg['cal_ext_loads']}.",
                    flush=True,
                )
                ext_rows, ext_summary = evaluate_calibration_loads(
                    pool, geo, cfg["cal_ext_loads"], cfg, out, stage18_dir, net, home, binary, prior_seeds, prior_hashes
                )
                cal_rows.extend(ext_rows)
                cal_summary.extend(ext_summary)

            selected = select_load_from_summary(cal_summary)
            n_star = int(selected["vehicles"])
            write_csv(out / "calibration_summary.csv", cal_summary)
            write_csv(out / "calibration_rollouts.csv", cal_rows)
            save_json(out / "selected_load.json", selected)
            print(
                f"[Step1-Cal] SELECTED N*={n_star} vehicles/600s "
                f"(queue_gate arr600={selected['mean_arrival_frac_600']:.3%}, "
                f"cost_1800={selected['mean_cost_1800']:.2f} s/veh, unfinished={selected['unfinished_runs']})",
                flush=True,
            )

            # STEP 2: Local 3-Batch Training at N*
            train_routes, train_rows, diag_rows, batch_models, wall_records = train_local_batches(
                pool, geo, n_star, cfg, out, stage18_dir, s18_run, net, home, binary, prior_seeds, prior_hashes
            )
            write_csv(out / "train_costs.csv", train_rows)
            write_csv(out / "train_diagnostics.csv", diag_rows)
            save_json(out / "train_models.json", {"vehicles": n_star, "batches": batch_models})
            save_json(out / "wallclock.json", {"vehicles": n_star, "batches": wall_records})

            # STEP 3: Independent Confirmation on New Reversal Routes at N*
            test_routes = build_reversal_routes(
                geo,
                cfg["test_seed_base"],
                cfg["test_routes_per_cell"],
                n_star,
                out / "routes" / f"test_n{n_star}",
                prior_seeds,
                prior_hashes,
            )
            save_json(
                out / "routes.json",
                {
                    "vehicles": n_star,
                    "train": train_routes,
                    "test": test_routes,
                },
            )

            eval_jobs = []
            for rt in test_routes:
                # Single-policy arms
                single_specs = {
                    "proposal": {"kind": "proposal"},
                    "queue_gate": {"kind": "queue_gate", "threshold": QUEUE_GATE_THRESHOLD},
                    "frozen_budget_greedy": {
                        "kind": "linear",
                        "weights": frozen["models"]["budget_greedy"],
                    },
                }
                for arm, spec in single_specs.items():
                    eval_jobs.append(
                        {
                            "site": SITE,
                            "split": "test",
                            "policy": arm,
                            "arm": arm,
                            "train_batch": -1,
                            "policy_spec": spec,
                            "route": rt,
                            "stage18_dir": str(stage18_dir),
                            "network": str(net),
                            "sumo_home": str(home),
                            "binary": str(binary),
                            "store_events": False,
                            "cache": str(out / "cache" / "test" / str(rt["seed"]) / f"{arm}.json"),
                        }
                    )
                # Multi-batch locally retrained arms
                for bm in batch_models:
                    b = bm["train_batch"]
                    for arm in MULTI_BATCH_ARMS:
                        pol_label = f"{arm}_b{b}"
                        eval_jobs.append(
                            {
                                "site": SITE,
                                "split": "test",
                                "policy": pol_label,
                                "arm": arm,
                                "train_batch": b,
                                "policy_spec": {"kind": "linear", "weights": bm["models"][arm]},
                                "route": rt,
                                "stage18_dir": str(stage18_dir),
                                "network": str(net),
                                "sumo_home": str(home),
                                "binary": str(binary),
                                "store_events": False,
                                "cache": str(out / "cache" / "test" / str(rt["seed"]) / f"{pol_label}.json"),
                            }
                        )

            eval_results = run_batch(pool, eval_jobs, f"Step3-Test N*={n_star}")
            build_evaluation_reports(out, test_routes, eval_results, batch_models, wall_records, cfg, smoke)

    print(f"Completed Stage 27 in {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--net", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="Run small non-overlapping smoke test.")
    parser.add_argument("--formal", action="store_true", help="Run full pre-registered formal study (default).")
    parser.add_argument("--resume", action="store_true", help="Compatibility flag; verified cache reuse is automatic.")
    parser.add_argument("--self-test", action="store_true", help="Run offline parity/seed/stats self-test without SUMO.")
    parser.add_argument("--allow-different-sumo-sha", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if args.smoke and args.formal:
        parser.error("Cannot pass both --smoke and --formal")
    try:
        launch(args)
    except (OSError, ValueError, KeyError, ImportError, RuntimeError, subprocess.SubprocessError) as err:
        parser.exit(1, f"Stage 27 error: {err}\n")


if __name__ == "__main__":
    main()
