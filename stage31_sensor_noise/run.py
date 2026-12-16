"""Stage 31: Dual-Site Sensor Observation Noise Robustness Ablation (Zero Retraining).

Evaluates 6 frozen arms (proposal, queue_gate, full_query, budget_dp, budget_greedy,
budget_even) under paired Common-Random-Numbers (CRN) Gaussian observation noise
sigma in {0.00, 0.02, 0.05, 0.10} (sigma_bps in {0, 200, 500, 1000}) on the exact
60 stratified reversal routes per site (cologne1 421 veh, 1 batch; ingolstadt1 760 veh,
3 batches).

Automatically warm-starts all 1,200 clean (sigma=0.00) rollouts from Stage 29
(runs/stage29/budget_pareto) when present on disk, leaving 3,600 noisy rollouts
to simulate (~8-11 min on 16 CPU cores).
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

from rollout_noise import (
    HORIZON,
    QUEUE_GATE_THRESHOLD,
    NoisyConnProxy,
    generate_demand,
    load_stage18_traffic,
    read_json,
    run_rollout,
    save_json,
    sha256_file,
    verify_accounting,
)
from stats_noise import (
    FLAGS,
    aggregate_site_routes,
    paired_comparison,
    stratified_bootstrap_ci,
)


ROOT = Path(__file__).resolve().parent
FROZEN_PATH = ROOT / "frozen_noise_models.json"
ALL_SITES = ("cologne1", "ingolstadt1")
RULE_ARMS = {"proposal", "queue_gate"}
LEARNED_ARMS = ("full_query", "budget_dp", "budget_greedy", "budget_even")
ALL_ARMS = ("proposal", "queue_gate", *LEARNED_ARMS)
NOISE_LEVELS_BPS = (0, 200, 500, 1000)  # sigma in {0.00, 0.02, 0.05, 0.10}
BOOTSTRAP_SEED = 310731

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
        raise ValueError(f"Expected Eclipse SUMO sumo 1.28.0, got: {version}")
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


def load_clean_archive_index(
    site: str,
    site_frozen: dict,
    traffic_sha: str,
    binary_sha: str,
    s29_dir: Path,
    s28_dir: Path,
    s27_dir: Path,
) -> dict[tuple[str, str, int], dict]:
    """Load verified clean (sigma=0) archive rows, prioritizing Stage 29 (covers all 6 arms)."""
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

    # 1. Stage 29 has ALL 6 arms (proposal, queue_gate, full, b25_dp, b25_greedy, b25_even) on panel60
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
                arm31 = arm_map_29[row["arm"]]
                batch = int(row["train_batch"])
                index[(row["route_sha256"], arm31, batch)] = row

    # 2. Fallback to Stage 28 (cologne1) or Stage 27 (ingolstadt1) for any missing entries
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
                key = (row["route_sha256"], *pol_map_28[pol])
                index.setdefault(key, row)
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
                key = (row["route_sha256"], arm_map_27[arm], int(row["train_batch"]))
                index.setdefault(key, row)

    return index


def try_warm_start_clean_jobs(
    jobs: list[dict],
    archive_index: dict[tuple[str, str, int], dict],
    label: str,
) -> int:
    """Populate atomic cache for sigma_bps == 0 from verified Stage 27/28/29 archives."""
    if not archive_index:
        return 0
    imported = 0
    for job in jobs:
        if int(job["sigma_bps"]) != 0:
            continue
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
            "split": job["split"],
            "arm": job["arm"],
            "policy": job["policy"],
            "train_batch": int(job["train_batch"]),
            "sigma_bps": 0,
            "sigma": 0.0,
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
        print(f"[WarmStart/{label}] Reused {imported} verified clean (sigma=0) rollouts.", flush=True)
    return imported


def verify_smoke_checks(site: str, results: list[dict], site_frozen: dict) -> list[dict]:
    """Verify <1e-11 clean parity against Stage 29 AND confirm sigma=0.10 perturbs trajectories."""
    refs = {int(r["seed"]): r for r in site_frozen["smoke4_parity_budget_dp_b0"]}
    parity_rows = []
    for row in results:
        if (
            row["site"] == site
            and row["arm"] == "budget_dp"
            and int(row["train_batch"]) == 0
            and int(row["sigma_bps"]) == 0
        ):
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

    clean_map = {(int(r["seed"]), r["policy"]): float(r["cost_1800"]) for r in results if int(r["sigma_bps"]) == 0}
    noisy_map = {(int(r["seed"]), r["policy"]): float(r["cost_1800"]) for r in results if int(r["sigma_bps"]) == 1000}
    max_delta = max(abs(noisy_map[k] - clean_map[k]) for k in clean_map)
    if max_delta < 1e-9:
        raise RuntimeError(f"Smoke noise check FAILED on {site}: sigma=0.10 caused zero perturbation!")
    print(
        f"[SmokeCheck/{site}] Parity PASSED (<1e-11) & sigma=0.10 active (max |delta|={max_delta:.3f} s/veh).",
        flush=True,
    )
    return parity_rows


def run_batch(pool: ProcessPoolExecutor, jobs: list[dict], label: str, runner_fn=run_rollout) -> list[dict]:
    cached = sum(1 for j in jobs if Path(j["cache"]).is_file())
    print(f"[{label}] {len(jobs)} rollouts ({cached} cached, {len(jobs) - cached} to simulate)", flush=True)
    if not jobs:
        return []
    results = []
    step = max(1, min(48, len(jobs) // 10 or 1))
    for i, res in enumerate(pool.map(runner_fn, jobs, chunksize=1), 1):
        results.append(res)
        if i == 1 or i % step == 0 or i == len(jobs):
            print(f"[{label}] progress: {i}/{len(jobs)}", flush=True)
    return results


def execute_noise(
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
    paired_rows = []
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
        for sigma_bps in NOISE_LEVELS_BPS:
            stag = f"s{sigma_bps:04d}"
            for rt in routes:
                for r_arm in ("proposal", "queue_gate"):
                    jobs.append(
                        {
                            "site": site,
                            "split": "eval",
                            "arm": r_arm,
                            "policy": r_arm,
                            "train_batch": -1,
                            "sigma_bps": sigma_bps,
                            "policy_spec": make_policy_spec(r_arm),
                            "route": rt,
                            "stage18_dir": str(stage18_dir),
                            "network": str(net),
                            "sumo_home": str(home),
                            "binary": str(binary),
                            "cache": str(out / "cache" / site / stag / str(rt["seed"]) / f"{r_arm}.json"),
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
                                "sigma_bps": sigma_bps,
                                "policy_spec": make_policy_spec(arm, bd["models"][arm]),
                                "route": rt,
                                "stage18_dir": str(stage18_dir),
                                "network": str(net),
                                "sumo_home": str(home),
                                "binary": str(binary),
                                "cache": str(out / "cache" / site / stag / str(rt["seed"]) / f"{pol}.json"),
                            }
                        )

        if warm_start and not smoke:
            try_warm_start_clean_jobs(jobs, archive_indices.get(site, {}), site)

        res = run_batch(pool, jobs, f"Stage31-Noise/{site}", runner_fn=runner_fn)
        all_eval_rows.extend(res)

        if smoke and runner_fn is run_rollout:
            parity_rows_all.extend(verify_smoke_checks(site, res, sf))

        agg_by_sigma = {}
        raw_by_sigma = {}
        for sigma_bps in NOISE_LEVELS_BPS:
            agg_idx, raw_idx = aggregate_site_routes(routes, res, list(ALL_ARMS), RULE_ARMS, batch_ids, sigma_bps)
            agg_by_sigma[sigma_bps] = agg_idx
            raw_by_sigma[sigma_bps] = raw_idx

        agg_clean = agg_by_sigma[0]
        for sigma_bps in NOISE_LEVELS_BPS:
            sigma = sigma_bps / 10000.0
            agg_idx = agg_by_sigma[sigma_bps]
            raw_idx = raw_by_sigma[sigma_bps]
            for arm in ALL_ARMS:
                sub = [agg_idx[(rt["sha256"], arm)] for rt in routes]
                raw_arm = [r for r in res if int(r["sigma_bps"]) == sigma_bps and r["arm"] == arm]
                # Paired degradation vs clean (sigma=0): cost(sigma) - cost(0) (positive = noise hurts)
                deg_rows = [
                    {
                        "profile": rt["profile"],
                        "orientation": int(rt["orient"]),
                        "deg": agg_idx[(rt["sha256"], arm)]["cost_1800"] - agg_clean[(rt["sha256"], arm)]["cost_1800"],
                    }
                    for rt in routes
                ]
                deg_ci = (
                    stratified_bootstrap_ci(deg_rows, "deg", ("profile", "orientation"), reps=reps, seed=BOOTSTRAP_SEED + sigma_bps)
                    if sigma_bps > 0
                    else {"ci_low_95": 0.0, "ci_high_95": 0.0}
                )
                ctrl_rows.append(
                    {
                        "site": site,
                        "vehicles": int(sf["vehicles"]),
                        "train_batches": 1 if arm in RULE_ARMS else len(batch_ids),
                        "sigma": sigma,
                        "sigma_bps": sigma_bps,
                        "arm": arm,
                        "routes": len(sub),
                        "mean_cost_600": mean(r["cost_600"] for r in sub),
                        "mean_cost_900": mean(r["cost_900"] for r in sub),
                        "mean_cost_1800": mean(r["cost_1800"] for r in sub),
                        "degradation_vs_clean_1800": mean(d["deg"] for d in deg_rows),
                        "deg_ci_low_95": deg_ci["ci_low_95"],
                        "deg_ci_high_95": deg_ci["ci_high_95"],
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

            for cand, ctrl, is_primary in COMPARISONS:
                _, st = paired_comparison(routes, agg_idx, raw_idx, cand, ctrl, RULE_ARMS, batch_ids, reps, BOOTSTRAP_SEED + sigma_bps)
                paired_rows.append(
                    {
                        "site": site,
                        "sigma": sigma,
                        "sigma_bps": sigma_bps,
                        "primary": is_primary,
                        "candidate": cand,
                        "control": ctrl,
                        **st,
                    }
                )

        flags = [r for r in res if any(int(r[k]) > 0 for k in FLAGS)]
        quality_sites[site] = {
            "routes": len(routes),
            "train_batches": len(batch_ids),
            "noise_levels": len(NOISE_LEVELS_BPS),
            "total_rollouts": len(res),
            "from_archive_rollouts": sum(int(r.get("from_archive", 0)) for r in res),
            "newly_simulated_rollouts": sum(1 for r in res if int(r.get("from_archive", 0)) == 0),
            "flagged_rollouts": len(flags),
            "unfinished_rollouts": sum(1 for r in res if int(r["unfinished"]) > 0),
            "collisions_total": sum(int(r["collisions"]) for r in res),
            "teleports_total": sum(int(r["teleports"]) for r in res),
        }

    q_obj = {
        "stage": "stage31_sensor_noise",
        "smoke": smoke,
        "noise_levels_bps": list(NOISE_LEVELS_BPS),
        "sites": quality_sites,
        "total_flagged": sum(v["flagged_rollouts"] for v in quality_sites.values()),
    }

    with TemporaryDirectory(dir=out) as td:
        tp = Path(td)
        tables = {
            "noise_controller_summary.csv": ctrl_rows,
            "noise_paired_summary.csv": paired_rows,
            "evaluation.csv": all_eval_rows,
        }
        if parity_rows_all:
            tables["smoke_parity_check.csv"] = parity_rows_all
        for name, rows in tables.items():
            write_csv(tp / name, rows)
        save_json(tp / "quality.json", q_obj)
        for name in (*tables, "quality.json"):
            (tp / name).replace(out / name)

    print("\n================ STAGE 31 SENSOR NOISE SUMMARY (budget_dp vs queue_gate & proposal) ================", flush=True)
    for r in paired_rows:
        if r["candidate"] == "budget_dp" and r["control"] in ("queue_gate", "proposal"):
            print(
                f"  {r['site']:11s} | sigma={r['sigma']:.2f} | vs {r['control']:10s}: "
                f"{r['mean_gain_1800']:+6.2f} [{r['ci_low_95']:+6.2f}, {r['ci_high_95']:+6.2f}] s/veh "
                f"(cand={r['mean_candidate_cost_1800']:.2f} vs ctrl={r['mean_control_cost_1800']:.2f})",
                flush=True,
            )
    return q_obj


def run_self_test(project: Path) -> None:
    frozen = read_json(FROZEN_PATH)
    assert frozen["format"] == "stage31_sensor_noise_models_v1"
    s18_traffic = load_stage18_traffic(project / "stage18", expected_sha256=frozen["traffic_sha256"])

    # 1. Verify all 16 pre-fitted 18-dim weights & panel60
    total_models = 0
    for site in ALL_SITES:
        sf = frozen["sites"][site]
        assert len(sf["panel60"]) == 60
        assert len(sf["smoke4_parity_budget_dp_b0"]) == 4
        assert len(sf["batches"]) == (1 if site == "cologne1" else 3)
        for bd in sf["batches"]:
            for arm in LEARNED_ARMS:
                w = bd["models"][arm]
                assert len(w) == 18 and all(math.isfinite(x) for x in w), f"Bad weights {site} {arm}"
                total_models += 1
    assert total_models == 16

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
            r18 = s18_traffic.demand(dummy_geo, prof, 319999001, 1, tp / f"s18_{prof}.rou.xml")
            r31 = generate_demand(dummy_geo, prof, 319999001, 1, tp / f"s31_{prof}.rou.xml", 421)
            assert r18["sha256"] == r31["sha256"], f"XML parity failed for {prof}"
            assert r18["times"] == r31["times"], f"Depart times parity failed for {prof}"

    # 3. Verify NoisyConnProxy CRN determinism, physical clamping (0 <= q <= d <= 1), and std
    class _FakeLane:
        def __init__(self, v_map, h_map):
            self.v = v_map
            self.h = h_map
        def getLastStepVehicleNumber(self, l): return self.v[l]
        def getLastStepHaltingNumber(self, l): return self.h[l]

    class _FakeTraci:
        def __init__(self, v_map, h_map):
            self.lane = _FakeLane(v_map, h_map)

    info = {"lane_a": (0, 20.0), "lane_b": (1, 15.0)}
    ft = _FakeTraci({"lane_a": 10.0, "lane_b": 0.0}, {"lane_a": 10.0, "lane_b": 0.0})
    p1 = NoisyConnProxy(ft, info, route_seed=1442400000, sigma_bps=500)
    p2 = NoisyConnProxy(ft, info, route_seed=1442400000, sigma_bps=500)
    diffs_d = []
    for t in range(0, 1000, 5):
        p1.set_time(t)
        p2.set_time(t)
        for l in ("lane_a", "lane_b"):
            v1, h1 = p1.lane.getLastStepVehicleNumber(l), p1.lane.getLastStepHaltingNumber(l)
            v2, h2 = p2.lane.getLastStepVehicleNumber(l), p2.lane.getLastStepHaltingNumber(l)
            assert v1 == v2 and h1 == h2, "CRN determinism failed in NoisyConnProxy"
            cap = info[l][1]
            d_n, q_n = v1 / cap, h1 / cap
            assert 0.0 <= q_n <= d_n + 1e-12 and d_n <= 1.0 + 1e-12, f"Clamping failed: q={q_n}, d={d_n}"
            if l == "lane_a":
                diffs_d.append(d_n - 0.5)
    emp_std = math.sqrt(sum(x * x for x in diffs_d) / len(diffs_d))
    assert 0.035 < emp_std < 0.065, f"Unexpected empirical noise std: {emp_std}"

    print(
        f"Stage 31 self-test PASSED (models={total_models}, XML parity OK, "
        f"NoisyConnProxy CRN & clamping OK, emp_std@0.05={emp_std:.4f}).",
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

    default_dir = "sensor_noise_smoke" if smoke else "sensor_noise"
    out = (args.out or project / "runs" / "stage31" / default_dir).resolve()

    warm_start = (not args.no_warm_start) and (not smoke)
    archive_indices = {}
    if warm_start:
        s29_dir = (args.stage29_results or project / "runs" / "stage29" / "budget_pareto").resolve()
        s28_dir = (args.stage28_results or project / "runs" / "stage28" / "cologne_symmetric_panel").resolve()
        s27_dir = (args.stage27_results or project / "runs" / "stage27" / "ingolstadt_load_regime").resolve()
        for site in sites:
            archive_indices[site] = load_clean_archive_index(
                site, frozen["sites"][site], frozen["traffic_sha256"], binary_sha, s29_dir, s28_dir, s27_dir
            )

    study = {
        "stage": "stage31_sensor_noise",
        "smoke": smoke,
        "sites": sites,
        "arms": list(ALL_ARMS),
        "noise_levels_bps": list(NOISE_LEVELS_BPS),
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
        f"Stage 31 Sensor Noise Robustness ({'SMOKE' if smoke else 'FORMAL'}) | "
        f"sites={sites} | workers={args.workers} -> {out}",
        flush=True,
    )

    with output_lock(out):
        freeze_study(out, study)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            execute_noise(
                pool, out, sites, site_assets, frozen, archive_indices,
                stage18_dir, home, binary, smoke, warm_start,
            )

    print(f"Completed Stage 31 in {out}", flush=True)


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
        parser.exit(1, f"Stage 31 error: {err}\n")


if __name__ == "__main__":
    main()
