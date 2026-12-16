"""Stage 28: Cologne Symmetric 6-Arm Panel Completion (budget_even, proposal, queue_gate).

Evaluates three missing arms on the exact frozen Stage 24 Cologne reversal panel
(216 routes in formal mode; 4 routes in smoke mode), verifies exact parity with
archived Stage 24 budget_greedy in smoke mode, and merges with archived Stage 24
(budget_greedy, compact) and Stage 25 (full_query) to produce a complete 6-arm
symmetric Cologne report (and optional dual-site table alongside Stage 27).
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
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from rollout_1800 import (
    QUEUE_GATE_THRESHOLD,
    read_json,
    run_rollout,
    save_json,
    sha256_file,
    verify_accounting,
)
from stats_report import (
    build_override_diagnostics,
    orientation_interaction_ci,
    summarize_paired_rows,
)


ROOT = Path(__file__).resolve().parent
FROZEN_PATH = ROOT / "frozen_cologne_models.json"
SITE = "cologne1"
PROFILES = ("gradual", "late")
NEW_ARMS = ("budget_even", "proposal", "queue_gate")
HORIZONS = (600, 900, 1800)
FLAGS = ("unfinished", "collisions", "teleports")
BOOTSTRAP_SEED = 240731  # Exact match with Stage 24/25 inference seed

COMPARISONS_FORMAL = (
    ("budget_greedy", "queue_gate", 1),
    ("budget_greedy", "full_query", 1),
    ("budget_greedy", "budget_even", 1),
    ("budget_greedy", "proposal", 1),
    ("budget_greedy", "compact", 0),
    ("full_query", "queue_gate", 0),
    ("full_query", "proposal", 0),
    ("budget_even", "queue_gate", 0),
    ("budget_even", "full_query", 0),
    ("budget_even", "proposal", 0),
    ("budget_even", "compact", 0),
    ("proposal", "queue_gate", 0),
    ("compact", "proposal", 0),
    ("compact", "queue_gate", 0),
)

COMPARISONS_SMOKE = (
    ("budget_greedy", "queue_gate", 1),
    ("budget_greedy", "budget_even", 1),
    ("budget_greedy", "proposal", 1),
    ("budget_greedy", "compact", 0),
    ("budget_even", "queue_gate", 0),
    ("budget_even", "proposal", 0),
    ("proposal", "queue_gate", 0),
)

RUN_FIELDS = (
    "site",
    "profile",
    "orientation",
    "seed",
    "route_sha256",
    "policy",
    "vehicles",
    "cost_600",
    "arrived_600",
    "cost_900",
    "arrived_900",
    "cost_1800",
    "arrived_1800",
    "unfinished",
    "collisions",
    "teleports",
    "opportunities",
    "overrides",
    "switches",
)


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


def typed_eval_row(row: dict) -> dict:
    floats = {f"cost_{t}" for t in HORIZONS}
    ints = {f"arrived_{t}" for t in HORIZONS} | {
        "seed",
        "orientation",
        "vehicles",
        "opportunities",
        "overrides",
        "switches",
        *FLAGS,
    }
    return {
        k: float(v) if k in floats else int(v) if k in ints else v
        for k, v in row.items()
    }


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
        if read_json(p) != study:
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
            f"SUMO binary SHA256 mismatch: {b_sha} vs {frozen['sumo_binary_sha256']}"
        )
    return home, binary, version, b_sha


def load_stage24_panel(stage24_dir: Path, frozen: dict, smoke: bool) -> tuple[dict, list[dict], dict]:
    study24 = read_json(stage24_dir / "study.json")
    if (
        bool(study24["smoke"]) != smoke
        or study24["site"] != SITE
        or study24["checkpoints"] != list(HORIZONS)
        or study24["network_sha256"] != frozen["network_sha256"]
        or study24["stage18_traffic_sha256"] != frozen["traffic_sha256"]
    ):
        raise ValueError("Stage 24 directory does not match expected Cologne study metadata.")

    if not smoke:
        for fname, expected_sha in frozen["stage24_formal_hashes"].items():
            actual_sha = sha256_file(stage24_dir / fname)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"Stage 24 formal {fname} SHA256 mismatch: {actual_sha} vs {expected_sha}"
                )

    routes = read_json(stage24_dir / "routes.json")
    expected_n = 4 if smoke else 216
    if len(routes) != expected_n or len({r["sha256"] for r in routes}) != expected_n:
        raise ValueError(f"Expected {expected_n} unique Stage 24 routes, got {len(routes)}.")

    prior_seeds = {int(r["seed"]) for r in frozen["prior_train_routes"]}
    prior_hashes = {r["sha256"] for r in frozen["prior_train_routes"]}
    plan = {int(p["seed"]): (p["profile"], int(p["orientation"])) for p in study24["plan"]}

    resolved_routes = []
    for r in routes:
        seed = int(r["seed"])
        orient = int(r["orient"])
        if seed in prior_seeds or r["sha256"] in prior_hashes:
            raise ValueError(f"Route {seed} overlaps Stage 18 training routes.")
        if plan[seed] != (r["profile"], orient):
            raise ValueError(f"Route {seed} disagrees with Stage 24 study plan.")
        xml_path = stage24_dir / "routes" / f"{r['profile']}_{seed}.rou.xml"
        if not xml_path.is_file():
            alt_path = Path(r["path"])
            if alt_path.is_file():
                xml_path = alt_path
            else:
                raise FileNotFoundError(f"Route XML missing: {xml_path}")
        if sha256_file(xml_path) != r["sha256"]:
            raise ValueError(f"Route XML SHA256 changed: {xml_path}")
        resolved_routes.append(
            {
                "profile": r["profile"],
                "seed": seed,
                "orient": orient,
                "vehicles": len(r["times"]),
                "path": str(xml_path.resolve()),
                "sha256": r["sha256"],
                "times": r["times"],
            }
        )

    with (stage24_dir / "evaluation.csv").open(encoding="utf-8-sig", newline="") as f:
        s24_rows = [typed_eval_row(row) for row in csv.DictReader(f)]
    index = {(row["route_sha256"], row["policy"]): row for row in s24_rows}
    wanted = {(r["sha256"], p) for r in resolved_routes for p in ("budget_greedy", "compact")}
    if len(s24_rows) != len(wanted) or index.keys() != wanted:
        raise ValueError("Stage 24 evaluation.csv is incomplete or has duplicate rows.")
    for r in resolved_routes:
        for p in ("budget_greedy", "compact"):
            verify_accounting(index[(r["sha256"], p)], r)
    return study24, resolved_routes, index


def load_stage25_panel(stage25_dir: Path, frozen: dict, routes: list[dict]) -> dict:
    for fname, expected_sha in frozen["stage25_formal_hashes"].items():
        actual_sha = sha256_file(stage25_dir / fname)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Stage 25 formal {fname} SHA256 mismatch: {actual_sha} vs {expected_sha}"
            )
    with (stage25_dir / "evaluation_full_query.csv").open(encoding="utf-8-sig", newline="") as f:
        s25_rows = [typed_eval_row(row) for row in csv.DictReader(f)]
    index = {(row["route_sha256"], row["policy"]): row for row in s25_rows}
    wanted = {(r["sha256"], "full_query") for r in routes}
    if len(s25_rows) != len(wanted) or index.keys() != wanted:
        raise ValueError("Stage 25 evaluation_full_query.csv is incomplete or misaligned.")
    for r in routes:
        verify_accounting(index[(r["sha256"], "full_query")], r)
    return index


def run_batch(pool: ProcessPoolExecutor, jobs: list[dict], label: str) -> list[dict]:
    cached = sum(1 for j in jobs if Path(j["cache"]).is_file())
    print(f"[{label}] {len(jobs)} rollouts ({cached} cached)", flush=True)
    results = []
    step = max(1, min(24, len(jobs) // 10 or 1))
    for i, res in enumerate(pool.map(run_rollout, jobs, chunksize=1), 1):
        results.append(res)
        if i == 1 or i % step == 0 or i == len(jobs):
            print(f"[{label}] progress: {i}/{len(jobs)}", flush=True)
    return results


def verify_smoke_parity(parity_results: list[dict], archived_s24: dict, routes: list[dict]) -> list[dict]:
    """Assert bit-level / <1e-12 numerical agreement with Stage 24's rollout.py."""
    route_by_sha = {r["sha256"]: r for r in routes}
    parity_rows = []
    for new_row in parity_results:
        sha = new_row["route_sha256"]
        ref = archived_s24[(sha, "budget_greedy")]
        verify_accounting(new_row, route_by_sha[sha])
        diffs = {
            f"diff_cost_{t}": abs(float(new_row[f"cost_{t}"]) - float(ref[f"cost_{t}"]))
            for t in HORIZONS
        }
        int_checks = ("arrived_600", "arrived_900", "arrived_1800", "opportunities", "overrides", "switches")
        int_mismatches = {
            k: int(new_row[k]) - int(ref[k]) for k in int_checks if int(new_row[k]) != int(ref[k])
        }
        parity_rows.append(
            {
                "seed": new_row["seed"],
                "profile": new_row["profile"],
                "orientation": new_row["orientation"],
                **diffs,
                "int_mismatches": len(int_mismatches),
                "matched": int(max(diffs.values()) < 1e-11 and not int_mismatches),
            }
        )
        if max(diffs.values()) >= 1e-11 or int_mismatches:
            raise RuntimeError(
                f"Smoke parity check FAILED on seed {new_row['seed']}: "
                f"cost_diffs={diffs}, int_mismatches={int_mismatches}"
            )
    print(f"[Parity] ALL {len(parity_rows)} smoke budget_greedy routes matched Stage 24 exactly (<1e-11)!", flush=True)
    return parity_rows


def build_dual_site_table(
    cologne_summary: list[dict],
    cologne_ctrl: list[dict],
    frozen: dict,
    stage27_dir: Path,
) -> list[dict] | None:
    s27_ps_path = stage27_dir / "paired_summary.csv"
    s27_cs_path = stage27_dir / "controller_summary.csv"
    s27_wc_path = stage27_dir / "wallclock.json"
    if not (s27_ps_path.is_file() and s27_cs_path.is_file() and s27_wc_path.is_file()):
        return None

    with s27_ps_path.open(encoding="utf-8-sig", newline="") as f:
        s27_ps = {
            (r["candidate"], r["control"]): r
            for r in csv.DictReader(f)
            if r["profile"] == "all"
        }
    with s27_cs_path.open(encoding="utf-8-sig", newline="") as f:
        s27_cs = {r["arm"]: r for r in csv.DictReader(f) if r["profile"] == "all"}
    s27_wc = read_json(s27_wc_path)

    col_ps = {(r["candidate"], r["control"]): r for r in cologne_summary if r["profile"] == "all"}
    col_cs = {r["policy"]: r for r in cologne_ctrl if r["profile"] == "all"}

    ing_q_b = mean(b["methods"]["greedy"]["queries_total"] for b in s27_wc["batches"])
    ing_q_f = mean(b["methods"]["full"]["queries_total"] for b in s27_wc["batches"])
    ing_q_red = mean(b["query_reduction_pct"] for b in s27_wc["batches"])
    ing_w_red = mean(b["sim_wall_reduction_pct"] for b in s27_wc["batches"])

    pairs = [
        ("budget_greedy", "queue_gate", "retrain_budget_greedy", "queue_gate"),
        ("budget_greedy", "proposal", "retrain_budget_greedy", "proposal"),
        ("budget_greedy", "full_query", "retrain_budget_greedy", "retrain_full_query"),
        ("budget_greedy", "budget_even", "retrain_budget_greedy", "retrain_budget_even"),
        ("full_query", "queue_gate", "retrain_full_query", "queue_gate"),
        ("budget_even", "queue_gate", "retrain_budget_even", "queue_gate"),
    ]
    rows = []
    for c_cand, c_ctrl, i_cand, i_ctrl in pairs:
        if (c_cand, c_ctrl) not in col_ps or (i_cand, i_ctrl) not in s27_ps:
            continue
        cr = col_ps[(c_cand, c_ctrl)]
        ir = s27_ps[(i_cand, i_ctrl)]
        rows.append(
            {
                "comparison": f"{c_cand} vs {c_ctrl}",
                "cologne_n_routes": cr["routes"],
                "cologne_vehicles": 421,
                "cologne_query_red_pct": frozen["query_reduction_pct"],
                "cologne_wall_red_pct": frozen["sim_wall_reduction_pct"],
                "cologne_gain_1800": cr["mean_gain_1800"],
                "cologne_ci_low_95": cr["ci_low_95"],
                "cologne_ci_high_95": cr["ci_high_95"],
                "cologne_one_sided_low_95": cr["one_sided_low_95"],
                "cologne_cand_cost_1800": col_cs[c_cand]["mean_cost_1800"],
                "cologne_ctrl_cost_1800": col_cs[c_ctrl]["mean_cost_1800"],
                "ingolstadt_n_routes": int(ir["routes"]),
                "ingolstadt_vehicles": int(s27_wc["vehicles"]),
                "ingolstadt_queries_budget": ing_q_b,
                "ingolstadt_queries_full": ing_q_f,
                "ingolstadt_query_red_pct": ing_q_red,
                "ingolstadt_wall_red_pct": ing_w_red,
                "ingolstadt_gain_1800": float(ir["mean_gain_1800"]),
                "ingolstadt_ci_low_95": float(ir["ci_low_95"]),
                "ingolstadt_ci_high_95": float(ir["ci_high_95"]),
                "ingolstadt_one_sided_low_95": float(ir["one_sided_low_95"]),
                "ingolstadt_cand_cost_1800": float(s27_cs[i_cand]["mean_cost_1800"]),
                "ingolstadt_ctrl_cost_1800": float(s27_cs[i_ctrl]["mean_cost_1800"]),
            }
        )
    return rows


def write_reports(
    out: Path,
    routes: list[dict],
    new_results: list[dict],
    archived_index: dict,
    frozen: dict,
    smoke: bool,
    stage27_dir: Path,
    parity_rows: list[dict] | None = None,
) -> None:
    index = archived_index.copy()
    for row in new_results:
        index[(row["route_sha256"], row["policy"])] = row

    all_policies = (
        ("proposal", "queue_gate", "compact", "budget_even", "budget_greedy")
        if smoke
        else ("proposal", "queue_gate", "compact", "full_query", "budget_even", "budget_greedy")
    )
    for rt in routes:
        for pol in all_policies:
            if (rt["sha256"], pol) not in index:
                raise ValueError(f"Missing evaluation for seed={rt['seed']} policy={pol}")
            verify_accounting(index[(rt["sha256"], pol)], rt)

    # Controller summary
    ctrl_rows = []
    for pol in all_policies:
        for prof in ("all", *PROFILES):
            sub = [
                index[(rt["sha256"], pol)]
                for rt in routes
                if prof == "all" or rt["profile"] == prof
            ]
            ctrl_rows.append(
                {
                    "policy": pol,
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
                    "routes_with_overrides": sum(1 for r in sub if r["overrides"] > 0),
                    "zero_override_routes": sum(1 for r in sub if r["overrides"] == 0),
                    "mean_switches": mean(r["switches"] for r in sub),
                    "unfinished_runs": sum(1 for r in sub if r["unfinished"] > 0),
                    "collisions_runs": sum(1 for r in sub if r["collisions"] > 0),
                    "teleports_runs": sum(1 for r in sub if r["teleports"] > 0),
                }
            )

    comps = COMPARISONS_SMOKE if smoke else COMPARISONS_FORMAL
    reps = 200 if smoke else 10000

    paired_routes_all = []
    paired_summary_all = []
    orient_summary_all = []
    override_diag_all = []

    for cand, ctrl, is_primary in comps:
        rows = []
        for rt in routes:
            sha = rt["sha256"]
            mc = index[(sha, cand)]
            mb = index[(sha, ctrl)]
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
                    "flagged_pair": int(any(row[k] > 0 for row in (mc, mb) for k in FLAGS)),
                }
            )
        paired_routes_all.extend(rows)
        override_diag_all.extend(build_override_diagnostics(rows, cand, ctrl))

        for prof in ("all", *PROFILES):
            part = rows if prof == "all" else [r for r in rows if r["profile"] == prof]
            if not part:
                continue
            stat = summarize_paired_rows(part, reps=reps, seed=BOOTSTRAP_SEED)
            paired_summary_all.append(
                {
                    "profile": prof,
                    "primary": int(is_primary and prof == "all"),
                    "candidate": cand,
                    "control": ctrl,
                    **stat,
                }
            )

        inter = orientation_interaction_ci(rows, reps=reps, seed=BOOTSTRAP_SEED)
        for orient in (0, 1):
            opart = [r for r in rows if int(r["orientation"]) == orient]
            if not opart:
                continue
            ostat = summarize_paired_rows(opart, reps=reps, seed=BOOTSTRAP_SEED + 31 + orient)
            orient_summary_all.append(
                {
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
            )

    eval_all_rows = [
        {k: index[(rt["sha256"], pol)][k] for k in RUN_FIELDS}
        for rt in routes
        for pol in all_policies
    ]
    eval_new_rows = [{k: row[k] for k in RUN_FIELDS} for row in new_results]
    flags_new = [row for row in new_results if any(int(row[k]) > 0 for k in FLAGS)]
    worst_vs_even = sorted(
        [r for r in paired_routes_all if r["candidate"] == "budget_greedy" and r["control"] == "budget_even"],
        key=lambda r: r["gain_1800"],
    )[:15]
    dual_rows = None if smoke else build_dual_site_table(paired_summary_all, ctrl_rows, frozen, stage27_dir)

    with TemporaryDirectory(dir=out) as tmpdir:
        tp = Path(tmpdir)
        tables = {
            "controller_summary.csv": ctrl_rows,
            "evaluation_new.csv": eval_new_rows,
            "evaluation_all6.csv": eval_all_rows,
            "paired_routes.csv": paired_routes_all,
            "paired_summary.csv": paired_summary_all,
            "orientation_summary.csv": orient_summary_all,
            "override_diagnostics.csv": override_diag_all,
            "worst_routes_greedy_vs_even.csv": worst_vs_even,
        }
        if parity_rows:
            tables["smoke_parity_check.csv"] = parity_rows
        if dual_rows:
            tables["dual_site_symmetric_table.csv"] = dual_rows
        for name, rows in tables.items():
            write_csv(tp / name, rows)
        save_json(
            tp / "quality.json",
            {
                "smoke": smoke,
                "routes": len(routes),
                "new_rollouts": len(new_results),
                "flagged_new_rollouts": len(flags_new),
                "flags": flags_new,
                "cologne_training_stats": frozen["training_stats"],
                "cologne_query_reduction_pct": frozen["query_reduction_pct"],
                "cologne_sim_wall_reduction_pct": frozen["sim_wall_reduction_pct"],
            },
        )
        for name in (*tables, "quality.json"):
            if (tp / name).exists():
                (tp / name).replace(out / name)

    print("\n================ STAGE 28 COLOGNE SYMMETRIC SUMMARY ================", flush=True)
    for row in paired_summary_all:
        if row["profile"] == "all":
            tag = "[PRIMARY]" if row["primary"] else "         "
            print(
                f"{tag} {row['candidate']:15s} vs {row['control']:12s}: "
                f"{row['mean_gain_1800']:+7.3f} s/veh  95% CI [{row['ci_low_95']:+7.3f}, {row['ci_high_95']:+7.3f}]  "
                f"1-sided-95-lo={row['one_sided_low_95']:+7.3f}  W/L/T={row['wins']}/{row['losses']}/{row['ties']}",
                flush=True,
            )
    if dual_rows:
        print(f"\nGenerated dual_site_symmetric_table.csv (paired with {stage27_dir}).", flush=True)


def run_self_test(project: Path, stage24_dir: Path | None, stage25_dir: Path | None) -> None:
    frozen = read_json(FROZEN_PATH)
    assert frozen["format"] == "stage28_cologne_symmetric_models_v1"
    for name in ("budget_greedy", "budget_dp", "full_query", "budget_even"):
        w = frozen["models"][name]
        assert len(w) == 18 and all(math.isfinite(x) for x in w), f"Bad weights: {name}"
    traffic_py = project / "stage18" / "traffic.py"
    assert sha256_file(traffic_py) == frozen["traffic_sha256"], "stage18/traffic.py hash mismatch"

    s24 = (stage24_dir or project / "runs" / "stage24" / "reversal_confirm").resolve()
    s25 = (stage25_dir or project / "runs" / "stage25" / "full_query_check").resolve()
    if s24.is_dir():
        _, routes, idx24 = load_stage24_panel(s24, frozen, smoke=False)
        assert len(routes) == 216 and len(idx24) == 432
        s24_msg = "Stage 24 formal (216 routes) verified"
        if s25.is_dir():
            idx25 = load_stage25_panel(s25, frozen, routes)
            assert len(idx25) == 216
            s24_msg += " + Stage 25 formal (216 routes) verified"
    else:
        s24_msg = "Stage 24 dir not found yet (skipped archive check)"

    print(f"Stage 28 self-test PASSED ({s24_msg}).", flush=True)


def launch(args) -> None:
    project = args.project.resolve()
    if args.self_test:
        run_self_test(project, args.stage24_results, args.stage25_results)
        return

    frozen = read_json(FROZEN_PATH)
    stage18_dir = (project / "stage18").resolve()
    if sha256_file(stage18_dir / "traffic.py") != frozen["traffic_sha256"]:
        raise ValueError("Use the original stage18/traffic.py.")
    if str(stage18_dir) not in sys.path:
        sys.path.insert(0, str(stage18_dir))
    import traffic as s18_traffic  # type: ignore

    smoke = bool(args.smoke)
    s24_default = project / "runs" / "stage24" / ("reversal_confirm_smoke" if smoke else "reversal_confirm")
    stage24_dir = (args.stage24_results or s24_default).resolve()
    stage25_dir = (args.stage25_results or project / "runs" / "stage25" / "full_query_check").resolve()
    stage27_dir = (args.stage27_results or project / "runs" / "stage27" / "ingolstadt_load_regime").resolve()

    default_out = project / "runs" / "stage28" / ("cologne_symmetric_panel_smoke" if smoke else "cologne_symmetric_panel")
    out = (args.out or default_out).resolve()
    if out in (stage24_dir, stage25_dir) or stage24_dir in out.parents or stage25_dir in out.parents:
        raise ValueError("Choose an output directory separate from Stage 24/25 archives.")

    home, binary, version, binary_sha = locate_sumo(project, frozen, args.allow_different_sumo_sha)
    net = s18_traffic.locate(SimpleNamespace(project=project, site=SITE, net=args.net))
    net_sha = sha256_file(net)
    if net_sha != frozen["network_sha256"]:
        raise ValueError(f"Cologne network SHA256 mismatch: {net_sha} vs {frozen['network_sha256']}")

    study24, routes, archived_index = load_stage24_panel(stage24_dir, frozen, smoke=smoke)
    if binary_sha != study24["sumo_binary_sha256"] and not args.allow_different_sumo_sha:
        raise ValueError("SUMO binary SHA256 differs from Stage 24.")

    if not smoke:
        idx25 = load_stage25_panel(stage25_dir, frozen, routes)
        archived_index.update(idx25)

    study = {
        "stage": "stage28_cologne_symmetric_panel",
        "site": SITE,
        "smoke": smoke,
        "routes": len(routes),
        "new_arms": list(NEW_ARMS),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "sumo_version": version,
        "sumo_binary_sha256": binary_sha,
        "network_sha256": net_sha,
        "stage18_traffic_sha256": frozen["traffic_sha256"],
        "frozen_models_sha256": sha256_file(FROZEN_PATH),
        "stage24_inputs": {
            k: sha256_file(stage24_dir / k) for k in ("study.json", "routes.json", "evaluation.csv")
        },
        "stage25_inputs": None
        if smoke
        else {k: sha256_file(stage25_dir / k) for k in ("study.json", "evaluation_full_query.csv")},
        "source_sha256": {
            f.name: sha256_file(f) for f in sorted(ROOT.iterdir()) if f.suffix in (".py", ".json")
        },
    }

    print(f"Stage 28 ({'SMOKE' if smoke else 'FORMAL'}) -> {out}", flush=True)
    print(f"Routes: {len(routes)} (from {stage24_dir})", flush=True)

    policy_specs = {
        "budget_even": {"kind": "linear", "weights": frozen["models"]["budget_even"]},
        "proposal": {"kind": "proposal"},
        "queue_gate": {"kind": "queue_gate", "threshold": QUEUE_GATE_THRESHOLD},
    }

    with output_lock(out):
        freeze_study(out, study)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            parity_rows = None
            if smoke:
                parity_jobs = [
                    {
                        "site": SITE,
                        "split": "parity",
                        "policy": "budget_greedy",
                        "arm": "budget_greedy",
                        "train_batch": -1,
                        "policy_spec": {"kind": "linear", "weights": frozen["models"]["budget_greedy"]},
                        "route": rt,
                        "stage18_dir": str(stage18_dir),
                        "network": str(net),
                        "sumo_home": str(home),
                        "binary": str(binary),
                        "store_events": False,
                        "cache": str(out / "parity_cache" / str(rt["seed"]) / "budget_greedy.json"),
                    }
                    for rt in routes
                ]
                parity_res = run_batch(pool, parity_jobs, "Smoke-Parity vs Stage 24")
                parity_rows = verify_smoke_parity(parity_res, archived_index, routes)

            jobs = [
                {
                    "site": SITE,
                    "split": "eval",
                    "policy": pol,
                    "arm": pol,
                    "train_batch": -1,
                    "policy_spec": policy_specs[pol],
                    "route": rt,
                    "stage18_dir": str(stage18_dir),
                    "network": str(net),
                    "sumo_home": str(home),
                    "binary": str(binary),
                    "store_events": False,
                    "cache": str(out / "cache" / str(rt["seed"]) / f"{pol}.json"),
                }
                for rt in routes
                for pol in NEW_ARMS
            ]
            new_results = run_batch(pool, jobs, "Stage28-Cologne")
            write_reports(out, routes, new_results, archived_index, frozen, smoke, stage27_dir, parity_rows)

    print(f"Completed Stage 28 in {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--stage24-results", type=Path)
    parser.add_argument("--stage25-results", type=Path)
    parser.add_argument("--stage27-results", type=Path)
    parser.add_argument("--net", type=Path)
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
        parser.exit(1, f"Stage 28 error: {err}\n")


if __name__ == "__main__":
    main()
