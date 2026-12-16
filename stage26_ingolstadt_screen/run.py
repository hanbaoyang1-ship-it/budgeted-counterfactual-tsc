"""Screen the two locally trained Stage 18 policies on saved Ingolstadt routes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import importlib.util
import json
import math
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parent
FROZEN = ROOT / "frozen_local_models.json"
SITE = "ingolstadt1"
PROFILES = ("gradual", "late")
CANDIDATE = "budget_greedy"
FULL = "full_query"
POLICIES = (CANDIDATE, FULL)
CONTROLS = ("queue_gate", "compact", "proposal")
COMPARISONS = ((CANDIDATE, "queue_gate"), (CANDIDATE, FULL), (FULL, "queue_gate"),
               (CANDIDATE, "compact"), (CANDIDATE, "proposal"))
HORIZONS = (600, 900, 1800)
END = "cost_1800"
FLAGS = ("unfinished", "collisions", "teleports")


def typed(row):
    floats = {f"cost_{t}" for t in HORIZONS}
    ints = {f"arrived_{t}" for t in HORIZONS} | {"seed", "orientation", "vehicles", "opportunities", "overrides",
                                                 "switches", *FLAGS}
    return {k: float(v) if k in floats else int(v) if k in ints else v for k, v in row.items()}


def load_panel(previous, frozen, smoke, traffic):
    study = traffic.read(previous / "study.json")
    if (study["smoke"] != smoke or study["checkpoints"] != list(HORIZONS)
            or study["net_sha256"][SITE] != frozen["network_sha256"]
            or study["source_files"]["rollout.py"] != frozen["rollout_sha256"]
            or study["stage18_traffic_sha256"] != frozen["traffic_sha256"]):
        raise ValueError("Use the original Stage 22 data in the matching smoke/formal mode.")
    if not smoke and traffic.digest(previous / "study.json") != frozen["stage22_formal_study_sha256"]:
        raise ValueError("Use the original completed Stage 22 formal panel.")
    plan = {r["seed"]: (r["profile"], r["orientation"]) for r in study["plan"][SITE]}
    routes = [r for r in traffic.read(previous / "routes.json")[SITE] if r["profile"] in PROFILES]
    expected = 1 if smoke else 16
    if len(routes) != expected or len({r["sha256"] for r in routes}) != expected:
        raise ValueError("The Ingolstadt reversal panel is incomplete or has duplicate routes.")
    seeds = {r["seed"] for r in frozen["prior_routes"]}
    hashes = {r["sha256"] for r in frozen["prior_routes"]}
    for route in routes:
        seed = route["seed"]
        if seed in seeds or route["sha256"] in hashes or plan[seed] != (route["profile"], route["orient"]):
            raise ValueError(f"Route seed {seed} overlaps development or disagrees with the plan.")
        path = previous / "routes" / SITE / f"{route['profile']}_{seed}.rou.xml"
        if traffic.digest(path) != route["sha256"]:
            raise ValueError(f"Route XML changed: {path}")
        route["path"] = str(path)
    wanted = {(route["sha256"], policy) for route in routes for policy in CONTROLS}
    with (previous / "evaluation.csv").open(encoding="utf-8-sig", newline="") as stream:
        controls = [typed(row) for row in csv.DictReader(stream)
                    if row["site"] == SITE and (row["route_sha256"], row["policy"]) in wanted]
    index = {(row["route_sha256"], row["policy"]): row for row in controls}
    if len(controls) != len(wanted) or index.keys() != wanted:
        raise ValueError("The archived controls are missing or duplicated on the screening routes.")
    return study, routes, index


def make_jobs(routes, frozen, project, network, home, binary, out):
    for route in routes:
        for name in POLICIES:
            # Stage 18 chooses the proposal for a strictly positive score. The
            # shared rollout selects base above a threshold, including this tie.
            model = dict(intercept=0.0, center=[0.0] * 18, scale=[1.0] * 18,
                         coefficients=[-w for w in frozen["models"][name]])
            yield dict(site=SITE, policy=name, route=route, project=str(project), network=str(network),
                       sumo_home=str(home), binary=str(binary), model=model, feature_indices=list(range(18)),
                       prediction_threshold_seconds=math.nextafter(0.0, -math.inf),
                       cache=str(out / "cache" / str(route["seed"]) / f"{name}.json"))


def verify_result(row, route):
    fields = dict(site=SITE, seed=route["seed"], profile=route["profile"], orientation=route["orient"],
                  route_sha256=route["sha256"], vehicles=len(route["times"]))
    if any(row[key] != value for key, value in fields.items()):
        raise ValueError(f"Route or vehicle count mismatch at seed {route['seed']}.")
    costs = [row[f"cost_{t}"] for t in HORIZONS]
    arrived = [row[f"arrived_{t}"] for t in HORIZONS]
    if (not all(math.isfinite(c) for c in costs) or not 0 <= costs[0] <= costs[1] <= costs[2]
            or not 0 <= arrived[0] <= arrived[1] <= arrived[2] <= row["vehicles"]
            or row["unfinished"] != row["vehicles"] - arrived[2] or any(row[k] < 0 for k in FLAGS)):
        raise ValueError(f"Invalid SUMO accounting at seed {route['seed']}, {row['policy']}.")


def write_report(out, results, routes, controls, traffic, report, smoke):
    new = {(row["route_sha256"], row["policy"]): row for row in results}
    expected = {(route["sha256"], name) for route in routes for name in POLICIES}
    if len(new) != len(results) or new.keys() != expected:
        raise ValueError("Missing or duplicate local query model evaluations.")
    index = controls.copy()
    index.update(new)
    for route in routes:
        for name in (*POLICIES, *CONTROLS):
            verify_result(index[route["sha256"], name], route)

    pairs, summary = [], []
    for name, reference in COMPARISONS:
        rows = []
        for route in routes:
            sha = route["sha256"]
            model, baseline = index[sha, name], index[sha, reference]
            rows.append(dict(candidate=name, control=reference, seed=route["seed"], profile=route["profile"],
                             orientation=route["orient"], route_sha256=sha, candidate_cost_1800=model[END],
                             control_cost_1800=baseline[END], gain_1800=baseline[END] - model[END],
                             arrival_change_1800=model["arrived_1800"] - baseline["arrived_1800"],
                             flagged_pair=int(any(row[k] for row in (model, baseline) for k in FLAGS))))
        pairs.extend(rows)
        for profile in ("all", *PROFILES):
            part = rows if profile == "all" else [r for r in rows if r["profile"] == profile]
            if not part:
                continue
            gains = [row["gain_1800"] for row in part]
            low, high = report.paired_interval(part)
            wins = sum(x > report.GAIN_TOLERANCE for x in gains)
            losses = sum(x < -report.GAIN_TOLERANCE for x in gains)
            summary.append(dict(profile=profile, candidate=name, control=reference,
                                primary=int(profile == "all" and name == CANDIDATE and reference == "queue_gate"),
                                routes=len(part), mean_candidate_cost_1800=mean(r["candidate_cost_1800"] for r in part),
                                mean_control_cost_1800=mean(r["control_cost_1800"] for r in part),
                                mean_gain_1800=mean(gains), median_gain_1800=median(gains),
                                paired_ci_low=low, paired_ci_high=high, worst_gain_1800=min(gains),
                                wins=wins, losses=losses, ties=len(part)-wins-losses,
                                flagged_pairs=sum(r["flagged_pair"] for r in part)))
    flags = [row for row in results if any(row[k] for k in FLAGS)]
    with TemporaryDirectory(dir=out) as temp:
        path = Path(temp)
        files = {"evaluation_new.csv": [{k: r[k] for k in report.RUN_FIELDS} for r in results],
                 "paired_routes.csv": pairs, "paired_summary.csv": summary}
        for name, rows in files.items():
            traffic.table(path / name, rows)
        traffic.save(path / "quality.json", dict(smoke=smoke, routes=len(routes), new_rollouts=len(results),
                                                 flagged_rollouts=len(flags), flags=flags))
        for name in (*files, "quality.json"):
            (path / name).replace(out / name)
    for row in summary:
        if row["profile"] == "all":
            low, high = row["paired_ci_low"], row["paired_ci_high"]
            ci = f" [{low:+.3f}, {high:+.3f}]" if low is not None else ""
            print(f"{row['candidate']} vs {row['control']}: {row['mean_gain_1800']:+.3f} s/vehicle{ci}", flush=True)


def launch(args):
    project = args.project.resolve()
    kind = "closed_loop_smoke" if args.smoke else "closed_loop"
    previous = (args.stage22_results or project / "runs/stage22" / kind).resolve()
    out = (args.out or project / "runs/stage26" / ("ingolstadt_screen_smoke" if args.smoke else "ingolstadt_screen")).resolve()
    if out == previous or previous in out.parents:
        raise ValueError("Choose a Stage 26 output separate from the archived Stage 22 study.")
    stage24 = (args.stage24_code or project / "stage24_reversal_confirm").resolve()
    frozen = json.loads(FROZEN.read_bytes())
    if frozen["format"] != "stage26_ingolstadt_models_v1" or any(
            len(frozen["models"][p]) != 18 or not all(math.isfinite(x) for x in frozen["models"][p]) for p in POLICIES):
        raise ValueError("Invalid local frozen models.")

    sys.path[0:0] = [str(project / "stage18"), str(stage24)]
    import traffic

    if traffic.digest(traffic.__file__) != frozen["traffic_sha256"]:
        raise ValueError("Use the Stage 18 traffic.py from the original paired study.")
    for name, expected in frozen["stage24_source_files"].items():
        if traffic.digest(stage24 / name) != expected:
            raise ValueError(f"Use the original Stage 24 {name}.")
    spec = importlib.util.spec_from_file_location("stage24_shared_runner", stage24 / "run.py")
    shared = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shared)
    import reversal_report as report
    from rollout import run_job

    study22, routes, controls = load_panel(previous, frozen, args.smoke, traffic)
    home, binary, version = shared.sumo_runtime(project)
    binary_hash = traffic.digest(binary)
    if binary_hash != study22["sumo_binary_sha256"]:
        raise ValueError("Use the identical SUMO binary that produced these Stage 22 controls.")
    network = traffic.locate(SimpleNamespace(project=project, site=SITE, net=args.net))
    if traffic.digest(network) != frozen["network_sha256"]:
        raise ValueError("Use the original Ingolstadt network.")
    study = dict(site=SITE, smoke=args.smoke, routes=len(routes), sumo_version=version, sumo_sha256=binary_hash,
                 frozen_sha256=traffic.digest(FROZEN), source_sha256=traffic.digest(__file__),
                 primary=dict(candidate=CANDIDATE, control="queue_gate", metric=END),
                 stage22_inputs={name: traffic.digest(previous / name)
                                 for name in ("study.json", "routes.json", "evaluation.csv")})
    with shared.output_lock(out):
        shared.freeze_study(out, study, traffic)
        jobs = list(make_jobs(routes, frozen, project, network, home, binary, out))
        print(f"Ingolstadt: {len(routes)} paired routes, {len(jobs)} local-query rollouts, "
              f"{sum(Path(job['cache']).is_file() for job in jobs)} cached.", flush=True)
        results = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i, result in enumerate(pool.map(run_job, jobs, chunksize=1), 1):
                results.append(result)
                if i == 1 or i % 8 == 0 or i == len(jobs):
                    print(f"Local query rollouts: {i}/{len(jobs)}", flush=True)
        write_report(out, results, routes, controls, traffic, report, args.smoke)
    print(f"Completed Stage 26 in {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--stage24-code", type=Path)
    parser.add_argument("--stage22-results", type=Path)
    parser.add_argument("--net", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Choose a positive number of workers.")
    try:
        launch(args)
    except (OSError, ValueError, KeyError, ImportError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Stage 26 error: {error}\n")


if __name__ == "__main__":
    main()
