"""1800-second SUMO rollout and parameterized demand generator for Stage 27.

Reuses stage18/traffic.py's exact network parser and Controller (demand proposal,
5 s steps, 3 s yellow + 2 s all-red, 5-60 s hard green bounds, +/-15 s band)
without modifying any Stage 18 files.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import xml.etree.ElementTree as ET


HORIZON = 1800
CHECKPOINTS = (600, 900, 1800)
QUEUE_GATE_THRESHOLD = -0.10


def save_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True),
        encoding="utf-8",
    )
    tmp.replace(path)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dot(w: list[float], x: list[float]) -> float:
    if len(w) != len(x):
        raise ValueError(f"Model dimension mismatch: {len(w)} vs {len(x)}")
    return sum(a * b for a, b in zip(w, x))


def generate_demand(
    geo: dict,
    profile: str,
    seed: int,
    orient: int,
    dest: Path,
    n_vehicles: int,
) -> dict:
    """Generate SUMO route XML with the exact Stage 18 generator generalized to n_vehicles."""
    if n_vehicles < 1:
        raise ValueError("n_vehicles must be positive")
    r = random.Random(seed)
    rows = []
    for j in range(n_vehicles):
        t = r.randrange(600)
        if profile == "pulse" and r.random() < 0.30:
            t = r.randrange(250, 350)
        ratio = {
            "steady": 0.5,
            "bias": 0.75,
            "mid": 0.8 if t < 300 else 0.2,
            "late": 0.8 if t < 450 else 0.2,
            "gradual": 0.8 - 0.6 * max(0.0, min(1.0, (t - 180) / 240)),
            "pulse": 0.5,
        }[profile]
        axis = orient if r.random() < ratio else 1 - orient
        src, dst = r.choice(geo["routes"][axis])
        rows.append((t, j, src, dst))
    rows.sort()
    xml = ET.Element("routes")
    ET.SubElement(xml, "vType", id="car18", vClass="passenger", sigma="0.5")
    for t, j, src, dst in rows:
        v = ET.SubElement(
            xml,
            "vehicle",
            id=f"v{j}",
            type="car18",
            depart=str(t),
            departLane="best",
            departSpeed="max",
        )
        ET.SubElement(v, "route", edges=f"{src} {dst}")
    raw = ET.tostring(xml, encoding="utf-8", xml_declaration=True)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.read_bytes() != raw:
        raise ValueError(f"Route file changed unexpectedly: {dest}")
    if not dest.exists():
        tmp = dest.with_name(f"{dest.name}.tmp.{os.getpid()}")
        tmp.write_bytes(raw)
        tmp.replace(dest)
    return {
        "profile": profile,
        "seed": int(seed),
        "orient": int(orient),
        "vehicles": int(n_vehicles),
        "path": str(dest),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "times": [x[0] for x in rows],
    }


def choose_policy_action(
    policy_spec: dict,
    base: bool,
    offer: bool,
    x: list[float],
    event_idx: int,
) -> tuple[bool, int, int]:
    """Return (chosen_action, taken_flag, override_flag).

    Conventions matching Stage 18 traffic.py & Stage 20-26 rollout.py:
    - proposal: always choose offer (override=0).
    - base: always choose base (override=1).
    - queue_gate: override proposal with base iff directed queue gap x[10] < -0.10.
    - linear (Stage 18 weights w): choose offer iff dot(w, x) > 0, else override with base.
    - cut (Stage 18 prefix replay): take = (event_idx < cut); action = offer if (take != reverse) else base.
    """
    kind = policy_spec["kind"]
    if kind == "proposal":
        return offer, 1, 0
    if kind == "base":
        return base, 0, 1
    if kind == "queue_gate":
        thr = float(policy_spec.get("threshold", QUEUE_GATE_THRESHOLD))
        override = int(x[10] < thr)
        action = base if override else offer
        return action, int(not override), override
    if kind == "linear":
        take = dot(policy_spec["weights"], x) > 0.0
        action = offer if take else base
        return action, int(take), int(not take)
    if kind == "cut":
        rev = bool(policy_spec.get("reverse", False))
        take = event_idx < int(policy_spec["cut"])
        action = offer if (take != rev) else base
        return action, int(take), int(action != offer)
    raise ValueError(f"Unknown policy kind: {kind}")


def verify_accounting(row: dict, route: dict) -> None:
    n_veh = int(route["vehicles"])
    if row["route_sha256"] != route["sha256"] or int(row["vehicles"]) != n_veh:
        raise ValueError(f"Route/vehicle mismatch at seed {route['seed']}")
    costs = [float(row[f"cost_{t}"]) for t in CHECKPOINTS]
    arrived = [int(row[f"arrived_{t}"]) for t in CHECKPOINTS]
    if (
        not all(math.isfinite(c) for c in costs)
        or not (0.0 <= costs[0] <= costs[1] <= costs[2] + 1e-12)
        or not (0 <= arrived[0] <= arrived[1] <= arrived[2] <= n_veh)
        or int(row["unfinished"]) != n_veh - arrived[2]
        or int(row["collisions"]) < 0
        or int(row["teleports"]) < 0
    ):
        raise ValueError(
            f"Invalid SUMO accounting at seed={route['seed']} policy={row.get('policy')}"
        )


def run_rollout(job: dict) -> dict:
    """Execute one 1800-second SUMO episode with verified atomic cache reuse."""
    cache_path = Path(job["cache"])
    route = job["route"]
    store_events = bool(job.get("store_events", False))
    if cache_path.is_file():
        cached = read_json(cache_path)
        if (
            cached.get("route_sha256") == route["sha256"]
            and cached.get("policy") == job["policy"]
            and cached.get("vehicles") == route["vehicles"]
            and cached.get("horizon") == HORIZON
            and (not store_events or ("events" in cached and "at" in cached))
        ):
            verify_accounting(cached, route)
            return cached

    stage18_dir = str(job["stage18_dir"])
    if stage18_dir not in sys.path:
        sys.path.insert(0, stage18_dir)
    import traffic  # type: ignore

    sumo_home = Path(job["sumo_home"])
    tools_dir = str(sumo_home / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import traci  # type: ignore

    geo = traffic.network(job["network"])
    ctrl = traffic.Controller(geo, "demand")
    n_veh = int(route["vehicles"])
    times = route["times"]
    policy_spec = job["policy_spec"]

    cmd = [
        str(job["binary"]),
        "-n",
        str(job["network"]),
        "-r",
        str(route["path"]),
        "--step-length",
        "1",
        "--seed",
        str(route["seed"]),
        "--no-step-log",
        "true",
        "--duration-log.disable",
        "true",
        "--time-to-teleport",
        "-1",
        "--xml-validation",
        "never",
        "--collision.action",
        "warn",
    ]

    events: list[list[float]] = []
    at: list[int] = []
    taken = 0
    overrides = 0
    opportunities = 0
    scheduled = 0
    arrived = 0
    tele = 0
    coll = 0
    area = 0.0
    cost_cp: dict[int, float] = {}
    arr_cp: dict[int, int] = {}
    now = 0

    start = time.perf_counter()
    traci.start(cmd, numRetries=30, verbose=False)
    try:
        for t in range(0, HORIZON, 5):
            base, offer, x = ctrl.choose(traci, t)
            action = base
            if x is not None:
                action, tk, ov = choose_policy_action(policy_spec, base, offer, x, opportunities)
                opportunities += 1
                taken += tk
                overrides += ov
                if store_events:
                    events.append(x)
                    at.append(t)
            for duration, state in ctrl.colors(action):
                traci.trafficlight.setRedYellowGreenState(ctrl.g["tls"], state)
                for _ in range(duration):
                    traci.simulationStep()
                    now = int(traci.simulation.getTime())
                    while scheduled < n_veh and times[scheduled] < now:
                        scheduled += 1
                    arrived += int(traci.simulation.getArrivedNumber())
                    tele += int(traci.simulation.getStartingTeleportNumber())
                    coll += int(traci.simulation.getCollidingVehiclesNumber())
                    if arrived > scheduled:
                        raise ValueError(
                            f"Vehicle accounting failed at t={now}: arrived={arrived} > scheduled={scheduled}"
                        )
                    area += scheduled - arrived
                    if now in CHECKPOINTS:
                        cost_cp[now] = area / n_veh
                        arr_cp[now] = arrived
        if now != HORIZON or scheduled != n_veh:
            raise ValueError(
                f"Unexpected simulation end: now={now}, scheduled={scheduled}, expected={n_veh}"
            )
    finally:
        traci.close()

    wall = time.perf_counter() - start
    row = {
        "site": job["site"],
        "split": job.get("split", "eval"),
        "policy": job["policy"],
        "arm": job.get("arm", job["policy"]),
        "train_batch": int(job.get("train_batch", -1)),
        "seed": int(route["seed"]),
        "profile": route["profile"],
        "orientation": int(route["orient"]),
        "route_sha256": route["sha256"],
        "vehicles": n_veh,
        "horizon": HORIZON,
        "cost_600": cost_cp[600],
        "arrived_600": arr_cp[600],
        "cost_900": cost_cp[900],
        "arrived_900": arr_cp[900],
        "cost_1800": cost_cp[1800],
        "arrived_1800": arr_cp[1800],
        "unfinished": n_veh - arr_cp[1800],
        "collisions": coll,
        "teleports": tele,
        "opportunities": opportunities,
        "overrides": overrides,
        "taken": taken,
        "switches": int(ctrl.changed),
        "wall": wall,
    }
    if store_events:
        row["events"] = events
        row["at"] = at
    verify_accounting(row, route)
    save_json(cache_path, row)
    return row
