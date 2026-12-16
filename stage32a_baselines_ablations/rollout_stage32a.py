"""1800-second SUMO rollout runner for Stage 32A (External Classical Baselines + Ablations).

Supports:
  - Stage 18 two-controller gate policies: proposal, base, queue_gate, linear, agree
  - External classical traffic controllers sharing identical 5 s step, 5-60 s hard green
    bounds, and 3 s yellow + 2 s all-red clearance:
      * fixed_time: native SUMO tlLogic durations rounded to 5 s grid
      * actuated_gap: classic vehicle-actuated gap-out (density threshold 0.025)
      * max_pressure_cyclic: Varaiya MaxPressure under identical cyclic phase order
      * max_pressure_acyclic: Varaiya MaxPressure with unconstrained green-phase selection
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
from statistics import mean
import sys
import time
import xml.etree.ElementTree as ET


HORIZON = 1800
CHECKPOINTS = (600, 900, 1800)
QUEUE_GATE_THRESHOLD = -0.10
ACTUATED_GAP_DENSITY_THRESHOLD = 0.025

EXTERNAL_KINDS = {"fixed_time", "actuated_gap", "max_pressure_cyclic", "max_pressure_acyclic"}

_STAGE18_TRAFFIC_CACHE: dict[str, object] = {}


def save_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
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


def load_stage18_traffic(stage18_dir: str | Path, expected_sha256: str | None = None):
    """Safely load stage18/traffic.py without colliding with stage32a_baselines_ablations/run.py."""
    s18 = str(Path(stage18_dir).resolve())
    if s18 in _STAGE18_TRAFFIC_CACHE:
        return _STAGE18_TRAFFIC_CACHE[s18]

    traffic_py = Path(s18) / "traffic.py"
    run_py = Path(s18) / "run.py"
    if not traffic_py.is_file() or not run_py.is_file():
        raise FileNotFoundError(f"Missing stage18/traffic.py or stage18/run.py in {s18}")
    if expected_sha256 is not None:
        actual = sha256_file(traffic_py)
        if actual != expected_sha256:
            raise ValueError(
                f"stage18/traffic.py SHA256 mismatch: got {actual}, expected {expected_sha256}"
            )

    prev_run = sys.modules.get("run")
    spec_r = importlib.util.spec_from_file_location("stage18_run_internal", run_py)
    assert spec_r and spec_r.loader
    mod_r = importlib.util.module_from_spec(spec_r)
    spec_r.loader.exec_module(mod_r)

    sys.modules["run"] = mod_r
    try:
        spec_t = importlib.util.spec_from_file_location("stage18_traffic_mod", traffic_py)
        assert spec_t and spec_t.loader
        mod_t = importlib.util.module_from_spec(spec_t)
        sys.modules["stage18_traffic_mod"] = mod_t
        spec_t.loader.exec_module(mod_t)
    finally:
        if prev_run is None:
            sys.modules.pop("run", None)
        else:
            sys.modules["run"] = prev_run

    _STAGE18_TRAFFIC_CACHE[s18] = mod_t
    return mod_t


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
        tmp = dest.with_name(f"{dest.name}.tmp.{os.getpid()}.{time.time_ns()}")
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
) -> tuple[bool, int, int]:
    """Return (chosen_action, taken_flag, override_flag) for Stage 18 two-controller gate policies."""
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
    if kind == "agree":
        take = (dot(policy_spec["left"], x) > 0.0) and (dot(policy_spec["right"], x) > 0.0)
        action = offer if take else base
        return action, int(take), int(not take)
    raise ValueError(f"Unknown gate policy kind: {kind}")


class ExternalTrafficController:
    """Classical traffic signal controllers sharing Stage 18's exact 5 s step,
    5-60 s hard green bounds, and 3 s yellow + 2 s all-red clearance transitions.
    """

    def __init__(self, geo: dict, kind: str):
        if kind not in EXTERNAL_KINDS:
            raise ValueError(f"Unknown external baseline kind: {kind}")
        self.g = geo
        self.kind = kind
        self.n_phases = len(geo["phases"])
        self.phase = 0
        self.age = 0
        self.changed = 0
        self.green_durs = [
            max(5, min(60, 5 * int(round(float(dur) / 5.0))))
            for _, dur in geo["phases"]
        ]

    def select_target_phase(self, conn) -> int:
        p = self.phase
        n = self.n_phases
        nxt = (p + 1) % n

        if self.kind == "fixed_time":
            return p if self.age < self.green_durs[p] else nxt

        # Hard min green (5 s): age == 0 means the current phase hasn't served its first 5 s yet.
        if self.age < 5:
            return p

        groups = self.g["served"]
        info = self.g["info"]

        if self.kind == "actuated_gap":
            d = {
                l: min(1.0, float(conn.lane.getLastStepVehicleNumber(l)) / float(v[1]))
                for l, v in info.items()
            }
            ds = [mean(d[l] for l in lanes) for lanes in groups]
            alt_d = max(ds[i] for i in range(n) if i != p)
            if self.age >= 60:
                return nxt if alt_d > 0.0 else p
            if ds[p] >= ACTUATED_GAP_DENSITY_THRESHOLD:
                return p
            return nxt if alt_d > 0.0 else p

        # MaxPressure (cyclic or acyclic): isolated intersection downstream queue = 0,
        # so phase pressure = sum of halting vehicles on served incoming lanes,
        # tie-broken by total vehicles on served incoming lanes.
        veh = {l: float(conn.lane.getLastStepVehicleNumber(l)) for l in info}
        halt = {l: float(conn.lane.getLastStepHaltingNumber(l)) for l in info}
        press = [sum(halt[l] for l in lanes) for lanes in groups]
        vol = [sum(veh[l] for l in lanes) for lanes in groups]

        if self.kind == "max_pressure_cyclic":
            alt_p = max(press[i] for i in range(n) if i != p)
            alt_v = max(vol[i] for i in range(n) if i != p)
            if self.age >= 60:
                return nxt if alt_v > 0.0 else p
            if alt_p > press[p] or (press[p] == 0.0 and vol[p] == 0.0 and alt_v > 0.0):
                return nxt
            return p

        if self.kind == "max_pressure_acyclic":
            best_other = max(
                (i for i in range(n) if i != p),
                key=lambda i: (press[i], vol[i], -i),
            )
            if self.age >= 60:
                return best_other if vol[best_other] > 0.0 else p
            if press[best_other] > press[p] or (
                press[p] == 0.0 and vol[p] == 0.0 and vol[best_other] > 0.0
            ):
                return best_other
            return p

        raise ValueError(f"Unhandled external controller kind: {self.kind}")

    def step_colors(self, conn) -> list[tuple[int, str]]:
        target = self.select_target_phase(conn)
        state = self.g["phases"][self.phase][0]
        if target != self.phase:
            yellow = "".join("y" if c in "Gg" else "r" for c in state)
            all_red = "r" * len(state)
            self.phase = target
            self.age = 0
            self.changed += 1
            return [(3, yellow), (2, all_red)]
        self.age += 5
        return [(5, state)]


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
    """Execute one 1800-second SUMO episode (gate or external baseline) with atomic cache."""
    cache_path = Path(job["cache"])
    route = job["route"]

    if cache_path.is_file():
        cached = read_json(cache_path)
        if (
            cached.get("site") == job["site"]
            and cached.get("route_sha256") == route["sha256"]
            and cached.get("arm") == job["arm"]
            and cached.get("policy") == job["policy"]
            and int(cached.get("vehicles", -1)) == int(route["vehicles"])
            and int(cached.get("horizon", -1)) == HORIZON
            and int(cached.get("train_batch", -99)) == int(job.get("train_batch", -1))
        ):
            verify_accounting(cached, route)
            return cached

    traffic = load_stage18_traffic(job["stage18_dir"])

    tools_dir = str(Path(job["sumo_home"]) / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import traci  # type: ignore

    geo = traffic.network(job["network"])
    n_veh = int(route["vehicles"])
    times = route["times"]
    policy_spec = job["policy_spec"]
    is_external = policy_spec["kind"] in EXTERNAL_KINDS

    if is_external:
        ext_ctrl = ExternalTrafficController(geo, policy_spec["kind"])
        s18_ctrl = None
    else:
        ext_ctrl = None
        s18_ctrl = traffic.Controller(geo, "demand")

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
            if is_external:
                assert ext_ctrl is not None
                segments = ext_ctrl.step_colors(traci)
                tls_id = ext_ctrl.g["tls"]
            else:
                assert s18_ctrl is not None
                base, offer, x = s18_ctrl.choose(traci, t)
                action = base
                if x is not None:
                    action, tk, ov = choose_policy_action(policy_spec, base, offer, x)
                    opportunities += 1
                    taken += tk
                    overrides += ov
                segments = s18_ctrl.colors(action)
                tls_id = s18_ctrl.g["tls"]

            for duration, state in segments:
                traci.trafficlight.setRedYellowGreenState(tls_id, state)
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
    switches = int(ext_ctrl.changed) if is_external and ext_ctrl is not None else int(s18_ctrl.changed)
    row = {
        "site": job["site"],
        "category": job["category"],
        "arm": job["arm"],
        "policy": job["policy"],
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
        "switches": switches,
        "wall": wall,
        "from_archive": 0,
    }
    verify_accounting(row, route)
    save_json(cache_path, row)
    return row
