"""1800-second SUMO rollout runner with deterministic CRN Gaussian sensor noise.

Safely loads stage18/traffic.py without colliding with this package's run.py even
under ProcessPoolExecutor (fork or spawn). Supports:
  - Clean 1800 s closed-loop rollouts (sigma_bps == 0, bit-for-bit identical to Stage 29)
  - Paired Common-Random-Numbers (CRN) Gaussian sensor noise on normalized lane density &
    halting queue (sigma_bps > 0, physically clamped so 0 <= q_noisy <= d_noisy <= 1.0)
"""

from __future__ import annotations

import hashlib
import importlib.util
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
    """Safely load stage18/traffic.py without colliding with stage31_sensor_noise/run.py."""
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
    """Return (chosen_action, taken_flag, override_flag)."""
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


class _NoisyLaneProxy:
    """Deterministic Common-Random-Numbers Gaussian sensor noise on lane density & halting queue."""

    def __init__(self, real_lane, lane_info: dict, route_seed: int, sigma_bps: int):
        self._real_lane = real_lane
        self._info = lane_info
        self._route_seed = int(route_seed)
        self._sigma_bps = int(sigma_bps)
        self._sigma = float(sigma_bps) / 10000.0
        self._t = 0
        self._cache: dict[str, tuple[float, float]] = {}

    def set_time(self, t: int) -> None:
        self._t = int(t)
        self._cache.clear()

    def _noise_pair(self, lane_id: str) -> tuple[float, float]:
        key = f"s31|{self._route_seed}|{self._sigma_bps}|{self._t}|{lane_id}".encode("utf-8")
        seed_int = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")
        rng = random.Random(seed_int)
        return rng.gauss(0.0, self._sigma), rng.gauss(0.0, self._sigma)

    def _perturbed(self, lane_id: str) -> tuple[float, float]:
        if lane_id in self._cache:
            return self._cache[lane_id]
        cap = float(self._info[lane_id][1])
        raw_v = float(self._real_lane.getLastStepVehicleNumber(lane_id))
        raw_h = float(self._real_lane.getLastStepHaltingNumber(lane_id))
        d_true = min(1.0, raw_v / cap)
        q_true = min(1.0, raw_h / cap)
        eps_d, eps_q = self._noise_pair(lane_id)
        d_noisy = min(1.0, max(0.0, d_true + eps_d))
        # Physical consistency: observed halting count cannot exceed observed total count
        q_noisy = min(d_noisy, max(0.0, q_true + eps_q))
        pair = (d_noisy * cap, q_noisy * cap)
        self._cache[lane_id] = pair
        return pair

    def getLastStepVehicleNumber(self, lane_id: str) -> float:
        return self._perturbed(lane_id)[0]

    def getLastStepHaltingNumber(self, lane_id: str) -> float:
        return self._perturbed(lane_id)[1]


class NoisyConnProxy:
    """Thin TraCI proxy passed ONLY to Controller.choose() when sigma_bps > 0."""

    def __init__(self, real_traci, lane_info: dict, route_seed: int, sigma_bps: int):
        self.lane = _NoisyLaneProxy(real_traci.lane, lane_info, route_seed, sigma_bps)

    def set_time(self, t: int) -> None:
        self.lane.set_time(t)


def run_rollout(job: dict) -> dict:
    """Execute one 1800-second SUMO episode (clean or noisy) with verified atomic cache reuse."""
    cache_path = Path(job["cache"])
    route = job["route"]
    sigma_bps = int(job.get("sigma_bps", 0))
    if sigma_bps < 0:
        raise ValueError(f"sigma_bps must be >= 0, got {sigma_bps}")

    if cache_path.is_file():
        cached = read_json(cache_path)
        if (
            cached.get("site") == job["site"]
            and cached.get("route_sha256") == route["sha256"]
            and cached.get("arm") == job["arm"]
            and cached.get("policy") == job["policy"]
            and int(cached.get("vehicles", -1)) == int(route["vehicles"])
            and int(cached.get("horizon", -1)) == HORIZON
            and int(cached.get("sigma_bps", -1)) == sigma_bps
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

    proxy = NoisyConnProxy(traci, geo["info"], int(route["seed"]), sigma_bps) if sigma_bps > 0 else None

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
            if proxy is not None:
                proxy.set_time(t)
                conn_for_ctrl = proxy
            else:
                conn_for_ctrl = traci
            base, offer, x = ctrl.choose(conn_for_ctrl, t)
            action = base
            if x is not None:
                action, tk, ov = choose_policy_action(policy_spec, base, offer, x)
                opportunities += 1
                taken += tk
                overrides += ov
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
        "arm": job["arm"],
        "policy": job["policy"],
        "train_batch": int(job.get("train_batch", -1)),
        "sigma_bps": sigma_bps,
        "sigma": sigma_bps / 10000.0,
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
        "from_archive": 0,
    }
    verify_accounting(row, route)
    save_json(cache_path, row)
    return row
