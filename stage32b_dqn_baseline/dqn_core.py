"""Self-contained Double-DQN agent, replay buffer, and 1800-second SUMO interface for Stage 32B.

Uses the exact Stage 18 two-controller disagreement interface (18-dim feature vector x,
binary action 0=base / 1=proposal, 5 s step, 3 s yellow + 2 s all-red, 5-60 s hard green).
Step rewards accumulate exact per-vehicle delay between consecutive disagreements so that
maximizing undiscounted return is mathematically aligned with minimizing full-horizon J_1800.
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


HORIZON = 1800
CHECKPOINTS = (600, 900, 1800)
INPUT_DIM = 18
HIDDEN_DIM = 64
OUTPUT_DIM = 2
REWARD_SCALE = 10.0  # scales step delta_cost (~5-40 s/veh) to O(1) for SmoothL1Loss
GAMMA = 0.99
LR = 1e-3
BATCH_SIZE = 64
WARMUP_TRANSITIONS = 128
REPLAY_CAPACITY = 20000
TARGET_SYNC_STEPS = 100
UPDATES_PER_TRANSITION = 2
MAX_GRAD_NORM = 5.0
EPS_START = 1.0
EPS_END = 0.05
CKPT_EVERY_EPISODES = 25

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


def torch_save_atomic(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    torch.save(obj, tmp)
    tmp.replace(path)


def torch_load_safe(path: Path, weights_only: bool = True):
    sig = inspect.signature(torch.load)
    if "weights_only" in sig.parameters:
        return torch.load(path, map_location="cpu", weights_only=weights_only)
    return torch.load(path, map_location="cpu")


def load_stage18_traffic(stage18_dir: str | Path, expected_sha256: str | None = None):
    """Safely load stage18/traffic.py without colliding with stage32b_dqn_baseline/run.py."""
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


class QNetwork(nn.Module):
    """Standard 2-hidden-layer 64-wide MLP matching Stage 1-14 architecture (5,506 params)."""

    def __init__(self, in_dim: int = INPUT_DIM, hidden: int = HIDDEN_DIM, out_dim: int = OUTPUT_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class ReplayBuffer:
    """Fixed-capacity NumPy ring buffer with clean .npz persistence for crash-safe resume."""

    def __init__(self, capacity: int = REPLAY_CAPACITY, obs_dim: int = INPUT_DIM):
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.s = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.a = np.zeros(self.capacity, dtype=np.int64)
        self.r = np.zeros(self.capacity, dtype=np.float32)
        self.ns = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.done = np.zeros(self.capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, s: list[float], a: int, r: float, ns: list[float], done: bool) -> None:
        idx = self.ptr
        self.s[idx] = s
        self.a[idx] = int(a)
        self.r[idx] = float(r)
        self.ns[idx] = ns
        self.done[idx] = 1.0 if done else 0.0
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, np_rng: np.random.Generator) -> dict[str, np.ndarray]:
        idx = np_rng.integers(0, self.size, size=batch_size)
        return {
            "s": self.s[idx],
            "a": self.a[idx],
            "r": self.r[idx],
            "ns": self.ns[idx],
            "done": self.done[idx],
        }

    def save_npz(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{time.time_ns()}.npz")
        n = self.size
        np.savez_compressed(
            tmp,
            s=self.s[:n],
            a=self.a[:n],
            r=self.r[:n],
            ns=self.ns[:n],
            done=self.done[:n],
            meta=np.array([self.capacity, self.obs_dim, self.ptr, self.size], dtype=np.int64),
        )
        tmp.replace(path)

    @classmethod
    def load_npz(cls, path: Path) -> "ReplayBuffer":
        data = np.load(path)
        cap, dim, ptr, size = [int(v) for v in data["meta"]]
        buf = cls(capacity=cap, obs_dim=dim)
        buf.s[:size] = data["s"]
        buf.a[:size] = data["a"]
        buf.r[:size] = data["r"]
        buf.ns[:size] = data["ns"]
        buf.done[:size] = data["done"]
        buf.ptr = ptr
        buf.size = size
        return buf


class DoubleDQNAgent:
    """CPU-friendly Double-DQN agent with deterministic seeding & atomic resume checkpoints."""

    def __init__(self, seed: int, lr: float = LR, gamma: float = GAMMA):
        torch.set_num_threads(1)
        self.seed = int(seed)
        self.gamma = float(gamma)
        torch.manual_seed(self.seed)
        self.py_rng = random.Random(self.seed + 101)
        self.np_rng = np.random.default_rng(self.seed + 202)
        self.online = QNetwork()
        self.target = QNetwork()
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.buffer = ReplayBuffer()
        self.grad_steps = 0

    def select_action(self, x: list[float], eps: float) -> int:
        if eps > 0.0 and self.py_rng.random() < eps:
            return self.py_rng.randrange(OUTPUT_DIM)
        with torch.no_grad():
            q = self.online(torch.tensor(x, dtype=torch.float32).unsqueeze(0)).squeeze(0)
            # Action 1 = proposal (offer), 0 = base (override); tie breaks to base matching Stage 18
            return 1 if float(q[1].item()) > float(q[0].item()) else 0

    def update_step(self, batch_size: int = BATCH_SIZE) -> float | None:
        if self.buffer.size < max(WARMUP_TRANSITIONS, batch_size):
            return None
        batch = self.buffer.sample(batch_size, self.np_rng)
        s = torch.from_numpy(batch["s"])
        a = torch.from_numpy(batch["a"]).unsqueeze(1)
        r = torch.from_numpy(batch["r"]).unsqueeze(1)
        ns = torch.from_numpy(batch["ns"])
        done = torch.from_numpy(batch["done"]).unsqueeze(1)

        q_pred = self.online(s).gather(1, a)
        with torch.no_grad():
            next_actions = self.online(ns).argmax(dim=1, keepdim=True)
            next_q = self.target(ns).gather(1, next_actions)
            q_target = r + self.gamma * (1.0 - done) * next_q

        loss = F.smooth_l1_loss(q_pred, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), MAX_GRAD_NORM)
        self.optimizer.step()

        self.grad_steps += 1
        if self.grad_steps % TARGET_SYNC_STEPS == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

    def save_final_weights(self, path: Path) -> None:
        torch_save_atomic(self.online.state_dict(), path)

    def save_resume_ckpt(self, ckpt_dir: Path, completed_episodes: int, history: list[dict], sim_wall: float, train_wall: float) -> None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch_save_atomic(self.online.state_dict(), ckpt_dir / "online.pt")
        torch_save_atomic(self.target.state_dict(), ckpt_dir / "target.pt")
        torch_save_atomic(self.optimizer.state_dict(), ckpt_dir / "optim.pt")
        self.buffer.save_npz(ckpt_dir / "replay.npz")
        meta = {
            "completed_episodes": int(completed_episodes),
            "grad_steps": int(self.grad_steps),
            "sim_wall_sec": float(sim_wall),
            "train_wall_sec": float(train_wall),
            "history": history,
            "py_rng_state": list(self.py_rng.getstate()[1]),
            "py_rng_gauss": self.py_rng.getstate()[2],
            "np_rng_state": {
                "bit_generator": self.np_rng.bit_generator.state["bit_generator"],
                "state": {
                    k: int(v) for k, v in self.np_rng.bit_generator.state["state"].items()
                },
                "has_uint32": int(self.np_rng.bit_generator.state["has_uint32"]),
                "uinteger": int(self.np_rng.bit_generator.state["uinteger"]),
            },
        }
        save_json(ckpt_dir / "meta.json", meta)

    def load_resume_ckpt(self, ckpt_dir: Path) -> dict | None:
        meta_path = ckpt_dir / "meta.json"
        if not (
            meta_path.is_file()
            and (ckpt_dir / "online.pt").is_file()
            and (ckpt_dir / "target.pt").is_file()
            and (ckpt_dir / "optim.pt").is_file()
            and (ckpt_dir / "replay.npz").is_file()
        ):
            return None
        meta = read_json(meta_path)
        self.online.load_state_dict(torch_load_safe(ckpt_dir / "online.pt", weights_only=True))
        self.target.load_state_dict(torch_load_safe(ckpt_dir / "target.pt", weights_only=True))
        self.optimizer.load_state_dict(torch_load_safe(ckpt_dir / "optim.pt", weights_only=False))
        self.buffer = ReplayBuffer.load_npz(ckpt_dir / "replay.npz")
        self.grad_steps = int(meta["grad_steps"])
        self.py_rng.setstate((3, tuple(meta["py_rng_state"]), meta["py_rng_gauss"]))
        self.np_rng.bit_generator.state = meta["np_rng_state"]
        return meta


def epsilon_for_episode(ep_idx: int, total_episodes: int) -> float:
    """Linear epsilon decay from 1.0 to 0.05 over the first 80% of training episodes."""
    decay_eps = max(1, int(round(0.80 * total_episodes)))
    frac = min(1.0, ep_idx / float(decay_eps))
    return EPS_START + frac * (EPS_END - EPS_START)


def run_dqn_train_episode(
    agent: DoubleDQNAgent,
    route: dict,
    geo: dict,
    traffic_mod,
    net: Path,
    home: Path,
    binary: Path,
    eps: float,
) -> dict:
    """Run one 1800 s SUMO training episode, returning exact SMDP transitions & cost_1800.

    Uses exact empty-network early stopping once now >= 600 and all vehicles have departed
    and arrived (scheduled == n_veh and arrived == n_veh), where remaining cost is identically 0.
    """
    tools_dir = str(Path(home) / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import traci  # type: ignore

    ctrl = traffic_mod.Controller(geo, "demand")
    n_veh = int(route["vehicles"])
    times = route["times"]
    cmd = [
        str(binary),
        "-n",
        str(net),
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

    transitions = []
    pending = None  # (prev_x, prev_a, prev_area)
    opportunities = 0
    overrides = 0
    scheduled = 0
    arrived = 0
    tele = 0
    coll = 0
    area = 0.0
    now = 0
    early_stopped = False

    t0 = time.perf_counter()
    traci.start(cmd, numRetries=30, verbose=False)
    try:
        for t in range(0, HORIZON, 5):
            if t >= 600 and scheduled == n_veh and arrived == n_veh:
                early_stopped = True
                break
            base, offer, x = ctrl.choose(traci, t)
            action = base
            if x is not None:
                if pending is not None:
                    prev_x, prev_a, prev_area = pending
                    delta_cost = (area - prev_area) / n_veh
                    transitions.append((prev_x, prev_a, -delta_cost / REWARD_SCALE, x, False))
                a = agent.select_action(x, eps)
                action = offer if a == 1 else base
                opportunities += 1
                overrides += int(a == 0)
                pending = (x, a, area)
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
                        raise ValueError("Vehicle accounting failed during DQN training.")
                    area += scheduled - arrived
        if not early_stopped and (now != HORIZON or scheduled != n_veh):
            raise ValueError(f"Unexpected training end: now={now}, scheduled={scheduled}/{n_veh}")
    finally:
        traci.close()

    sim_wall = time.perf_counter() - t0
    if pending is not None:
        prev_x, prev_a, prev_area = pending
        delta_cost = (area - prev_area) / n_veh
        transitions.append((prev_x, prev_a, -delta_cost / REWARD_SCALE, [0.0] * INPUT_DIM, True))

    return {
        "cost_1800": area / n_veh,
        "unfinished": n_veh - arrived,
        "collisions": coll,
        "teleports": tele,
        "opportunities": opportunities,
        "overrides": overrides,
        "transitions": transitions,
        "sim_wall_sec": sim_wall,
        "early_stopped_at": now if early_stopped else HORIZON,
    }


def train_dqn_job(job: dict) -> dict:
    """Train one independent Double-DQN model with crash-safe checkpointing & return summary."""
    torch.set_num_threads(1)
    model_path = Path(job["model_path"])
    summary_path = Path(job["summary_path"])
    log_path = Path(job["log_path"])
    ckpt_dir = Path(job["ckpt_dir"])

    if model_path.is_file() and summary_path.is_file() and log_path.is_file():
        return read_json(summary_path)

    # Small deterministic stagger to prevent simultaneous TraCI port race across 12 workers
    stagger = float(job.get("stagger_sec", 0.0))
    if stagger > 0.0:
        time.sleep(stagger)

    traffic_mod = load_stage18_traffic(job["stage18_dir"])
    net = Path(job["network"])
    geo = traffic_mod.network(net)
    home = Path(job["sumo_home"])
    binary = Path(job["binary"])
    routes = job["train_routes"]
    total_episodes = len(routes)

    agent = DoubleDQNAgent(seed=int(job["torch_seed"]))
    start_ep = 0
    history: list[dict] = []
    sim_wall_total = 0.0
    train_wall_prev = 0.0

    resumed = agent.load_resume_ckpt(ckpt_dir)
    if resumed is not None:
        start_ep = int(resumed["completed_episodes"])
        history = list(resumed["history"])
        sim_wall_total = float(resumed["sim_wall_sec"])
        train_wall_prev = float(resumed["train_wall_sec"])
        print(
            f"[DQN-Train/{job['tag']}] Resumed from episode {start_ep}/{total_episodes} "
            f"(buf={agent.buffer.size}, grad_steps={agent.grad_steps})",
            flush=True,
        )
    else:
        print(
            f"[DQN-Train/{job['tag']}] Starting {total_episodes} episodes "
            f"(params={agent.online.count_parameters()})",
            flush=True,
        )

    session_t0 = time.perf_counter()
    for ep_idx in range(start_ep, total_episodes):
        rt = routes[ep_idx]
        eps = epsilon_for_episode(ep_idx, total_episodes)
        ep_res = run_dqn_train_episode(agent, rt, geo, traffic_mod, net, home, binary, eps)
        sim_wall_total += ep_res["sim_wall_sec"]

        for s, a, r, ns, done in ep_res["transitions"]:
            agent.buffer.add(s, a, r, ns, done)

        n_updates = max(1, UPDATES_PER_TRANSITION * len(ep_res["transitions"]))
        losses = []
        for _ in range(n_updates):
            lv = agent.update_step(BATCH_SIZE)
            if lv is not None:
                losses.append(lv)
        mean_loss = float(sum(losses) / len(losses)) if losses else None

        history.append(
            {
                "site": job["site"],
                "arm": job["arm"],
                "train_seed_idx": int(job["train_seed_idx"]),
                "episode": ep_idx + 1,
                "route_seed": int(rt["seed"]),
                "profile": rt["profile"],
                "orientation": int(rt["orient"]),
                "epsilon": eps,
                "cost_1800": ep_res["cost_1800"],
                "opportunities": ep_res["opportunities"],
                "overrides": ep_res["overrides"],
                "transitions": len(ep_res["transitions"]),
                "buffer_size": agent.buffer.size,
                "grad_steps": agent.grad_steps,
                "mean_loss": mean_loss,
                "unfinished": ep_res["unfinished"],
                "collisions": ep_res["collisions"],
                "teleports": ep_res["teleports"],
                "sim_wall_sec": ep_res["sim_wall_sec"],
            }
        )

        ep_num = ep_idx + 1
        if ep_num == 1 or ep_num % 25 == 0 or ep_num == total_episodes:
            recent = [h["cost_1800"] for h in history[-min(10, len(history)):]]
            print(
                f"[DQN-Train/{job['tag']}] ep {ep_num}/{total_episodes} | eps={eps:.3f} | "
                f"cost_1800={ep_res['cost_1800']:.2f} (ma10={sum(recent)/len(recent):.2f}) | "
                f"buf={agent.buffer.size} | sim_wall={sim_wall_total:.1f}s",
                flush=True,
            )
            if ep_num < total_episodes and ep_num % CKPT_EVERY_EPISODES == 0:
                cur_train_wall = train_wall_prev + (time.perf_counter() - session_t0)
                agent.save_resume_ckpt(ckpt_dir, ep_num, history, sim_wall_total, cur_train_wall)

    total_wall = train_wall_prev + (time.perf_counter() - session_t0)
    agent.save_final_weights(model_path)

    # Save training curve CSV atomically
    import csv
    fields = list(dict.fromkeys(k for row in history for k in row))
    tmp_csv = log_path.with_name(f"{log_path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with tmp_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(history)
    tmp_csv.replace(log_path)

    last_k = history[-min(10, len(history)):]
    summary = {
        "site": job["site"],
        "arm": job["arm"],
        "train_seed_idx": int(job["train_seed_idx"]),
        "torch_seed": int(job["torch_seed"]),
        "episodes": total_episodes,
        "params": agent.online.count_parameters(),
        "total_transitions": sum(h["transitions"] for h in history),
        "total_grad_steps": agent.grad_steps,
        "sim_wall_sum_sec": sim_wall_total,
        "total_wall_sec": total_wall,
        "last10_mean_cost_1800": sum(h["cost_1800"] for h in last_k) / len(last_k),
        "train_unfinished_runs": sum(1 for h in history if h["unfinished"] > 0),
        "train_collisions_total": sum(h["collisions"] for h in history),
        "train_teleports_total": sum(h["teleports"] for h in history),
        "model_path": str(model_path),
        "model_sha256": sha256_file(model_path),
    }
    save_json(summary_path, summary)
    return summary


def run_eval_rollout(job: dict) -> dict:
    """Evaluate one frozen DQN checkpoint (or linear model for smoke parity) on full 1800 s."""
    torch.set_num_threads(1)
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

    traffic_mod = load_stage18_traffic(job["stage18_dir"])
    tools_dir = str(Path(job["sumo_home"]) / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import traci  # type: ignore

    geo = traffic_mod.network(job["network"])
    ctrl = traffic_mod.Controller(geo, "demand")
    n_veh = int(route["vehicles"])
    times = route["times"]
    spec = job["policy_spec"]

    qnet = None
    linear_w = None
    if spec["kind"] == "dqn":
        qnet = QNetwork()
        qnet.load_state_dict(torch_load_safe(Path(spec["model_path"]), weights_only=True))
        qnet.eval()
    elif spec["kind"] == "linear":
        linear_w = spec["weights"]
    else:
        raise ValueError(f"Unsupported eval policy kind: {spec['kind']}")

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
            base, offer, x = ctrl.choose(traci, t)
            action = base
            if x is not None:
                if qnet is not None:
                    with torch.no_grad():
                        q = qnet(torch.tensor(x, dtype=torch.float32).unsqueeze(0)).squeeze(0)
                        take = float(q[1].item()) > float(q[0].item())
                else:
                    assert linear_w is not None
                    take = sum(a * b for a, b in zip(linear_w, x)) > 0.0
                action = offer if take else base
                opportunities += 1
                taken += int(take)
                overrides += int(not take)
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
                        raise ValueError("Vehicle accounting failed during eval.")
                    area += scheduled - arrived
                    if now in CHECKPOINTS:
                        cost_cp[now] = area / n_veh
                        arr_cp[now] = arrived
        if now != HORIZON or scheduled != n_veh:
            raise ValueError(f"Unexpected eval end: now={now}, scheduled={scheduled}/{n_veh}")
    finally:
        traci.close()

    wall = time.perf_counter() - start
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
        "switches": int(ctrl.changed),
        "wall": wall,
        "from_archive": 0,
    }
    verify_accounting(row, route)
    save_json(cache_path, row)
    return row
