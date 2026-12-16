"""Verify repository integrity: run offline self-tests and audit bundled formal result tables."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys


REPO = Path(__file__).resolve().parent.parent


def run_cmd(cmd: list[str], label: str) -> None:
    proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"[FAIL] {label}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        sys.exit(proc.returncode)
    line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "OK"
    print(f"[PASS] {label}: {line}")


def main() -> None:
    print(f"Repository root: {REPO}\n")
    print("=== 1. Offline Code Self-Tests (No SUMO Required) ===")
    self_tests = [
        ("Stage 27", [sys.executable, "stage27_ingolstadt_load_regime/run.py", "--self-test"]),
        ("Stage 29", [sys.executable, "stage29_budget_pareto/run.py", "--self-test"]),
        ("Stage 30", [sys.executable, "stage30_nonreversal_no_harm/run.py", "--self-test"]),
        ("Stage 31", [sys.executable, "stage31_sensor_noise/run.py", "--self-test"]),
        ("Stage 32A", [sys.executable, "stage32a_baselines_ablations/run.py", "--self-test"]),
        ("Stage 32B", [sys.executable, "stage32b_dqn_baseline/run.py", "--self-test"]),
    ]
    for label, cmd in self_tests:
        run_cmd(cmd, label)

    print("\n=== 2. Bundled Formal Results Quality & Headline Audit ===")
    quality_files = [
        ("Stage 24", "results/stage24/reversal_confirm/quality.json"),
        ("Stage 25", "results/stage25/full_query_check/quality.json"),
        ("Stage 27", "results/stage27/ingolstadt_load_regime/quality.json"),
        ("Stage 28", "results/stage28/cologne_symmetric_panel/quality.json"),
        ("Stage 29", "results/stage29/budget_pareto/quality.json"),
        ("Stage 30", "results/stage30/nonreversal_no_harm/quality.json"),
        ("Stage 31", "results/stage31/sensor_noise/quality.json"),
        ("Stage 32A", "results/stage32a/baselines_and_ablations/quality.json"),
        ("Stage 32B", "results/stage32b/dqn_baseline/quality.json"),
    ]
    for label, rel in quality_files:
        p = REPO / rel
        assert p.is_file(), f"Missing {p}"
        q = json.loads(p.read_text(encoding="utf-8"))
        assert q.get("smoke") is False, f"{label} is not a formal archive!"
        print(f"  [OK] {label:9s} formal quality.json verified ({rel})")

    # Print key headline numbers from master_efficiency_table.csv
    mt = REPO / "results/stage32b/dqn_baseline/master_efficiency_table.csv"
    with mt.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    print("\n=== 3. Headline Master Efficiency Snapshot (J_1800, s/veh) ===")
    for r in rows:
        if r["arm"] in ("fixed_time", "queue_gate", "proposal", "dqn_50ep", "dqn_300ep", "budget_dp", "full_query"):
            print(
                f"  {r['site']:11s} | {r['arm']:12s} | params={int(r['params']):4d} | "
                f"rollouts={float(r['train_rollouts']):5.1f} | J_1800={float(r['mean_cost_1800']):6.2f}"
            )
    print("\nAll repository integrity checks PASSED.")


if __name__ == "__main__":
    main()
