#!/usr/bin/env bash
set -euo pipefail

# End-to-end reproduction script for Stages 27–32B on a Linux CPU server with Eclipse SUMO 1.28.0.
# Usage:
#   export SUMO_HOME="/path/to/sumo-1.28.0"
#   export SUMO_BINARY="$SUMO_HOME/bin/sumo"
#   WORKERS=16 bash scripts/reproduce_all.sh

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

WORKERS="${WORKERS:-16}"
COL_NET="${COL_NET:-$ROOT/assets/cologne1.net.xml}"
ING_NET="${ING_NET:-$ROOT/assets/ingolstadt1.net.xml}"

echo "=== Verifying repository offline self-tests ==="
python -u scripts/verify_repo.py

echo "=== Stage 27: Ingolstadt Congestion-Regime Calibration & 3-Batch Confirmation ==="
python -u stage27_ingolstadt_load_regime/run.py --net "$ING_NET" --smoke --workers 2
python -u stage27_ingolstadt_load_regime/run.py --net "$ING_NET" --formal --workers "$WORKERS" --resume

echo "=== Stage 29: Dual-Site Query-Budget Pareto Sensitivity ==="
python -u stage29_budget_pareto/run.py --cologne-net "$COL_NET" --ingolstadt-net "$ING_NET" --smoke --workers 2
python -u stage29_budget_pareto/run.py --cologne-net "$COL_NET" --ingolstadt-net "$ING_NET" --formal --workers "$WORKERS" --resume

echo "=== Stage 30: Non-Reversal (steady & pulse) No-Harm Generalization ==="
python -u stage30_nonreversal_no_harm/run.py --cologne-net "$COL_NET" --ingolstadt-net "$ING_NET" --smoke --workers 2
python -u stage30_nonreversal_no_harm/run.py --cologne-net "$COL_NET" --ingolstadt-net "$ING_NET" --formal --workers "$WORKERS" --resume

echo "=== Stage 31: Paired CRN Sensor Observation Noise Robustness ==="
python -u stage31_sensor_noise/run.py --cologne-net "$COL_NET" --ingolstadt-net "$ING_NET" --smoke --workers 2
python -u stage31_sensor_noise/run.py --cologne-net "$COL_NET" --ingolstadt-net "$ING_NET" --formal --workers "$WORKERS" --resume

echo "=== Stage 32A: External Classical Baselines & Internal Component Ablations ==="
python -u stage32a_baselines_ablations/run.py --cologne-net "$COL_NET" --ingolstadt-net "$ING_NET" --smoke --workers 2
python -u stage32a_baselines_ablations/run.py --cologne-net "$COL_NET" --ingolstadt-net "$ING_NET" --formal --workers "$WORKERS" --resume

echo "=== Stage 32B: Matched-Protocol Double-DQN Baseline (50 & 300 Episodes) ==="
python -u stage32b_dqn_baseline/run.py --cologne-net "$COL_NET" --ingolstadt-net "$ING_NET" --smoke --workers 2
python -u stage32b_dqn_baseline/run.py --cologne-net "$COL_NET" --ingolstadt-net "$ING_NET" --formal --workers "$WORKERS" --resume

echo "=== All stages completed cleanly! ==="
