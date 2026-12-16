#!/usr/bin/env bash
set -euo pipefail
base="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$base/.." && pwd)"
cd "$root"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
ulimit -c 0 || true
runtime="$root/runs/stage18/runtime"
if ! command -v node >/dev/null || ! node -e 'if(+process.versions.node.split(".")[0]<18)process.exit(1)' 2>/dev/null; then
  export CREDIT_JS=quickjs
  export PYTHONPATH="$runtime:${PYTHONPATH:-}"
  if ! python -c "import quickjs" >/dev/null 2>&1; then
    python -m pip install --target "$runtime" --only-binary=:all: --no-deps quickjs==1.19.4
  fi
fi
export SUMO_HOME="${SUMO_HOME:-$root/runs/sumo_128_manylinux2014/sumo}"
export SUMO_BINARY="${SUMO_BINARY:-$SUMO_HOME/bin/sumo}"
run18() { python -u "$base/run.py" "$@"; }
mode="${1:-test}"
workers="${WORKERS:-2}"
case "$mode" in
  test)
    run18 test
    run18 synthetic --smoke
    run18 bidirectional --smoke
    ;;
  toy)
    run18 synthetic
    run18 bidirectional
    ;;
  smoke|audit|formal|cost)
    for site in ${SITES:-cologne1 ingolstadt1}; do
      run18 runtime --site "$site"
      case "$mode" in
        smoke) run18 sumo --site "$site" --smoke --workers "$workers" --resume ;;
        audit) run18 sumo --site "$site" --full --train 8 --test-per-profile 4 --seed 777 --out "runs/stage18/audit/$site" --workers "$workers" --resume ;;
        formal) for seed in ${SEEDS:-17 34 51 68 85}; do
                  run18 sumo --site "$site" --seed "$seed" --workers "$workers" --resume
                done ;;
        cost) run18 sumo --site "$site" --only-dp --seed 17 --out "runs/stage18/cost/$site" --workers "$workers" --resume ;;
      esac
    done
    ;;
  transfer)
    for seed in ${SEEDS:-17 34 51 68 85}; do
      for site in cologne1 ingolstadt1; do
        src=cologne1
        if [[ "$site" == "cologne1" ]]; then src=ingolstadt1; fi
        run18 sumo --site "$site" --seed "$seed" --workers "$workers" \
          --transfer-from "runs/stage18/sumo/${src}_demand_${seed}" \
          --out "runs/stage18/transfer/${src}_to_${site}_${seed}" --resume
      done
    done
    ;;
  *) echo 'Use test, toy, smoke, audit, formal, cost or transfer' >&2; exit 2 ;;
esac
