# Budgeted Bidirectional Counterfactual Gating for Ultra-Lightweight Traffic Signal Control

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)
[![SUMO 1.28.0](https://img.shields.io/badge/SUMO-1.28.0-0F766E.svg)](https://eclipse.dev/sumo/)
[![中文文档](https://img.shields.io/badge/README-%E4%B8%AD%E6%96%87-C2410C.svg)](README_zh.md)

Official code, frozen models, publication figures, and complete formal experimental archives for **Budgeted Bidirectional Counterfactual Gating (`budget_dp`)** — an ultra-lightweight (**18-parameter**) closed-loop traffic signal intervention framework evaluated under distribution shifts, non-reversal traffic regimes, sensor noise, classical baselines, and matched-protocol Double-DQN on two real-world intersection geometries (`cologne1` and `ingolstadt1` from RESCO) in Eclipse SUMO 1.28.0.

<p align="center">
  <img src="figures/method_framework_en.png" alt="Budgeted Bidirectional Counterfactual Gating Framework" width="100%"/>
</p>

---

## Key Highlights

- **Ultra-Lightweight Deployment (18 Parameters, 306× Compression vs. DQN):** Online inference reduces to a single 18-dimensional dot product ($s_t = w^{*\top}x_t$, 18 MACs per disagreement step) inside hard cyclic timing and green-band safety guardrails, with zero lookahead and zero neural-network runtime overhead.
- **77% Simulation Query & Wall-Clock Reduction:** Starting from only $2L=16$ shared-endpoint rollouts, an exact two-level dynamic program minimizes the worst-case ridge score-reconstruction risk $\min_{P \in \mathcal{P}_B}\Vert H(I-P)\Vert_F^2$ **before inspecting interior labels**, reducing counterfactual rollouts from `190 -> 43` (**−77.4%**, Cologne) and `231.3 -> 52.7` (**−77.2%**, Ingolstadt) with a `0.55 s` solve time and **75.4%–77.3% real simulation wall-clock savings**.
- **Consistent Dual-Site Superiority over Rules & 6×-Budget Double-DQN:** Evaluated under a unified 1800-second cleared-horizon metric $J_{1800}$ (seconds per scheduled vehicle, 100% clearance, zero collisions/teleports across all learned arms):
  - Beats strong rule baselines `queue_gate` (**+12.30 s/veh** Cologne, **+2.95 s/veh** Ingolstadt) and `proposal` (**+6.88** / **+5.10**).
  - Outperforms matched-protocol **Double-DQN** (5,506 parameters) trained with equal budget (`dqn_50ep`: **+22.54** / **+6.30**) and **5.7–7.0× budget** (`dqn_300ep`: **+14.30** / **+6.77**).
- **Verified Generalization & Robustness:** Passes **24/24** pre-registered non-reversal no-harm checks on `steady` and `pulse` regimes (240 fresh routes), and retains statistically significant gains over both rule baselines up to **10% Gaussian sensor noise** ($\sigma = 0.10$).

---

## Headline Experimental Results

### 1. Dual-Site Master Comparison (`N=60` Reversal Panel, `J_1800` in s/veh, lower is better)

All results are directly auditable in [`results/stage32b/dqn_baseline/master_efficiency_table.csv`](results/stage32b/dqn_baseline/master_efficiency_table.csv) and [`results/stage32a/baselines_and_ablations/controller_summary.csv`](results/stage32a/baselines_and_ablations/controller_summary.csv).

| Method | Category | Params | Cologne `421 veh` (Rollouts / $J_{1800}$) | Cologne Gain vs. `queue_gate` | Ingolstadt `760 veh` (Rollouts / $J_{1800}$) | Ingolstadt Gain vs. `queue_gate` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `fixed_time` | External Baseline | 0 | 0 / 250.36 | −13.33 | 0 / 184.04 | −9.79 |
| `base` | External Baseline | 0 | 0 / 249.37 | −12.34 | 0 / 176.73 | −2.48 |
| `max_pressure_cyclic` | External Baseline | 0 | 0 / 181.48* | +55.56* | 0 / 258.70 | −84.44 |
| `max_pressure_acyclic` | External Baseline | 0 | 0 / 94.04* (4 deadlocks) | +143.00* | 0 / 224.16 | −49.91 |
| `actuated_gap` | External Baseline | 0 | 0 / 108.14* | +128.90* | 0 / 170.77 | +3.49 |
| `proposal` | Rule Reference | 0 | 0 / 231.62 | +5.41 | 0 / 176.40 | −2.15 |
| `queue_gate` | Rule Reference | 0 | 0 / 237.03 | 0.00 | 0 / 174.26 | 0.00 |
| `dqn_50ep` (3 seeds) | Deep RL (Equal Budget) | 5,506 | 50.0 / 247.28 | −10.25 | 50.0 / 177.61 | −3.35 |
| `dqn_300ep` (3 seeds) | Deep RL (6× Budget) | 5,506 | 300.0 / 239.04 | −2.00 | 300.0 / 178.07 | −3.82 |
| `budget_even` (25%) | Equal-Budget Baseline | 18 | 43.0 / 226.99 | +10.04 | 52.7 / 172.09 | +2.17 |
| `budget_greedy` (25%) | Greedy Cut Variant | 18 | 43.0 / 224.90 | +12.14 | 52.7 / 171.80 | +2.46 |
| **`budget_dp` (25%, Ours)** | **Exact DP (Main)** | **18** | **43.0 / 224.74** | **+12.30** | **52.7 / 171.30** | **+2.95** |
| `full_query` (100%) | Full-Cut Upper Ref | 18 | 190.0 / 226.16 | +10.88 | 231.3 / 170.82 | +3.44 |

> \*On `cologne1`, the native RESCO `tlLogic` defines 8 green phases of `5 s` each, which pins the Stage 18 rolling target wrapper to `5 s ± 15 s` (~171–180 switches per episode). Unconstrained 5–60 s external controllers escape that wrapper, whereas unconstrained `max_pressure_acyclic` suffers phase starvation deadlocks on 4/60 routes. On the non-degenerate 3-phase `ingolstadt1` geometry (`38/6/37 s`), `budget_dp` dominates every classical and DRL baseline while matching `actuated_gap` at 1800 s and beating it by **+9.04 s/veh** during the 600 s peak window.

### 2. Full-Panel Dual-Site Confirmation (Stages 24–28: `N=216` Cologne, `N=120` Ingolstadt)

| Paired Comparison | Cologne (`N=216`, 43 vs. 190 q) | Ingolstadt (`N=120`, 52.7 vs. 231.3 q) |
| --- | --- | --- |
| `budget_greedy` vs. `queue_gate` | **+12.36 s/veh** `[+10.24, +14.47]` | **+2.67 s/veh** `[+1.80, +3.54]` |
| `budget_greedy` vs. `proposal` | **+6.31 s/veh** `[+5.01, +7.62]` | **+5.09 s/veh** `[+3.69, +6.48]` |
| `budget_greedy` vs. `full_query` | **+0.69 s/veh** `[−0.57, +1.97]` | **−0.96 s/veh** `[−1.58, −0.33]` (1-sided lo `−1.48`) |
| `budget_greedy` vs. `budget_even` | **+1.38 s/veh** `[+0.42, +2.33]` | **+0.16 s/veh** `[−0.39, +0.72]` |

### 3. Visual Result Gallery

| Query-Budget Pareto (Stage 29) | Four-Regime No-Harm (Stage 30) |
| :---: | :---: |
| <img src="figures/stage29_budget_pareto.png" width="100%"/> | <img src="figures/stage30_four_regime_generalization.png" width="100%"/> |

| Sensor Noise Robustness (Stage 31) | Baselines, Ablations & Double-DQN (Stages 32A–32B) |
| :---: | :---: |
| <img src="figures/stage31_sensor_noise_robustness.png" width="100%"/> | <img src="figures/stage32b_dqn_vs_budget_dp.png" width="100%"/> |

---

## Repository Structure

```text
budgeted-counterfactual-tsc/
├── README.md                              # English overview, tables, reproduction guide
├── README_zh.md                           # Chinese overview (中文说明)
├── LICENSE                                # MIT License
├── requirements.txt                       # Python dependencies
├── assets/
│   └── README.md                          # Instructions & verified SHA256 for RESCO net.xml files
├── docs/
│   ├── METHOD.md                          # Mathematical formulation, minimax proof & 2-step counterexample
│   └── EXPERIMENTS_OVERVIEW.md            # Full Stage 1–32B experimental timeline
├── figures/                               # High-res 300 DPI PNGs & vector PDFs for publication
├── scripts/
│   ├── verify_repo.py                     # Zero-SUMO offline self-tests + formal results audit
│   └── reproduce_all.sh                   # Full Linux CPU reproduction pipeline (Stages 27–32B)
├── stage18/                               # Core counterfactual DP/greedy planner (credit.js) & SUMO interface (traffic.py)
├── stage26_ingolstadt_screen/             # Light-load (421 veh) Ingolstadt screening runner
├── stage27_ingolstadt_load_regime/        # Blind load calibration (N*=760) + 3-batch local confirmation
├── stage28_cologne_symmetric_panel/       # Cologne 216-route 6-arm symmetric completion
├── stage29_budget_pareto/                 # 5 budget tiers × 4 cut algorithms Pareto study
├── stage30_nonreversal_no_harm/           # 240-route steady & pulse no-harm generalization
├── stage31_sensor_noise/                  # Paired CRN Gaussian sensor noise robustness (sigma up to 0.10)
├── stage32a_baselines_ablations/          # 5 classical baselines + 7 internal component ablations
├── stage32b_dqn_baseline/                 # Matched-protocol Double-DQN (50ep & 300ep, 3 seeds)
└── results/                               # Curated formal CSV/JSON tables & quality audits (Stages 18–32B)
```

---

## Quick Start & Reproduction

### 1. Instant Offline Verification (No SUMO Required)

Clone the repository, install Python packages, and run all offline self-tests (XML parity, seed disjointness, CRN noise proxy, external controller unit tests, PyTorch DQN convergence/checkpoint roundtrip, and formal result audits):

```bash
pip install -r requirements.txt
python scripts/verify_repo.py
```

### 2. Full SUMO Simulation Reproduction

1. Install **Eclipse SUMO 1.28.0** and set environment variables:
   ```bash
   export SUMO_HOME="/path/to/sumo-1.28.0"
   export SUMO_BINARY="$SUMO_HOME/bin/sumo"
   ```
2. Place `cologne1.net.xml` and `ingolstadt1.net.xml` from [RESCO](https://github.com/jault/RESCO) into `assets/` (see [`assets/README.md`](assets/README.md) for verified SHA256 hashes).
3. Run any individual stage (`--smoke` first, then `--formal --resume`), or execute the full pipeline:
   ```bash
   WORKERS=16 bash scripts/reproduce_all.sh
   ```

Every runner uses atomic JSON caching and deterministic seed plans; interrupted formal runs can always be safely resumed by re-running the identical command with `--resume`.

---

## Citation

If you find this code, experimental protocol, or benchmark archive helpful in your research, please cite:

```bibtex
@misc{han2026budgeted_tsc,
  author       = {Baoyang Han},
  title        = {Budgeted Bidirectional Counterfactual Gating for Ultra-Lightweight Traffic Signal Control under Flow Distribution Shifts},
  year         = {2026},
  howpublished = {\url{https://github.com/hanbaoyang1-ship-it/budgeted-counterfactual-tsc}},
  note         = {Sichuan University Software Engineering Minor Thesis & Supplementary Benchmark Archive}
}
```

