# Complete Experimental Progression (Stages 1–32B)

This document summarizes the full experimental trajectory from early deep RL exploration to the final budgeted bidirectional counterfactual gating framework and its dual-site validation.

## Part I: Early Exploration & Problem Motivation (Stages 1–22)

- **Stages 1–13 (Synthetic Intersection, DQN, Service Guardrails & Distillation):** Evaluated absolute vs. hold/advance action interfaces, 64-wide DQN (5,828 parameters), QR-DQN, balance-reward shaping, explicit service-protection guardrails, and 32-wide distilled students (1,858 parameters) under volume, directional shift, and pulse regimes.
- **Stages 14–17 (RESCO Real Geometries, Observation Ablation & Matched Strong Rules):**
  - On high-load persistent directional shift in `cologne1`, full real-time observation improved 600 s arrival rate over phase-and-age-only students by **+3.31 percentage points** (`[2.79, 3.82]`) and reduced observed wait by **−11.73 s**.
  - However, matched-information rules (`rolling_plan`, `plan_bounded_queue`) proved highly competitive and flipped relative rankings with learned students across `cologne1` and `ingolstadt1` overload pulses.
- **Stages 18–22 (Counterfactual Credit Assignment & Open-Loop/Closed-Loop Mismatch):**
  - Formulated the two-controller disagreement gating problem, proved the minimax score-reconstruction objective $\min_{P \in \mathcal{P}_B} \Vert H(I-P)\Vert_F^2$, and constructed a two-step counterexample showing that exact open-loop credit recovery does not automatically guarantee closed-loop monotonicity.
  - Empirically showed that adding 30/60 s history features improved offline one-step transfer (`Ingolstadt -> Cologne`: +1.119 s/veh) but degraded closed-loop late reversals (`−11.86 s/veh`).

## Part II: Confirmed Dual-Site Validation Suite (Stages 24–32B, Bundled in `results/`)

All formal results in `results/` use **Eclipse SUMO 1.28.0**, a unified **1800-second cleared-horizon cost** $J_{1800} = \frac{1}{N}\sum_{t=1}^{1800}(D_t - A_t)$ (seconds per scheduled vehicle), verified route SHA256 hashes, and **10,000-draw stratified paired bootstrap** (`profile × orientation`, plus 2D `route × training-batch/seed` joint resampling).

| Stage | Folder (`results/`) | Scope & Scale | Key Verified Finding |
| --- | --- | --- | --- |
| **Stage 18** | `stage18/` | Cologne & Ingolstadt 8-route audits, 1800 s clearance check, 900 s vs. 1800 s label horizon | Established 1800 s cleared labels; 43 vs. 190 queries (−77.4%) on Cologne. |
| **Stages 24–25** | `stage24/`, `stage25/` | Cologne 216 fresh reversal routes (`gradual` 108 + `late` 108) | 43-query `budget_greedy` beat transfer `compact` by **+4.27 s/veh** `[2.30, 6.26]` and stayed within **+0.69** `[-0.65, 2.01]` of 190-query `full_query`. |
| **Stage 26** | *(code in `stage26_ingolstadt_screen/`)* | Ingolstadt 421-veh light-load screen (16 routes) | Revealed light-load boundary (`queue_gate` 600 s arrival 90.2%): budget model lagged `queue_gate` by −2.15 s/veh. |
| **Stage 27** | `stage27/ingolstadt_load_regime/` | Blind `queue_gate`-only load calibration (`N*=760`, 68.7% 600 s arrival) + 3 local training batches + 120 fresh reversal routes | Under calibrated congestion, locally retrained budget models beat `queue_gate` (**+2.67 s/veh** `[1.80, 3.54]`), `proposal` (**+5.09**), and load-shifted `frozen_421` (**+2.48**), cutting queries by **77.2%** and simulation wall-clock by **75.4%**. |
| **Stage 28** | `stage28/cologne_symmetric_panel/` | Cologne 216-route 6-arm symmetric completion (`budget_even`, `proposal`, `queue_gate`) | `budget_greedy` beat `queue_gate` (**+12.36**), `proposal` (**+6.31**), and equal-budget `budget_even` (**+1.38** `[0.42, 2.33]`) with 77.3% wall-clock savings. |
| **Stage 29** | `stage29/budget_pareto/` | Dual-site 5 budget tiers (`endpoint`, `10%`, `25%`, `50%`, `100%`) × 4 cut algorithms (`random`, `even`, `greedy`, `dp`) on 60 routes/site | Established 25% query knee; exact **`budget_dp`** beat `even`/`random` at 10% and 25% on both sites (Ingolstadt `b25_dp`: **+2.95** vs. `queue_gate`, **−0.49** vs. `full`, 2D 1-sided lower bound −1.40 > −1.50). |
| **Stage 30** | `stage30/nonreversal_no_harm/` | 240 fresh non-reversal routes (`steady` 60 + `pulse` 60 per site) | **`budget_dp` passed 24/24 pre-registered no-harm tests** (0 severe harm): zero-override safe abstention on Cologne `pulse` (+23.52 vs. `queue_gate`) and active gains on Ingolstadt `steady` (+6.86) and `pulse` (+4.21). |
| **Stage 31** | `stage31/sensor_noise/` | Paired CRN Gaussian sensor noise $\sigma \in \{0.00, 0.02, 0.05, 0.10\}$ on 60 routes/site (4,800 rollouts) | All 4 learned gates maintained significant superiority over both rules at every noise level (at $\sigma=0.10$, `budget_dp` vs. `queue_gate`: **+8.86** Cologne, **+2.62** Ingolstadt). |
| **Stage 32A** | `stage32a/baselines_and_ablations/` | 5 external classical baselines + 7 internal component ablations (18 arms, 3,480 rollouts) | On non-degenerate Ingolstadt, `budget_dp` crushed `MaxPressure` (+52.9–87.4 s/veh), `Fixed-Time` (+12.74), and `Base` (+5.43); internal ablations confirmed bidirectional pooling, $\lambda=2$, 18-dim features, and DP cuts. |
| **Stage 32B** | `stage32b/dqn_baseline/` | Matched-protocol Double-DQN (5,506 params, 3 seeds × 50 & 300 episodes; 2,100 train + 720 test rollouts) | 18-parameter `budget_dp` (306× fewer params, 5.7–7.0× fewer rollouts) beat `dqn_50ep` (**+22.54** / **+6.30**) and `dqn_300ep` (**+14.30** / **+6.77**) on both sites. |
