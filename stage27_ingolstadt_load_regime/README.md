# Stage 27 · Ingolstadt 拥堵负荷盲法校准与同预算闭环确认

本代码包用于执行 Stage 27（`ingolstadt_load_regime`），在**无 5 秒绿灯目标退化**的 RESCO `ingolstadt1` 路网上，检验高拥堵负荷下本地重训的有限切点预算模型（`retrain_budget_greedy`）能否稳定战胜强规则 `queue_gate`、在预设非劣界值（1.5 秒/车）内逼近全切点 `retrain_full_query`（节省 >=70% 查询量），并优于同查询预算的等距切点 `retrain_budget_even`。

## 三步预注册设计

1. **Step 1 · 盲法负荷校准（仅 `queue_gate`）**：在独立校准种子段（Formal 16 条：渐变 8 + 晚反转 8）上测试负荷网格 $N \in \{421, 505, 590, 675, 760\}$（若 760 仍 $>75\%$ 且清空则自动顺延一次至 $\{842, 926\}$）。在满足 1800 秒 100% 清空、0 传送、总碰撞 $\le 1$ 的档位中，自动锁定 600 秒到达率最接近 70% 的单一负荷 $N^*$。
2. **Step 2 · 本地 3 组独立训练与墙钟核算**：在 $N^*$ 下生成 3 组互不重叠的 8 条本地训练路线（每组 4 工况 × 2 方向），直接调用 `stage18/credit.js` 拟合 `retrain_full_query`、`retrain_budget_greedy`、`retrain_budget_even`（并存档 `retrain_budget_dp_audit`），同步记录精确查询量与每方法所需仿真的墙钟时间占比。
3. **Step 3 · 120 条全新反转路线闭环确认**：比较 6 个测试臂（`proposal`、`queue_gate`、原 421 辆冻结模型 `frozen_budget_greedy`、`retrain_full_query`、`retrain_budget_greedy`、`retrain_budget_even`），输出 10,000 次分层 bootstrap（含单侧 95% 非劣下界）、路线×训练批次二维联合重采样区间、分方向交互检验、零覆写/覆写相关性诊断，以及自动 `GO / PIVOT / STOP` 决策结论。

## 矩池云单条启动命令

将 `traffic_stage27_ingolstadt_load_regime.zip` 上传至 `/mnt/traffic_rl` 后，直接执行：

```bash
cd /mnt/traffic_rl && \
source /root/miniconda3/etc/profile.d/conda.sh && \
conda activate /root/miniconda3/envs/traffic_rl_clean && \
unzip -o traffic_stage27_ingolstadt_load_regime.zip && \
export SUMO_HOME="$PWD/runs/sumo_128_manylinux2014/sumo" && \
export SUMO_BINARY="$SUMO_HOME/bin/sumo" && \
python -u stage27_ingolstadt_load_regime/run.py --self-test && \
python -u stage27_ingolstadt_load_regime/run.py --smoke --workers 2 && \
python -u stage27_ingolstadt_load_regime/run.py --formal --workers 16 --resume
```

中断后重复运行最后一条 `--formal --workers 16 --resume` 即可从已完成缓存安全续跑。

## 主要输出文件（`runs/stage27/ingolstadt_load_regime/`）

- `calibration_summary.csv` / `selected_load.json`：盲法负荷校准表与最终锁定负荷 $N^*$
- `train_models.json` / `train_diagnostics.csv` / `wallclock.json`：3 组本地模型权重、开环重建误差、查询节省与仿真墙钟节省
- `paired_summary.csv`：主比较汇总（含双侧 95% CI、单侧 95% 非劣下界、二维重采样区间与去旗标均值）
- `orientation_summary.csv` / `override_diagnostics.csv`：分方向交互差与零覆写/覆写次数诊断
- `decision_verdict.json`：按预注册规则自动判定的 `GO_METHOD_PAPER` / `PIVOT_COARSE_BUDGET_PAPER` / `STOP_DIAGNOSTIC_PAPER` 结论
