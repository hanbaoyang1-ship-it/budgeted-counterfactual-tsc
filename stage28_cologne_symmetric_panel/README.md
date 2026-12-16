# Stage 28 · Cologne 216 路线对称 6 臂补全（双站点对称拼图）

本代码包在 Stage 24 已锁定的 **216 条 Cologne 反转路线**（`gradual` 108 + `late` 108）上补跑 3 个缺失对照臂（共 648 次 1800 秒回放，16 核约 2–3 分钟）：

- `budget_even`：从 Stage 18 `label_horizon/cologne1` 同一 8 条训练路线与 190 次 1800 秒回放池精确拟合出的**同 43 次查询预算等距切点模型**（已验证与 `label_models.json` 中的 `both_greedy` / `both_dp` / `both_full` 在同一拟合管线下数值误差 $< 10^{-13}$）
- `proposal`：无覆写参考策略
- `queue_gate`：强规则队列门控（`x[10] < -0.10` 时覆写）

运行完成后自动校验并合并 Stage 24（`budget_greedy`、`compact`）与 Stage 25（`full_query`），生成完整的 **Cologne 6 臂对称报告**；若本地同时存在 Stage 27 结果目录（`runs/stage27/ingolstadt_load_regime/`），将自动生成 **`dual_site_symmetric_table.csv`** 汇总两站点完全对称的 5 臂配对结果与查询/墙钟节省。

## 矩池云单条启动命令

将 `traffic_stage28_cologne_symmetric_panel.zip` 上传到 `/mnt/traffic_rl` 后执行：

```bash
cd /mnt/traffic_rl && \
source /root/miniconda3/etc/profile.d/conda.sh && \
conda activate /root/miniconda3/envs/traffic_rl_clean && \
unzip -o traffic_stage28_cologne_symmetric_panel.zip && \
export SUMO_HOME="$PWD/runs/sumo_128_manylinux2014/sumo" && \
export SUMO_BINARY="$SUMO_HOME/bin/sumo" && \
python -u stage28_cologne_symmetric_panel/run.py --self-test && \
python -u stage28_cologne_symmetric_panel/run.py --smoke --workers 2 && \
python -u stage28_cologne_symmetric_panel/run.py --formal --workers 16 --resume
```

说明：
- `--smoke` 会在 Stage 24 的 4 条 smoke 路线上额外重跑 `budget_greedy` 并强制校验与 Stage 24 归档的逐项数值一致（$<10^{-11}$），通过后才进入正式实验。
- 若 Stage 24 或 Stage 25 结果不在默认路径（`runs/stage24/reversal_confirm`、`runs/stage25/full_query_check`），可通过 `--stage24-results`、`--stage25-results`、`--stage27-results` 指定路径。
