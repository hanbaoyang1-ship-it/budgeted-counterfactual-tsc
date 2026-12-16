# Stage 32A · 双站点外部经典交通基线对比与方法内部组件消融（零重训）

本代码包在同一 1800 秒全程代价 $J_{1800}$ 口径与双站点 60 条分层反转路线面板（`cologne1` 421 辆 / 1 批；`ingolstadt1` 760 辆 / 3 批）上，补齐期刊投稿所需的全部**外部经典交通基线**与**方法内部四维组件消融**（共 18 个控制臂，全部 44 套学习模型已离线精确拟合并通过 `<1e-12` 校验）：

## 18 个对比臂清单

- **6 个既有参考臂（自动从 `runs/stage29/budget_pareto/` 校验复用，0 次新仿真）**：
  - `proposal`、`queue_gate`、`full_query`（100%）、`budget_dp`（25% DP 主方法）、`budget_greedy`（25% 贪心）、`budget_even`（25% 等距）
- **5 个外部经典交通基线（共享 5 秒步长、5–60 秒硬绿界、3 秒黄灯+2 秒全红，共 600 次新仿真）**：
  - `base`：Stage 18 底层队列阈值参考规则本身
  - `fixed_time`：按各路网原生 `tlLogic` 绿灯时长对齐 5 秒网格循环（Cologne `[5]*8` 秒，Ingolstadt `[40, 5, 35]` 秒）
  - `actuated_gap`：经典间隙感应控制（归一化密度阈值 0.025，5–60 秒硬边界）
  - `max_pressure_cyclic`：同相位顺序约束下的最大压力控制（Varaiya 2013 入口排队压力）
  - `max_pressure_acyclic`：自由相位跳转最大压力控制（作为解除相位顺序约束的上界参照）
- **7 个同 25% 预算内部组件消融（零新训练仿真，共 1,680 次新测试仿真）**：
  - **方向性消融**：`f_dp`（仅正向反事实）、`r_dp`（仅反向反事实）、`agree`（正反向双模型一致才干预）
  - **估计器消融**：`both_dp_ls`（压缩分段岭回归）对比默认广播投影岭回归 `budget_dp`
  - **正则化敏感性**：`both_dp_lam02`（$\lambda=0.2$）、`both_dp_lam20`（$\lambda=20.0$）对比默认 $\lambda=2.0$
  - **特征子集消融**：`both_dp_compact7`（截距 + Stage 20 的 7 维紧凑特征）对比完整 18 维特征

正式模式自动复用 Stage 29 的 1,200 次回放，仅需新仿真 **2,280 次**（16 核约 **5–7 分钟**）。

## 矩池云一键启动命令

将 `traffic_stage32a_baselines_ablations.zip` 上传至 `/mnt/traffic_rl` 后执行：

```bash
cd /mnt/traffic_rl && \
source /root/miniconda3/etc/profile.d/conda.sh && \
conda activate /root/miniconda3/envs/traffic_rl_clean && \
unzip -o traffic_stage32a_baselines_ablations.zip && \
export SUMO_HOME="$PWD/runs/sumo_128_manylinux2014/sumo" && \
export SUMO_BINARY="$SUMO_HOME/bin/sumo" && \
python -u stage32a_baselines_ablations/run.py --self-test && \
python -u stage32a_baselines_ablations/run.py --smoke --workers 2 && \
python -u stage32a_baselines_ablations/run.py --formal --workers 16 --resume
```

## 主要输出文件（`runs/stage32a/baselines_and_ablations/`）

- `controller_summary.csv`：18 臂全指标汇总表（$J_{1800}$、600/900/1800 秒到达率、查询量、开环损失、覆写与切相次数、相对 `budget_dp` 差值）
- `external_baselines_paired.csv`：`budget_dp` / `budget_greedy` / `full_query` 相对 7 个外部及规则基线的配对统计表（含 95% CI 及 Ingolstadt 二维联合 CI）
- `internal_ablations_paired.csv`：按方向/估计器/正则化/特征分组的内部消融配对表
- `batch_breakdown.csv` / `quality.json`：分批次敏感性与零旗标审计
