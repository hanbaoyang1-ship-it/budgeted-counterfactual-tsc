# Stage 32B · 同协议标准 Double-DQN 基线（等预算 50 回合 vs 6 倍预算 300 回合）

本代码包在完全相同的 Stage 18 双控制器分歧接口（18 维实时特征、二元动作 `0=base / 1=proposal`、5 秒步长、5–60 秒硬绿界、3 秒黄灯+2 秒全红）下，训练标准两层 64 宽 **Double-DQN（5,506 参数，为本方法 18 参数的 306 倍）**，用于直接量化参数效率与仿真样本效率：

- **两档训练预算 × 3 个独立随机种子（每站 6 组，两站共 12 组并行训练）**：
  - **`dqn_50ep`（等仿真预算）**：50 个完整训练回合（与 `budget_dp` 的 43–53 次查询基本等算力），每回合使用独立采样的 `steady`/`bias`/`mid`/`gradual` 训练路线（对 DQN 严格友好，避免 8 路线记忆过拟合）。
  - **`dqn_300ep`（6 倍仿真预算）**：300 个完整训练回合（约为 `budget_dp` 仿真量的 6 倍，且超过 `full_query` 的 190–231 次全切点回放）。
- **无损 $J_{1800}$ 对齐奖励（SMDP 精确口径）**：相邻分歧步之间的奖励严格设为 $-\Delta C_k / 10$（含末次分歧至 1800 秒清空尾部的全部延误），最大化累积回报在数学上与最小化 $J_{1800}$ 完全一致；训练中当 `t >= 600` 且全车清空（`scheduled == arrived == N`）时精确早停（后续增量为 0），显著提速而不改变任何数值。
- **防中断续跑与自动总表**：训练每 25 回合自动保存原子检查点（模型 + 优化器 + `.npz` 经验回放池 + 随机数状态），评估逐路线原子缓存；跑完后自动读入 Stage 29 与 Stage 32A 归档，输出论文可直接引用的 **`master_efficiency_table.csv`**（汇总古典基线 + 规则 + DQN-50ep + DQN-300ep + Budget-DP + Full-Query 全阵容）。

## 算力预计（矩池云 16 核 CPU）

- 12 组 DQN 训练（6 组 300 回合 + 6 组 50 回合）在 12 个进程并发执行，最慢的 Ingolstadt 300 回合约 **13–15 分钟**；
- 720 次正式测试回放（2 站点 × 2 DQN 臂 × 3 种子 × 60 路线）在 16 核上约 **2–3 分钟**；
- **全程总耗时约 16–18 分钟**（纯 CPU，强制单进程 `torch.set_num_threads(1)`，无线程争抢）。

## 矩池云一键启动命令

将 `traffic_stage32b_dqn_baseline.zip` 上传至 `/mnt/traffic_rl` 后执行：

```bash
cd /mnt/traffic_rl && \
source /root/miniconda3/etc/profile.d/conda.sh && \
conda activate /root/miniconda3/envs/traffic_rl_clean && \
unzip -o traffic_stage32b_dqn_baseline.zip && \
export SUMO_HOME="$PWD/runs/sumo_128_manylinux2014/sumo" && \
export SUMO_BINARY="$SUMO_HOME/bin/sumo" && \
python -u stage32b_dqn_baseline/run.py --self-test && \
python -u stage32b_dqn_baseline/run.py --smoke --workers 2 && \
python -u stage32b_dqn_baseline/run.py --formal --workers 16 --resume
```

中断后重发最后一条 `--formal --workers 16 --resume` 即可从最近 25 回合训练检查点及测试缓存安全续跑。

## 主要输出文件（`runs/stage32b/dqn_baseline/`）

- `master_efficiency_table.csv`：论文终极效率总表（参数量、训练回放数、训练墙钟耗时、$J_{1800}$ 及相对 `queue_gate`/`dqn_50ep`/`dqn_300ep` 配对增益与 95% CI）
- `dqn_paired_summary.csv`：`budget_dp`/`full_query` vs `dqn_50ep`/`dqn_300ep` 及 `dqn_300ep` vs `dqn_50ep` 精确配对统计（含非对称二维路线×种子联合区间）
- `dqn_training_summary.csv` / `dqn_learning_curves.csv` / `dqn_seed_breakdown.csv`：DQN 训练耗时、逐回合学习曲线与分种子测试表现
