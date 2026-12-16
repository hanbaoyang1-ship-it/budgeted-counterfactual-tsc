# Stage 29 · 双站点查询预算帕累托敏感性曲线（零重训）

本代码包在 `cologne1`（421 辆，1 组训练批次）与 `ingolstadt1`（760 辆，3 组独立训练批次）上，系统评测 **5 档查询预算 × 4 种切点选择策略**的闭环帕累托曲线（全部 56 套 18 维线性模型已基于既有 Stage 18/27 全切点缓存零重训精确拟合，并与原 `credit.js` 核验机器精度 `<1e-13`）：

- **5 档预算**：
  - `endpoint`（0 内部切点：Cologne 16/190 = 8.4%，Ingolstadt 16/231.3 = 6.9%）
  - `b10`（10% 前向预算：Cologne 27/190 = 14.2%，Ingolstadt 30.7/231.3 = 13.3%）
  - `b25`（Stage 18/27 主锚点：Cologne 43/190 = 22.6%，Ingolstadt 52.7/231.3 = 22.8%）
  - `b50`（50% 总内部切点：Cologne 103/190 = 54.2%，Ingolstadt 123.7/231.3 = 53.5%）
  - `full`（100% 全切点：Cologne 190，Ingolstadt 231.3）
- **4 种选点方法**：`random`、`even`、`greedy`、`dp`（外加 `proposal`、`queue_gate` 规则基线）。
- **测试面板**：两站点各取 60 条分层反转路线（`gradual`/`late` × 方向 0/1 每格 15 条，来自 Stage 24 / Stage 27 锁定路线并强制核验 SHA256）。
- **自动校验复用（Warm-Start）**：正式模式若检测到 `runs/stage28/cologne_symmetric_panel/` 与 `runs/stage27/ingolstadt_load_regime/` 且哈希完全一致，自动复用其中 960 次已完成干净回放，仅需新仿真 **2,640 次**（16 核约 6–9 分钟）。

## 矩池云一键启动命令

将 `traffic_stage29_budget_pareto.zip` 上传至 `/mnt/traffic_rl` 后执行：

```bash
cd /mnt/traffic_rl && \
source /root/miniconda3/etc/profile.d/conda.sh && \
conda activate /root/miniconda3/envs/traffic_rl_clean && \
unzip -o traffic_stage29_budget_pareto.zip && \
export SUMO_HOME="$PWD/runs/sumo_128_manylinux2014/sumo" && \
export SUMO_BINARY="$SUMO_HOME/bin/sumo" && \
python -u stage29_budget_pareto/run.py --self-test && \
python -u stage29_budget_pareto/run.py --smoke --workers 2 && \
python -u stage29_budget_pareto/run.py --formal --workers 16 --resume
```

说明：
- `--smoke` 会在两站点各 4 条路线上运行并强制校验 `b25_greedy`（batch 0）与 Stage 24 / Stage 27 归档逐项一致（误差 `<1e-11`），通过后再自动启动正式实验。
- 若 Stage 27 或 Stage 28 结果目录不在默认路径，可追加 `--stage27-results` / `--stage28-results` 指定；中断后重发最后一条 `--formal --workers 16 --resume` 即可从缓存秒级续跑。

## 主要输出文件（`runs/stage29/budget_pareto/`）

- `pareto_summary.csv`：双站点 × 16 臂完整开环/闭环帕累托总表（含查询数、真实仿真墙钟、设计损失、`score_mse`、$J_{1800}$、相对 `queue_gate`/`proposal`/`full`/同档 `even` 增益与 95% CI / 二维联合 CI）
- `pareto_paired_summary.csv`：各预算档内 `greedy`/`dp`/`even`/`random` 两两配对及相对 `full` 的精确配对统计表
- `pareto_batch_breakdown.csv`：逐训练批次开环重建误差与闭环代价对照表
- `quality.json`：两站点仿真总数、复用数、新跑数与质量旗标汇总
