# Stage 31 · 双站点传感器观测噪声鲁棒性消融（零重训）

本代码包在 `cologne1`（421 辆，1 组训练批次）与 `ingolstadt1`（760 辆，3 组独立训练批次）上，采用**配对公共随机数（Common Random Numbers, CRN）**向实时车道归一化密度与排队观测注入高斯噪声，检验 18 参数轻量线性门控相对固定规则与全量模型的抗噪鲁棒性：

- **4 档传感器观测噪声强度**：$\sigma \in \{0.00, 0.02, 0.05, 0.10\}$（`sigma_bps` $\in \{0, 200, 500, 1000\}$）。
  - 仅在 `Controller.choose()` 感知入口注入零均值高斯扰动，保持物理一致性约束 $0 \le q_{\text{obs}} \le d_{\text{obs}} \le 1$；底层 SUMO 车辆运行、发车/到达/碰撞/传送与 $J_{1800}$ 指标均为无偏真值。
  - 在同一路线、同一时间步与同一车道上，所有 6 个对比臂共享完全相同的随机噪声实现（严格配对 CRN）。
- **6 个评测臂**：`proposal`、`queue_gate`、`full_query`（100%）、**`budget_dp`**（25% 精确 DP）、`budget_greedy`（25% 贪心）、`budget_even`（25% 等距），在两站点各 60 条分层反转路线（`gradual`/`late` × 方向 0/1 每格 15 条）上评测。
- **自动复用干净基线（Warm-Start）**：正式模式若在默认路径检测到 `runs/stage29/budget_pareto/`（且哈希完全匹配），将自动复用全部 **1,200 次干净（$\sigma=0.00$）回放**（Cologne 360 次 + Ingolstadt 840 次），实际仅需新跑 3 档噪声共 **3,600 次回放**（16 核约 8–11 分钟）。

## 矩池云一键启动命令

将 `traffic_stage31_sensor_noise.zip` 上传至 `/mnt/traffic_rl` 后执行：

```bash
cd /mnt/traffic_rl && \
source /root/miniconda3/etc/profile.d/conda.sh && \
conda activate /root/miniconda3/envs/traffic_rl_clean && \
unzip -o traffic_stage31_sensor_noise.zip && \
export SUMO_HOME="$PWD/runs/sumo_128_manylinux2014/sumo" && \
export SUMO_BINARY="$SUMO_HOME/bin/sumo" && \
python -u stage31_sensor_noise/run.py --self-test && \
python -u stage31_sensor_noise/run.py --smoke --workers 2 && \
python -u stage31_sensor_noise/run.py --formal --workers 16 --resume
```

说明：
- `--smoke` 会在两站点各 4 条路线上运行并双重校验：① $\sigma=0.00$ 下 `budget_dp`（batch 0）与 Stage 29 归档误差 `<1e-11`；② $\sigma=0.10$ 确实对仿真轨迹产生有效扰动，全部通过后再启动正式实验。
- 若 Stage 27/28/29 归档不在默认路径，可追加 `--stage29-results` 等参数指定；中断重发最后一条 `--formal --workers 16 --resume` 即可从缓存秒级续跑。

## 主要输出文件（`runs/stage31/sensor_noise/`）

- `noise_controller_summary.csv`：双站点 × 4 档噪声 × 6 臂均值代价、相对干净环境（$\sigma=0$）的配对退化幅度 `degradation_vs_clean_1800` 及 95% CI
- `noise_paired_summary.csv`：各噪声水平下 6 臂两两配对增益、95% CI 及 Ingolstadt 路线×训练批二维联合区间
- `quality.json`：两站点仿真总数、复用数、新跑数与质量旗标汇总
