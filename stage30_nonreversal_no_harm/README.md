# Stage 30 · 双站点非反转工况（`steady` & `pulse`）“不劣化”泛化检验（零重训）

本代码包在 `cologne1`（421 辆，1 组训练批次）与 `ingolstadt1`（760 辆，3 组独立训练批次）上，检验已冻结的 6 个控制臂在未参与反转确认的 **`steady`（平稳均衡流）** 与 **`pulse`（短时流量脉冲）** 工况下是否保持安全“不劣化（No-Harm）”泛化：

- **6 个评测臂**：`proposal`、`queue_gate`、`full_query`（100% 全切点）、**`budget_dp`**（Stage 29 表现最稳的 25% 精确 DP 模型）、`budget_greedy`（25% 贪心模型）、`budget_even`（25% 等距基线）。
- **全新零重叠测试面板**：
  - 正式模式每站生成 **120 条全新非反转路线**（`steady` 60 条 + `pulse` 60 条，按 `profile × orientation` 每格 30 条分层），种子段 `301000000+`（Cologne）与 `302000000+`（Ingolstadt），已强制校验与 Stage 18–29 全部 428 个历史种子严格零重叠。
  - 总正式仿真量 **2,400 次**（Cologne 720 次 + Ingolstadt 1,680 次），16 核 CPU 约 **5–8 分钟**。
- **预注册不劣化判定（No-Harm Margin = 1.5 秒/车）**：
  - 在 `all`、`steady`、`pulse` 上分别以 10,000 次分层配对 bootstrap（含 Ingolstadt 路线×训练批二维联合重采样）检验 `budget_dp` 与 `budget_greedy` 相对 `queue_gate`、`proposal`、`full_query`、`budget_even` 的收益，自动判定 `SUPERIOR` / `NO_HARM_PASS` / `BORDERLINE` / `SEVERE_HARM`。
- **自动拼装 4 工况总表**：若服务器上存在 Stage 27/28/29 正式归档，将自动校验哈希并输出 **`four_regime_matrix.csv`**（一次性汇总 `gradual`、`late`、`steady`、`pulse` 全部 4 类工况 × 6 臂）。

## 矩池云一键启动命令

将 `traffic_stage30_nonreversal_no_harm.zip` 上传至 `/mnt/traffic_rl` 后执行：

```bash
cd /mnt/traffic_rl && \
source /root/miniconda3/etc/profile.d/conda.sh && \
conda activate /root/miniconda3/envs/traffic_rl_clean && \
unzip -o traffic_stage30_nonreversal_no_harm.zip && \
export SUMO_HOME="$PWD/runs/sumo_128_manylinux2014/sumo" && \
export SUMO_BINARY="$SUMO_HOME/bin/sumo" && \
python -u stage30_nonreversal_no_harm/run.py --self-test && \
python -u stage30_nonreversal_no_harm/run.py --smoke --workers 2 && \
python -u stage30_nonreversal_no_harm/run.py --formal --workers 16 --resume
```

说明：
- `--smoke` 除评测每站 4 条全新非反转路线外，还会重跑 `budget_dp`（batch 0）在 Stage 29 的 4 条校验路线上并强制断言误差 `<1e-11`，确认仿真环境零偏差后再自动进入正式实验。
- 若 Stage 27/28/29 结果不在默认路径，可追加 `--stage27-results` / `--stage28-results` / `--stage29-results` 指定；中断重发最后一条 `--formal --workers 16 --resume` 即可从缓存秒级续跑。

## 主要输出文件（`runs/stage30/nonreversal_no_harm/`）

- `no_harm_summary.csv`：`budget_dp` 与 `budget_greedy` 在 `all`/`steady`/`pulse` 上的不劣化判定总表（含单侧 95% 下界与二维联合下界）
- `controller_summary.csv` / `paired_summary.csv`：双站点 6 臂均值与全量两两配对统计
- `four_regime_matrix.csv`：自动合并 Stage 27/28/29/30 的 4 类交通流工况全矩阵（可直接制表入论文）
- `worst_routes_no_harm.csv` / `batch_breakdown.csv` / `quality.json`：尾部最差路线、分批次敏感性与质量旗标审计
