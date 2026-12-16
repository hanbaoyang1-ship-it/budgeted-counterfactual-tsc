# Stage 26 第二路口的本地预算筛选

使用原 Stage 18 大包在 Ingolstadt 已训练的两套冻结模型。`budget_greedy` 对应 56 次训练查询，`full_query` 对应 266 次，两者共享原来的 8 条本地训练路线。两套模型来自 900 秒标签归档，所用训练分支均在 900 秒内清空。筛选沿用 Stage 22 的 1800 秒终端成本。

复用 Stage 22 在 Ingolstadt 的 16 条反转路线。渐变反转与晚反转各 8 条，每类两个初始方向各 4 条。每条只补跑两个本地训练模型，共增加 32 次闭环仿真。原队列门控 `queue_gate`、即时门控 `compact` 和原策略 `proposal` 直接从已有结果配对。程序校验原路线哈希、SUMO 二进制、控制代码与冻结权重。

## 运行

保留原项目中的 `stage18/`、`stage24_reversal_confirm/`，以及 `runs/stage22/closed_loop/` 和 `runs/stage22/closed_loop_smoke/`。将压缩包放在 `/mnt/traffic_rl`。

```bash
cd /mnt/traffic_rl
conda activate /root/miniconda3/envs/traffic_rl_clean
unzip -n traffic_stage26_ingolstadt_screen.zip
export SUMO_HOME="$PWD/runs/sumo_128_manylinux2014/sumo"
export SUMO_BINARY="$SUMO_HOME/bin/sumo"

python -u stage26_ingolstadt_screen/run.py --smoke --workers 2 &&
python -u stage26_ingolstadt_screen/run.py --workers 4
```

冒烟使用已有 Stage 22 冒烟目录中的一条 Ingolstadt 路线，新跑两臂。正式筛选输出写入 `runs/stage26/ingolstadt_screen/`。中断后重发同一个命令即可继续。Stage 22 在其他位置时使用 `--stage22-results` 指定对应目录。

## 读结果

`paired_summary.csv` 先看 `profile=all` 和 `primary=1`，即低预算模型对原队列门控的差值。再看低预算对全量的差值，以及全量对队列门控的差值。正值表示前者耗时更短，以秒／计划发车车辆计。`paired_routes.csv` 保留逐路线的工况、方向与质量标记。`quality.json` 单列新仿真中的未清空、碰撞与传送。筛选阶段复用已看过的 Stage 22 面板，后续独立复验应冻结对照与指标并换全新路线。
