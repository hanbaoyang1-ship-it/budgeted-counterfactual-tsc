# 面向交通流分布变化的预算化双向反事实轻量信号门控（开源代码与实验归档）

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)
[![SUMO 1.28.0](https://img.shields.io/badge/SUMO-1.28.0-0F766E.svg)](https://eclipse.dev/sumo/)
[![English README](https://img.shields.io/badge/README-English-2563EB.svg)](README.md)

本仓库包含《面向交通流分布变化的轻量化强化学习交通信号控制方法研究》（四川大学软件工程辅修毕业设计及相关期刊投稿）的**完整可复现源码、冻结模型权重、出版级论文图表以及 Stage 18–32B 全量正式实验汇总归档**。

<p align="center">
  <img src="figures/method_framework_zh.png" alt="预算化双向反事实轻量信号门控框架图" width="100%"/>
</p>

---

## 核心研究贡献

1. **极致轻量化在线部署（仅 18 参数，相对 DQN 压缩 306 倍）**：在固定相序与硬绿带安全护栏内，在线推理仅在双规则分歧时刻执行一次 18 维线性点积（$s_t = w^{*\top}x_t$，18 次乘加运算），无需未来车流信息与神经网络推理。
2. **离线两层精确动态规划选点（节省 77% 查询量与真实仿真墙钟）**：仅凭 $2L=16$ 次共享端点回放提取的双向设计矩阵 $X$，在读取内部标签前精确求解最坏情况分数重建风险 $\min_{P \in \mathcal{P}_B}\Vert H(I-P)\Vert_F^2$，将反事实仿真查询从 `190 -> 43`（Cologne，**−77.4%**）与 `231.3 -> 52.7`（Ingolstadt，**−77.2%**）大幅压低，求解仅耗时 **0.55 秒**，实测仿真墙钟节省 **75.4%–77.3%**。
3. **双站点稳健超越强规则与 6 倍预算 Double-DQN**：在统一 1800 秒清空全程代价 $J_{1800}$（秒/计划车辆）与 10,000 次分层配对 bootstrap 检验下：
   - 显著优于强队列门控 `queue_gate`（Cologne **+12.30** 秒/车、Ingolstadt **+2.95** 秒/车）与参考策略 `proposal`（**+6.88** / **+5.10**）。
   - 显著优于同协议 **Double-DQN**（5,506 参数）的等预算 50 回合版本（**+22.54** / **+6.30**）以及 5.7–7.0 倍预算的 300 回合版本（**+14.30** / **+6.77**）。
4. **全工况不劣化与抗传感器噪声鲁棒性**：在 240 条全新非反转路线（`steady` 与 `pulse`）上达成 **24/24 项预注册不劣化检验 100% 通过**（0 项严重劣化）；在高达 $\sigma=0.10$ 的配对高斯传感器观测噪声下依然稳定保持对全部规则基线的显著优势。

---

## 仓库目录结构

- `stage18/`：核心双向反事实选点与投影岭回归引擎（`credit.js`、`METHOD.md`、`traffic.py`、`stage18_label_horizon.py`）
- `stage26_ingolstadt_screen/`：Ingolstadt 轻负荷（421 辆）筛选脚本与边界诊断
- `stage27_ingolstadt_load_regime/`：Ingolstadt 盲法拥堵负荷校准（$N^*=760$）与 3 批次本地确认
- `stage28_cologne_symmetric_panel/`：Cologne 216 条反转路线 6 臂对称补全与双站点总表
- `stage29_budget_pareto/`：5 档查询预算 × 4 种切点算法（`dp`/`greedy`/`even`/`random`）帕累托敏感性实验
- `stage30_nonreversal_no_harm/`：`steady` 与 `pulse` 非反转工况 240 条新路线不劣化泛化检验
- `stage31_sensor_noise/`：配对公共随机数（CRN）传感器高斯噪声鲁棒性消融（$\sigma \in \{0.00, 0.02, 0.05, 0.10\}$）
- `stage32a_baselines_ablations/`：5 个外部经典交通基线（`fixed_time`、`base`、`actuated_gap`、`max_pressure`）+ 7 个内部四维组件消融
- `stage32b_dqn_baseline/`：同协议标准 Double-DQN（50ep & 300ep × 3 随机种子）与终极效率总表
- `results/`：Stage 18–32B 全部正式实验的精选 CSV/JSON 汇总表与质量审计清单（已剔除大体积临时缓存）
- `figures/`：中英文高清 300 DPI 方法架构图（PNG + 矢量 PDF）与全部实验结果图
- `scripts/`：零 SUMO 离线完整性自检脚本 `verify_repo.py` 与全流程复现脚本 `reproduce_all.sh`

---

## 快速验证与复现

### 1. 零 SUMO 离线完整性自检（几秒内完成）

```bash
pip install -r requirements.txt
python scripts/verify_repo.py
```

该命令会自动执行 Stage 27 / 29 / 30 / 31 / 32A / 32B 的全部 `--self-test`（核验模型维度、路线 XML 逐字节一致性、种子零重叠、传感器噪声物理钳位、外部控制器逻辑、PyTorch Double-DQN 合成收敛与断点检查点），并校验 `results/` 下所有正式实验结果表。

### 2. 完整 SUMO 仿真复现

1. 配置 **Eclipse SUMO 1.28.0** 环境变量（`SUMO_HOME`、`SUMO_BINARY`）；
2. 从开源基准 [RESCO](https://github.com/jault/RESCO) 获取 `cologne1.net.xml` 与 `ingolstadt1.net.xml` 放入 `assets/` 目录（SHA256 核验值见 [`assets/README.md`](assets/README.md)）；
3. 一键运行或按阶段执行：
   ```bash
   WORKERS=16 bash scripts/reproduce_all.sh
   ```

所有阶段均内置原子缓存和 `--resume` 断点续跑，中断后重发相同命令即可安全继续。
