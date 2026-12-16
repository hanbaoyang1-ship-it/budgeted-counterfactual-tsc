# Stage 18｜在有限仿真预算下估计策略干预价值

这是研究原型。当前在 JS 引擎中验证过核心算法并跑过两个合成任务。Python、Bash 和真实 SUMO 接口需要在服务器上先做冒烟测试。结果只用于仿真研究，不能用作现场配时方案。

## 在矩池云使用

将 stage18 文件夹放在 /mnt/traffic_rl 下，与 stage14、stage17_site_matched_queue 同级。保持原项目和原结果不变。压缩包不含第三方路网和 SUMO。已有两个路网时无需另行下载。

    cd /mnt/traffic_rl
    conda activate /root/miniconda3/envs/traffic_rl_clean
    export SUMO_HOME="$PWD/runs/sumo_128_manylinux2014/sumo"
    export SUMO_BINARY="$SUMO_HOME/bin/sumo"
    bash stage18/launch.sh test
    WORKERS=2 bash stage18/launch.sh smoke

test 会检查核心和两个小任务，无需 SUMO。优先使用现有 Node 18 或更新版本。没有 Node 时自动把 quickjs 1.19.4 安装到项目下 runs/stage18/runtime，不改动原环境。需要 Python 3.10，SUMO 1.28.0 及其 tools 目录中的 traci。用 CPU 即可，训练核心是矩阵求解和动态规划，无需 Torch。若 --version 报 signal 11，先排查实例，启动器不切换 SUMO 版本。

如只想先试科隆，执行 SITES=cologne1 WORKERS=2 bash stage18/launch.sh smoke。检查 stage14/assets/cologne1.net.xml 与 stage17_site_matched_queue/assets/ 下的 ingolstadt1.net.xml。路径不同时，用独立入口指定 --net。

    export PYTHONPATH="$PWD/runs/stage18/runtime:$PYTHONPATH"
    python -u stage18/run.py runtime --site ingolstadt1 --net /path/to/ingolstadt1.net.xml
    python -u stage18/run.py sumo --site ingolstadt1 --net /path/to/ingolstadt1.net.xml --smoke --workers 2

runtime 只查版本、路网解析和核心。smoke 才启动 TraCI，含 3 条训练路线和 4 条测试路线，每个路口各自执行。无分歧会停止，无可查询的内部点时检查 design.json 的 B。代码在每条轨迹统一运行至 900 秒，每次重跑从 0 秒开始。同一目录不要并发启动两个主程序。默认校验源码、配置和输入文件，完成的 JSON 自动复用。修改参数或版本后指定新的 --out。

## 依次进行，避免一次投入全部算力

1. bash stage18/launch.sh toy 重现附带的单向与双向参考实验。以参考表核对方向和数值，跨引擎浮点平局可能不同。
2. WORKERS=4 bash stage18/launch.sh audit 在两个几何上各做 8 条训练路线全量分支审计、16 条测试路线。独立 seed 777，仅用于开发。先看 quality.json、compute.json、diagnostics.csv 和 paired.csv。检查 B>0、前缀一致、是否有碰撞、传送、未清空车辆，再看 horizon_audit.csv。这个文件仅在有相邻切点观测时生成。只用 --full 讨论普遍比例。
3. 若全量模型相对基准和候选都没有潜力，暂停昂贵正式实验，检查状态信息、分歧过少及训练分布。若优化结果只体现在分数误差，报告为估计问题。
4. SEEDS=17 WORKERS=6 bash stage18/launch.sh formal 先跑一组。完整命令 WORKERS=6 bash stage18/launch.sh formal 默认 17、34、51、68、85。各路口各种子 32 条训练、4×12 条测试。测试结果看过后改动协议，应换一批独立种子。每个种子改变训练和测试路线。
5. WORKERS=6 bash stage18/launch.sh cost 仅收集双向 DP 切点，在 17 号种子测实际重跑数。普通对比实验共享各方法切点的并集。--full 会跑全部。不能用节省的内部查询比例替代端到端加速比。训练耗时应另计两个端点、特征、DP 开销、并行度和测试时间。
6. WORKERS=6 bash stage18/launch.sh transfer 在两地正式训练后双向原样转移门控模型。只改变底层路网和由其生成的规则参数，不用目标测试结果调整阈值。与本地模型复用同一目标测试集，不能当作额外独立样本。
7. python stage18/report.py runs/stage18/sumo/cologne1_demand_* 汇总一处路口的多个种子。替换为 ingolstadt1_demand_* 得到另一张表。先重采样种子，再采样种子内的配对路线。区间未做多重校正。双向迁移分别汇总两个方向。

## 交通实验的边界

新协议使用 Stage 14 / 17 的两张单路口路网几何，自行从受控且乘用车可通过的相邻边生成合成需求。421 辆车在前 600 秒按计划发车，最后 300 秒继续运行。仅使用进出两条边，入口朝向按几何估算，未使用实测流量。每 5 秒决策，同一循环顺序、基于原相位时长的滚动目标、目标上下 15 秒内选择，5 至 60 秒绿灯范围，3 秒黄灯和 2 秒全红。这里重新实现控制接口，未调用旧版教师、学生权重或 Stage 17 的服务保护。新旧数值不能直接拼表。

base 是队列阈值规则，proposal 是当前和下一相位的排队与占有量组合规则，--proposal rolling 改为滚动配时。训练使用 steady、bias、mid、gradual，测试使用 steady、gradual、late、pulse。600 秒之后全部回到队列规则。仅在规则意见不一致时干预。反向分支在分歧处先遵从队列，再切到候选。完整回放只要求种子、路线与分歧前缀相同，分叉后 SUMO 内部随机调用顺序可能改变。没有实车或真实因果识别结论。

cost 为每秒按计划应已发车数减去已到达数的差值总和除以 421，量纲为秒/车，含尚未入网的等待和行驶时间。900 秒未清空时右删失。arrival600、arrival900 为完成比例，越高越好，delta 为方法减参照。旧实验的 mean_observed_wait_seconds 定义不同。发生碰撞、传送或未清空时在 quality.json 查原始记录，报告敏感性分析，不得只剔除不利策略。

## 主要文件

- credit.js 实现选点、拟合、两组合成仿真、穷举与预算测试。也可直接 node stage18/credit.js tests。
- run.py 提供命令行与 Node / QuickJS 桥接。traffic.py 负责 SUMO。report.py 是配对分析。
- METHOD.md 给出定义、可证性质、反例和研究边界。reference.csv 为本次实际运行的汇总，均值按五个独立种子等权。bi_seeds.csv 为双向主比较的分种子记录。它们不含 SUMO 数据。
- design.json 记录切点与各方法预算。train_costs.csv 记录训练端点及分支。compute.json 记录实际并集开销。models.json 含系数。diagnostics.csv 的 score_mse 仅在 --full 下可得。cache 保留逐秒汇总后的五秒曲线和分歧特征。paired.csv 是单种子未校正的路线配对 bootstrap。
- 如需自行替换候选，改 Controller.choose 的 offer，保证分歧以外两者完全相同，且任何上线特征都不可读取未来。另建目录保存版本。

## 参考实验

synthetic 训练 32 条、同分布与变分布各测试 128 条。基础种子 170000、340000、510000、680000、850000，预算为 0.1、0.25、0.5。双向探索将种子各增加 1000000，使用 0.25。每组 T=96。均固定 λ=2。不同预算复用测试轨迹。dispatch 的任务是将作业分派给带切换开销的两台异构机器，代价为平均完成时长。inventory 是常规订货加紧急小批补货，代价为每期缺货、库存和补货费用。两者为自制合成任务。双向方法是在观察初版结果后加入的探索，不构成预注册验证。

当前证据不足以声称整体控制性能领先。25% 表示按正向可用内部切点数计算的目标预算，另计所有端点。双向实际预算还受反向容量约束。score_mse 对照同方向全量分支拟合在训练特征上的分数，仅反映重建误差。比较终端成本时要同时报告 base、proposal、even、greedy、dp、区间回归和 full。full 是全切点训练的参考，不保证闭环最优。
