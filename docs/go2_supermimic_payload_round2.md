# Go2 SuperMimic 在线载荷辨识第二轮实验报告

日期：2026-11-26

仓库：quadruped_lab-main

实验目录：[logs/round2/go2_payload_20261125](/home/a/文档/supermimic-go2/quadruped_lab-main/logs/round2/go2_payload_20261125)

参考方案：[Go2-SuperMimic-Round2-Experiment-Plan.pdf](/home/a/文档/supermimic-go2/quadruped_lab-main/docs/Go2-SuperMimic-Round2-Experiment-Plan.pdf)

## 1. 实验范围和执行顺序

本轮严格沿用第一轮的质量变化定义。每个事件只修改 MuJoCo/Warp 中 robot/base 的 body_mass，没有改变质心、惯量、负载安装几何，也没有进行真实机器人测试。播放器保留原 checkpoint 对应的启动域随机化物理，评测 episode seed 与 physics seed 分开记录。

实际执行了以下阶段。

1. 复跑第一轮 0→5 kg 和 5→0 kg，使用 16 环境、5 个 seed、8 s、150 步阶跃和 0.5 m/s 指令。
2. 从稳定质量条件策略采集行走快照，固定 20 帧历史和已发的 4 条低层目标，再从同一状态分叉不同质量。
3. 训练 3 个独立 seed 的第二轮世界模型，比较 reset 配对、256 对行走配对、1024 对行走配对和去掉配对损失的消融。
4. 重建 B/C 的零步和中间 checkpoint，检查输入映射与闭环退化点。
5. 用 96 个同起点正负动作扰动探针做 1/2/4/8/32 步真实仿真与可微想象对拍。
6. 在固定 carrier 日志上校准在线滤波器并执行盲测。另训练四步、真实质量输入、无 critic bootstrap 的有界残差 B 策略，并单独评测。

完整入口和配置见 [run_go2_payload_round2.py](/home/a/文档/supermimic-go2/quadruped_lab-main/scripts/run_go2_payload_round2.py) 和 [go2_supermimic_payload_round2.json](/home/a/文档/supermimic-go2/quadruped_lab-main/configs/go2_supermimic_payload_round2.json)。

## 2. 可复现命令

~~~~bash
uv run --no-sync python scripts/run_go2_payload_round2.py collect --output-dir logs/round2/go2_payload_20261125 --device cpu
uv run --no-sync python scripts/run_go2_payload_round2.py fit --output-dir logs/round2/go2_payload_20261125 --device cuda:0
uv run --no-sync python scripts/run_go2_payload_round2.py baseline --output-dir logs/round2/go2_payload_20261125 --device cuda:0
uv run --no-sync python scripts/run_go2_payload_round2.py legacy-curve --output-dir logs/round2/go2_payload_20261125 --device cuda:0
uv run --no-sync python scripts/run_go2_payload_round2.py calibrate --output-dir logs/round2/go2_payload_20261125 --device cuda:0
uv run --no-sync python scripts/run_go2_payload_round2.py blind --output-dir logs/round2/go2_payload_20261125 --device cuda:0
uv run --no-sync python scripts/evaluate_go2_payload_round2_residual.py --output-dir logs/round2/go2_payload_20261125 --device cuda:0
uv run --no-sync python scripts/run_go2_payload_round2.py summarize --output-dir logs/round2/go2_payload_20261125 --device cpu
uv run --no-sync python tools/plot_go2_payload_round2.py
~~~~

## 3. 数据采集和世界模型训练

扩充数据集包含 11,897 个普通四步窗口、1,024 个质量配对窗口和 96 个动作扰动窗口，来自 32 条独立母轨迹，覆盖直行、变速、轻微转向、支撑相和接触转换。每个分叉复制积分状态、执行器延时队列和随机流。同质量分叉观测最大绝对误差为 0，306 个质量与母轨迹相同的分叉也逐元素一致。数据和 QA 见 [walking_seed310_1024.pt](/home/a/文档/supermimic-go2/quadruped_lab-main/logs/round2/go2_payload_20261125/walking_data/walking_seed310_1024.pt) 和 [walking_seed310_1024.json](/home/a/文档/supermimic-go2/quadruped_lab-main/logs/round2/go2_payload_20261125/walking_data/walking_seed310_1024.json)。

每个世界模型训练了 600.03 s，使用 seed 31、43、59。请求 2,500 次更新，实际每个模型完成 11,663 次更新。三套模型均通过开发集常规观测和结构预测门槛，锁定 walking256 变体。结果和分区见 [training_summary.json](/home/a/文档/supermimic-go2/quadruped_lab-main/logs/round2/go2_payload_20261125/world_model/training_summary.json)。

| 模型 | 观测 RMSE | 配对 RMSE | 单窗口质量网格 MAE | 聚合六窗 MAE | JVP/仿真差分方向余弦 |
|---|---:|---:|---:|---:|---:|
| 第一轮模型 | 0.3969 | 0.1927 | 2.3615 kg | 1.6317 kg | 0.1993 |
| 第二轮 s31 | 0.3621 | 0.2466 | 1.2176 kg | 0.4449 kg | 0.1310 |
| 第二轮 s43 | 0.3670 | 0.2367 | 1.1800 kg | 0.4503 kg | 0.1350 |
| 第二轮 s59 | 0.3638 | 0.2451 | 1.2547 kg | 0.5027 kg | 0.1180 |

第二轮改善了质量网格定位和观测 RMSE，但 JVP 与独立仿真差分的方向一致性仍弱，三次训练没有都超过控制梯度晋级门槛。锁定盲测见 [world_model_blind.json](/home/a/文档/supermimic-go2/quadruped_lab-main/logs/round2/go2_payload_20261125/world_model/world_model_blind.json)。

![世界模型盲测质量指标](/home/a/文档/supermimic-go2/quadruped_lab-main/logs/round2/go2_payload_20261125/figures/blind_world_model_quality.png)

## 4. B/C 退化和短时控制梯度

B/C 重建分别运行 676.63 s 和 620.94 s，保存了 0、10、100、300/1000、3869、7739 等 checkpoint。B0 在相同历史输入上的 FP32 action 最大绝对差为 7.2e-7，满足 1e-5 对拍门槛。但从独立同 seed 仿真初态开始，B0 的动作在第 3 个控制步开始偏离，20 步内低层目标最大差约 0.079 rad。权重映射通过了对拍，整段 rollout 仍存在初始状态或历史构造差异，不能把 B0 rollout 差异直接归因于权重复制。

| 视界 | 第一轮方向一致率 | s31 一致率 | s31 95% 区间 | s43 95% 区间 | s59 95% 区间 | s31 roll RMSE |
|---|---:|---:|---:|---:|---:|---:|
| 1 步 | 55.2% | 54.2% | 44.3–64.8% | 46.7–70.2% | 43.7–65.2% | 0.31° |
| 2 步 | 59.4% | 62.5% | 53.8–71.8% | 56.5–73.0% | 57.0–76.7% | 0.60° |
| 4 步 | 62.5% | 61.5% | 51.0–71.9% | 47.1–65.2% | 44.9–63.9% | 1.18° |
| 8 步 | 63.5% | 54.2% | 45.2–63.5% | 47.3–65.6% | 43.3–61.7% | 2.35° |
| 32 步 | 50.0% | 41.7% | 31.6–51.5% | 44.9–65.6% | 31.3–52.0% | 14.48° |

s31 的四步下置信界刚好超过 0.50，因此只对 s31 执行受限残差 B 训练。s43 和 s59 没有通过该门槛。32 步想象存在姿态漂移和约 52% 腿接触错判，不再把长视界价值 bootstrap 作为本轮候选目标。详细结果见 [control_model](/home/a/文档/supermimic-go2/quadruped_lab-main/logs/round2/go2_payload_20261125/control_model) 和 [control_rollout](/home/a/文档/supermimic-go2/quadruped_lab-main/logs/round2/go2_payload_20261125/control_rollout)。

![动作梯度门控](/home/a/文档/supermimic-go2/quadruped_lab-main/logs/round2/go2_payload_20261125/figures/control_gradient_gate.png)

## 5. 第一轮复跑

原始第一轮日志的正向 0→5 kg world model 相对固定 0 kg 的速度 RMSE 改善约 5.2%。本轮同协议复跑得到固定 0 kg 0.1762 m/s，旧 world model 0.1718 m/s，改善 2.5%。反向 5→0 kg 得到固定 0 kg 0.2041 m/s，旧 world model 0.2047 m/s，变化为 +0.29%。因此本轮不把上一轮的 5.2% 写成复现实测结果。旧入口逐回合文件见 [reproduce_forward/evaluation.json](/home/a/文档/supermimic-go2/quadruped_lab-main/logs/round2/go2_payload_20261125/reproduce_forward/evaluation.json) 和 [reproduce_reverse/evaluation.json](/home/a/文档/supermimic-go2/quadruped_lab-main/logs/round2/go2_payload_20261125/reproduce_reverse/evaluation.json)。

同一新 evaluator 的 80 个回合逐环境统计在 [episode_metrics.csv](/home/a/文档/supermimic-go2/quadruped_lab-main/logs/round2/go2_payload_20261125/episode_metrics.csv)。新 evaluator 保存 T+1 个动作边界，旧入口数字仍以 evaluation.json 为准，新统计用于同口径配对和失败分母。

## 6. 在线辨识盲测

校准集为 local_low_q，过程噪声 0.02 kg²，单窗最大步长 1 kg，后验方差下限 0.25 kg²。三套世界模型均选择该配置。CPU/CUDA FP32 对拍最大差异为预测 4.9e-6、质量 JVP 3.5e-6、后验均值 8.4e-7、动作 7.2e-7，且全为有限值。对拍文件见 [fp32_parity_s31.json](/home/a/文档/supermimic-go2/quadruped_lab-main/logs/round2/go2_payload_20261125/blind/fp32_parity_s31.json)。

每个盲测场景使用 4 个 seed、16 个环境，失败环境保留在分母。估计器只读取传感历史和已发低层目标，不读取真实质量。

| 工况 | 策略输入 | 回合数 | 速度 RMSE | post 质量 MAE | 95% 区间覆盖率 | 平均区间宽度 | 1 s 确认率 | 2 s 确认率 | 失败率 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0→5 kg | 固定 0 | 64 | 0.1837 | 5.00 kg | — | — | 0 | 0 | 0 |
| 0→5 kg | GRU | 64 | 0.1826 | 0.742 kg | — | — | 34.4% | 62.5% | 0 |
| 0→5 kg | 第一轮 WM | 64 | 0.1791 | 0.955 kg | 90.7% | 3.55 kg | 15.6% | 51.6% | 0 |
| 0→5 kg | 第二轮 WM，三模型合并 | 192 | 0.1803 | 1.030 kg | 78.3% | 2.48 kg | 4.2% | 61.5% | 0 |
| 5→0 kg | 固定 0 | 64 | 0.1961 | 0.00 kg | — | — | — | — | 0 |
| 5→0 kg | GRU | 64 | 0.1954 | 0.646 kg | — | — | — | — | 0 |
| 5→0 kg | 第一轮 WM | 64 | 0.1957 | 0.937 kg | 75.2% | 3.34 kg | — | — | 0 |
| 5→0 kg | 第二轮 WM，三模型合并 | 192 | 0.1956 | 1.167 kg | 59.7% | 2.34 kg | — | — | 0 |

卸载阶段固定 0 kg 因目标本身为 0，不能作为辨识成功证明。第二轮无条件卸载成功为 138/192，条件成功为 61/162（2 s）。加载质量 MAE 没有优于 GRU 和第一轮模型，加载 1 s 确认率也较低。在 85 N 侧推恒载工况中，第二轮三个模型的两连续窗口质量误报率为 87.5–95.3%，高于方案目标 10%。低摩擦和额外延迟工况的误报率也明显偏高，逐 seed 统计见实验目录的 episode_metrics.csv。

![盲测质量估计](/home/a/文档/supermimic-go2/quadruped_lab-main/logs/round2/go2_payload_20261125/figures/mass_estimate_blind_replay.png)

![闭环速度对照](/home/a/文档/supermimic-go2/quadruped_lab-main/logs/round2/go2_payload_20261125/figures/blind_closed_loop_speed.png)

## 7. 残差 B 策略

残差训练实际运行 600.06 s，完成 9,453 次更新，使用 53 个训练 probe 和 10 个独立开发 probe。它冻结原始五帧 teacher，只输出 10% 归一化动作范围内的零初始化修正，使用 4 步视界、真实训练质量和无 critic bootstrap。训练权重和日志见 [residual_B](/home/a/文档/supermimic-go2/quadruped_lab-main/logs/round2/go2_payload_20261125/residual_B)。

0→5 kg 盲测中，残差固定输入速度 RMSE 0.0965 m/s，oracle 0.0964 m/s，在线辨识 0.0965 m/s，三者都没有失败。残差载体的控制表现优于质量条件 payload actor，但不能归因于第二轮辨识，因为 residual B 训练阶段使用了真实质量。在线版本的 post 质量 MAE 为 1.64 kg，2 s 确认率只有 9.4%，因此它是冻结原策略加小残差的控制载体证据，不是无真实标签部署成功。

## 8. 结论和停止条件

- **质量是否辨得准**：没有达到方案主验收。第二轮模型的质量网格定位和普通观测 RMSE 优于第一轮，但盲测质量 MAE、1 s 确认率、卸载条件成功率和恒载误报未达门槛。
- **策略能否利用它**：原质量条件 payload actor 中，第二轮模型相对固定输入的闭环速度配对区间跨过 0，控制收益没有被验证。残差 B 的真实质量结果不能替代在线辨识证据。
- **是否晋级固定支架 COM/惯量实验**：不晋级。当前标量质量辨识和闭环收益门槛没有通过，固定支架实验按方案暂缓。
- **失败证据是否保存**：已保存。包括 96 个探针、三 seed 世界模型盲测、四个闭环 blind seed、B/C checkpoint、固定日志回放、CPU/CUDA 对拍和长训练日志。报告没有把失败分支写成成功。

## 9. 代码、测试和版本

实验实现提交为 commit 7ae66a8。

主要新增模块如下。

- [payload_round2_data.py](/home/a/文档/supermimic-go2/quadruped_lab-main/src/tasks/locomotion/go2_supermimic/rl/payload_round2_data.py)：同起点状态复制、质量分叉和扰动探针。
- [payload_round2_model.py](/home/a/文档/supermimic-go2/quadruped_lab-main/src/tasks/locomotion/go2_supermimic/rl/payload_round2_model.py)：配对质量响应模型、JVP/有限差分、质量网格和分区选模。
- [payload_round2_eval.py](/home/a/文档/supermimic-go2/quadruped_lab-main/src/tasks/locomotion/go2_supermimic/rl/payload_round2_eval.py)：T+1 边界、固定日志回放、接触、失败和计时记录。
- [payload_round2_metrics.py](/home/a/文档/supermimic-go2/quadruped_lab-main/src/tasks/locomotion/go2_supermimic/rl/payload_round2_metrics.py)：逐回合指标、全分母和分层 bootstrap。
- [payload_round2_filter.py](/home/a/文档/supermimic-go2/quadruped_lab-main/src/tasks/locomotion/go2_supermimic/rl/payload_round2_filter.py)：第二轮在线质量滤波器。
- [payload_round2_control.py](/home/a/文档/supermimic-go2/quadruped_lab-main/src/tasks/locomotion/go2_supermimic/rl/payload_round2_control.py)：短时想象、奖励方向诊断和有界残差 Actor。
- [train_go2_payload_round2_residual.py](/home/a/文档/supermimic-go2/quadruped_lab-main/scripts/train_go2_payload_round2_residual.py) 和 [evaluate_go2_payload_round2_residual.py](/home/a/文档/supermimic-go2/quadruped_lab-main/scripts/evaluate_go2_payload_round2_residual.py)：残差 B 训练和评测。
- [test_go2_payload_round2.py](/home/a/文档/supermimic-go2/quadruped_lab-main/tests/training/test_go2_payload_round2.py)：显式 opt-in smoke、长训练和 checkpoint 检查。

验证通过的项目包括 legacy-smoke、world-smoke、residual-smoke 和 residual-verify，B/C、三个世界模型以及 residual B 均达到至少 600 s，所有新增入口通过 py_compile，原生 CUDA smoke 通过质量/推力/摩擦/延迟事件隔离、真实接触、T+1 replay、冻结和 seed 复现检查。短视界想象与残差策略的设计参考[When to Trust Your Model](https://proceedings.neurips.cc/paper/2019/file/5faf461eff3099671ad63c6f3f094f7f-Paper.pdf)和[Residual Reinforcement Learning for Robot Control](https://arxiv.org/abs/1812.03201)。图表由 [plot_go2_payload_round2.py](/home/a/文档/supermimic-go2/quadruped_lab-main/tools/plot_go2_payload_round2.py) 生成。

模型 checkpoint、所含归一化张量和配置的 SHA-256 清单见 [weight_checksums.json](/home/a/文档/supermimic-go2/quadruped_lab-main/logs/round2/go2_payload_20261125/weight_checksums.json)。大型 logs、模型和图表保留在本地实验目录，不纳入 Git 历史。两份用户提供的方案 PDF 保留。
