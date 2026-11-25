# Go2 SuperMimic 在线质量世界模型实验报告

## 目标与边界

依据用户提供的 `docs/Go2-SuperMimic-Online-Payload-Implementation.pdf`，本轮实现部署期在线可微世界模型质量辨识，并按 A/B/C 阶段训练质量 belief 条件策略。机器人是仿真 Go2，速度指令为 `vx=0.5 m/s`。载荷工况通过直接改变 MuJoCo/Warp 中 `robot/base` 的 `body_mass` 模拟。本轮不改变质心、惯量或真实机器人参数。

原有世界模型辨识器训练损失和在线模型仍在部署阶段工作。Stage B/C 另将质量均值与对数方差接入策略，并复用相同观测/结构化世界模型进行想象轨迹优化。

## 框架与信息流

```mermaid
flowchart LR
    subgraph A[阶段 A：共享可微世界模型]
      E[本体历史 H：20×42] --> Z[潜状态编码器 E]
      Z --> F[质量条件转移 F：u、m]
      F --> Dy[观测头 Dy：30 维]
      F --> Dd[结构头 DΔ：80 维 task.model_target]
      L1[Lobs：四步传感器预测] --> F
      L2[Lstruct：结构化状态增量] --> Dd
      L3[Lpair：同起点、同动作的 0/5 kg 响应差] --> F
    end
    subgraph B[阶段 B：真值质量条件策略]
      H1[真实策略历史] --> AB[质量 belief Actor]
      M1[仿真质量真值与低方差] --> AB
      AB --> U1[关节目标]
      S1[TaskState 起点] --> WM1[冻结的共享模型想象]
      U1 --> WM1
      WM1 --> R1[原速度、姿态、步态等奖励与 critic]
      R1 --> AB
    end
    subgraph C[阶段 C：估计 belief 条件微调]
      H2[因果历史] --> AB2[belief Actor]
      MB[μ、P：在线发布值] --> AB2
      AB2 --> U2[关节目标]
      U2 --> PH[仿真 transition 日志]
      PH --> EST[JVP / 残差下降 / 双窗口门控]
      F --> EST
      EST --> MB
      S2[回放起点] --> WM2[四步冻结共享模型想象]
      U2 --> WM2
      M2[仿真标签 m*：只进入想象物理] --> WM2
      WM2 --> R2[任务奖励 / critic]
      R2 --> AB2
    end
    subgraph D[部署闭环]
      O[本体观测 + 已发关节位置目标] --> HIST[20帧世界模型环形缓冲]
      HIST --> PRED[共享 E/F/Dy 四步预测]
      U3[已发送的未来 4 个关节目标] --> PRED
      Y[随后实测 4 帧观测] --> RES[120 维白化残差]
      PRED --> RES
      RES --> J[J=∂Ŷ/∂m：torch.func.jvp]
      J --> UP[高斯质量后验与验证]
      RES --> UP
      UP --> G[质量均值 μ 与方差 P]
      G --> ACT[Stage C belief Actor]
      HIST --> ACT
      ACT --> OUT[关节目标]
      OUT --> SIM[Go2 仿真]
      SIM --> O
    end
```

真实质量标签只用于仿真物理、阶段 B 的已知参数 belief、训练监督和独立评测记录。部署更新器和 Actor 只使用因果观测、实际发送的动作目标及已发布 belief。5→0 评测采用物理初始质量 5 kg、固定初始 belief 0 kg。

## 算法实现

`ObservationWorldModel` 的 E/F/Dy 输入为 20 帧 `[30维可读本体观测,12维上一控制步关节目标]`，模型每步还输入 12 维已发目标和候选 base mass。四步预测输出 `[B,4,30]`。DΔ 预测任务结构状态目标，当前 Go2 任务宽度为 80。

Stage A 目标函数为观测滚动预测、结构化 `task.model_target` 和相同初态/随机种子/动作下的 0 kg 与 5 kg 轨迹响应差的加权和。训练数据由现有质量条件策略采集，留出划分按采集组执行。

在线辨识每 4 个控制步运行一次。启动/reset 后先收满 20 个真实历史帧。对四步 120 维残差按留出残差尺度白化，JVP 计算质量方向导数，得到高斯一阶更新提议，再用质量网格检查预测误差是否下降。信息不足或解释比例过低时保持均值并增大方差。大变化需两个连续同方向窗口确认。完整更新在窗口末端发布，下一控制步才使用。

Stage B 从已有质量条件 Go2 Actor 初始化，在新输入层加入归一化质量均值和 `log(P)`。Actor 用真值质量与低方差执行 32 步共享模型想象，Critic 拟合 λ-return。Stage C 从 B checkpoint 继续，用采集时实际因果世界模型 belief 做 4 步想象微调，并对 B 策略输出增加动作行为约束。部署策略的主体历史编码器和质量条件 Actor 都从训练结果 checkpoint 加载。

结构化预测的 80 个输出全部进入物理状态积分与原任务奖励。结构头输出按物理通道训练尺度做有界残差缩放，避免接触力与关节加速度外推发散。奖励与 critic 仍通过该预测状态参与 actor 的可微想象更新。

## 训练记录

### 阶段 A

命令入口为 `scripts/train_go2_online_payload.py`。seed 31、16 环境，常规采集 800 步、32 组配对 rollout、每组 160 步，最低训练时长 600 秒。实际完成 85,022 次更新，用时 600.03 秒。

产物保存在 `logs/supermimic/go2_supermimic/online_payload_same_history_pair_20261125_s0_40k/`。数据包含 12,704 个常规四步窗口和 32 个配对质量响应窗口，每一对只在初始 reset 的共同历史处建立，并使用相同四步低层目标。最佳留出观测 RMSE 为 0.338，来自第 3,500 次更新。该 checkpoint 留出结构化 RMSE 为 0.827、配对响应 RMSE 为 0.050。最终 checkpoint 留出观测、结构化和配对响应 RMSE 分别为 0.423、1.084、3.899。`world_model_best.pt` 和最终 checkpoint 均保存留出残差标定尺度。训练 shell 输出保存在 `logs/supermimic/training_tests/go2_online_payload_same_history_pair_s0_40k_console.log`。

### 阶段 B

冻结 A 模型后以真值质量 belief 进行 32 步想象更新。实际训练 seed 31、64 个 imagination batch、1,000 次更新、最低 600 秒，运行 651.97 秒。checkpoint 为 `logs/supermimic/go2_supermimic/belief_actor_B_same_history_20261125_s0_1k/belief_actor.pt`。最终记录 Actor loss 0.133、Critic loss 11.147，训练过程数值有限。

早期 Stage B 尝试使用 40,000 次更新时发现 critic 目标随想象状态外推快速发散，约 1,300 次更新后人工中断。限制结构化输出后以 1,000 次更新预算重新完成 B 阶段。被中断目录仅作失败诊断，未用于评测。

### 阶段 C

冻结 A，加载 B 的 actor 与 critic，以因果质量 belief 和四步想象继续训练。采集时使用 B Actor 与在线辨识器，且只从包含起点及四步后终点共五个采集状态质量恒定的 segment 中采样 imagination seed。seed 32、64 个 imagination batch，最低训练时长 600 秒，实际 7,739 次更新、600.05 秒。Actor 学习率 `2e-6`，增加系数 10 的 B 策略动作约束。最终 checkpoint 为 `logs/supermimic/go2_supermimic/belief_actor_C_same_history_20261125_s0_1k_constant5/belief_actor.pt`。结束时 Actor loss −13.202、动作约束误差 0.0165、Critic loss 0.406。

## 正式闭环评测

最终正向 0→5 kg 和反向 5→0 kg 均使用同历史配对 A、真值 belief B 和因果估计 belief C checkpoints。评测使用 16 个并行环境、5 个 seed、8 秒时长、第 150 步阶跃、`vx=0.5 m/s`。质量先验在两种工况均固定为 0 kg。对照包含原质量条件 Actor、其监督 GRU 估计、固定 0 kg、oracle、Stage C belief Actor 的在线世界模型/GRU/固定 0 kg/oracle，以及原始 quadruped_lab Actor。

正向结果在 `logs/supermimic/evaluations/online_payload_final_20261125_s0_5kg_5seed/`。以下为 5 seed 均值 ± 标准差。

| 方法 | 速度 RMSE m/s | 绝对 roll ° | 绝对 pitch ° | 质量 MAE kg | 持续进入 ±0.5 kg 比例 | 跌倒率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原质量 Actor + 在线世界模型 | 0.169 ± 0.006 | 6.16 ± 0.13 | 2.35 ± 0.09 | 0.930 ± 0.031 | 0.938 ± 0.040 | 0 |
| 原质量 Actor + 监督 GRU | 0.171 ± 0.007 | 6.24 ± 0.14 | 2.34 ± 0.03 | 0.718 ± 0.015 | — | 0 |
| 原质量 Actor + 固定 0 kg | 0.179 ± 0.004 | 5.84 ± 0.06 | 2.04 ± 0.06 | 5.000 | — | 0 |
| Stage C Actor + 在线世界模型 | 0.521 ± 0.009 | 69.23 ± 22.93 | 5.22 ± 0.26 | 3.474 ± 0.178 | 0.513 ± 0.073 | 0.450 ± 0.155 |
| Stage C Actor + 监督 GRU | 0.534 ± 0.010 | 67.96 ± 8.73 | 5.20 ± 0.12 | 2.392 ± 0.046 | — | 0.475 ± 0.075 |
| Stage C Actor + 固定 0 kg | 0.513 ± 0.005 | 62.54 ± 7.92 | 5.32 ± 0.31 | 5.000 | — | 0.388 ± 0.025 |
| Stage C Actor + oracle | 0.509 ± 0.009 | 60.92 ± 3.47 | 5.26 ± 0.12 | 0 | — | 0.450 ± 0.047 |
| 原始 quadruped_lab Actor | 0.099 ± 0.001 | 2.32 ± 0.03 | 1.61 ± 0.06 | — | — | 0 |

在线世界模型加在原质量 Actor 上时相比同 Actor 固定 0 kg 让速度 RMSE 下降约 5.2%，但质量 MAE 高于监督 GRU，未达到 PDF 规定的 MAE ≤0.5 kg 和速度误差下降 ≥10%。Stage C belief Actor 的四个条件均发生明显姿态失稳，跌倒率为 39%–48%，说明当前 belief 条件策略训练没有保留可用的原策略性能。原始策略速度与姿态最好。

![0→5 kg 质量估计曲线](../logs/supermimic/evaluations/online_payload_final_20261125_s0_5kg_5seed/world_model_mass_estimate.png)

![0→5 kg 速度与姿态对比](../logs/supermimic/evaluations/online_payload_final_20261125_s0_5kg_5seed/online_payload_comparison.png)

反向结果在 `logs/supermimic/evaluations/online_payload_final_20261125_s0_reverse_5seed/`。初始物理质量为 5 kg，但在线估计器 belief 初始值为 0 kg。原质量 Actor + 在线世界模型质量 MAE 为 0.797 ± 0.082 kg、速度 RMSE 为 0.199 ± 0.005 m/s，持续进入目标范围比例 0.988 ± 0.025。Stage C Actor + 在线世界模型质量 MAE 为 1.458 ± 0.248 kg、速度 RMSE 为 0.541 ± 0.017 m/s，进入目标区比例 0.875 ± 0.079，跌倒率 0.450 ± 0.073。真实质量初值没有进入估计器。

![5→0 kg 质量估计曲线](../logs/supermimic/evaluations/online_payload_final_20261125_s0_reverse_5seed/world_model_mass_estimate.png)

## 验证与限制

已通过 CPU 单元测试覆盖四步预测/JVP、结构化头/JVP、双窗口突变门控、不可解释残差拒绝、冷启动满 20 帧和非重叠四步因果窗口。Stage A 训练、Stage B/C 更新、在线评测均运行在 RTX 4080 SUPER、MuJoCo-Warp。在线模型确实在评测循环运行 JVP 和后验更新。

模型结构采用 MLP，是因为当前 PyTorch CUDA `nn.GRU` forward-mode JVP 不可用。未通过的 C 阶段结果说明 Stage C Actor 在两种质量阶跃下都会出现高倾角和较高跌倒率，即使使用 oracle 质量输入也没有解决，这属于策略适应失败。Actor 经 B/C 各一个训练 seed 训练，5 个评测 seed 不能代替多训练 seed 置信区间。评测跌倒率只记录超过任务倾角阈值的比例，不含机身触地等独立判据。质量条件使用固定 base mass；真实负载几何、质心、惯量和实机部署都未验证。

训练和评测的代码、配置、测试与本文进入 Git 管理。大体积数据、日志、模型 checkpoint 和评测曲线保留在本地 `logs/` 忽略目录，通过上述路径复查。

## 复现命令

运行 A 阶段：

```bash
RUN_GO2_ONLINE_PAYLOAD_TRAINING=1 uv run --no-sync python -m unittest \
  tests.training.test_go2_online_payload_world_model.TestGo2OnlinePayloadTraining.test_full_model_training -v
```

运行 B 和 C 阶段：

```bash
uv run --no-sync python scripts/train_go2_belief_actor.py --stage B \
  --world-model-checkpoint logs/supermimic/go2_supermimic/online_payload_same_history_pair_20261125_s0_40k/world_model_best.pt \
  --device cuda:0 --updates 1000 --minimum-training-seconds 600 \
  --learning-rate 0.00002 --seed 31 \
  --output-dir logs/supermimic/go2_supermimic/belief_actor_B_same_history_20261125_s0_1k

uv run --no-sync python scripts/train_go2_belief_actor.py --stage C \
  --world-model-checkpoint logs/supermimic/go2_supermimic/online_payload_same_history_pair_20261125_s0_40k/world_model_best.pt \
  --initial-actor-checkpoint logs/supermimic/go2_supermimic/belief_actor_B_same_history_20261125_s0_1k/belief_actor.pt \
  --device cuda:0 --updates 1000 --minimum-training-seconds 600 \
  --learning-rate 0.000002 --seed 32 \
  --output-dir logs/supermimic/go2_supermimic/belief_actor_C_same_history_20261125_s0_1k_constant5
```

运行 5→0 kg 且保持零质量初始先验：

```bash
uv run --no-sync python scripts/evaluate_go2_online_payload.py \
  --world-model logs/supermimic/go2_supermimic/online_payload_same_history_pair_20261125_s0_40k/world_model_best.pt \
  --belief-actor-checkpoint logs/supermimic/go2_supermimic/belief_actor_C_same_history_20261125_s0_1k_constant5/belief_actor.pt \
  --initial-mass-kg 5 --initial-belief-kg 0 --increment-kg -5 \
  --num-envs 16 --seconds 8 --shock-step 150 --command-vx 0.5 \
  --seeds 0,1,2,3,4 --device cuda:0 \
  --output-dir logs/supermimic/evaluations/online_payload_reverse_<run>
```
