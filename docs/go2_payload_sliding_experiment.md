# Go2 在线质量辨识复验｜在真值 Actor 的轨迹上重训世界模型

## 实验问题

上一轮用真值训练的 2,500 轮 Actor 控制 Go2，却用旧载荷 V2 Actor 的轨迹训练四步在线观测模型。在同一真值 Actor 的留出轨迹上，旧模型在 5→0 kg 后仍常给偏重质量更低的预测残差。复验保留同一控制 Actor，重新学习它产生的动作和本体状态下的质量响应。先用相同四步窗对比旧、新模型，再用新模型对比 80 ms 原版、20 ms 滑窗和滑窗快速发布。所有实验均为平地行走和直接改变 `robot/base` 的质量。 [在线辨识背景](go2_online_payload_guide.md)

## 匹配模型怎么训练

使用原项目平地环境的低层控制和域随机化配置，冻结 2,500 轮真值训练 Actor。采集时让它使用当前真实附加质量，生成恒 0 kg、恒 5 kg、0→5 kg、5→0 kg，以及 0–6 kg 随机恒载的母轨迹。主要命令为前进 0.5 m/s，随机恒载也含变速和转弯。每个常规样本取 20 帧本体和已发目标作为历史，记录之后 4 个实际关节目标和 4 个随后到达的本体观测。配对样本在行走同一状态复制仿真积分状态、执行器延迟缓存和接触计时，只切换分支质量，并向分支施加同一串已记录的四步动作。这样可以监督同起点、同动作下质量变化造成的观测差。 [数据范围与分叉复核](experiments/go2_payload_sliding/dataset.json)

采集使用 CPU、种子 401–404 和物理种子 40401–40404，共 **256 个母回合、96,128 个常规窗、12,288 个质量分叉对**，其中 489 对来自卸载后前 0.5 s。重复同质量分叉的观测逐元素一致，8,508 个与母轨迹同质量的分叉也精确复现了母轨迹。CPU 方案来自分叉一致性冒烟。CUDA 冒烟的同质量分叉观测有微小偏差。按母回合分为训练、开发、残差标定和模型盲测，分别有 **153 / 38 / 38 / 27** 组。 [分区清单](experiments/go2_payload_sliding/world/group_partition.json)

两个模型使用相同结构、初始化和分桶采样。基础模型用常规观测的预测误差、结构状态增量误差以及配对的质量响应差训练。第二组另外让两条分叉分别匹配自己的实测观测，并加入残差排序损失。对同一个实测分叉，输入其真实质量应该比输入另一个分叉的质量产生更小的预测残差。两组各完成 **65,000 次更新**，交替训练计时合计 **607.4 s**。开发集按质量网格 MAE、±0.5 kg 命中率和观测误差选择检查点，选定第二组在 **第 7,000 次更新**的快照。此后仅用标定样本计算部署用各预测步、各传感通道的残差尺度，再评估盲测。 [模型选择](experiments/go2_payload_sliding/world/selection_locked.json) · [训练、损失和标定](experiments/go2_payload_sliding/world/training_summary.json) · [权重](experiments/go2_payload_sliding/world/world_model_selected.pt)

### 模型盲测

共有 10,146 个常规窗口及 1,298 个分叉窗口。质量网格为 0–6 kg，步长 0.25 kg。各模型按各自部署使用的残差尺度计算预测残差。下表的 MAE 取每个窗口残差最小的质量。事件后 0.5 s 列仅表示这些窗口的质量误差。

| 模型 | 全部 MAE | ±0.5 kg 命中 | 0 kg MAE | 5 kg MAE | 加载后 0.5 s MAE | 卸载后 0.5 s MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 旧 s31 | 1.924 kg | 19.82% | 2.535 kg | 1.030 kg | 1.098 kg | 2.880 kg |
| 真值 Actor 数据 + 配对响应 | 0.485 kg | 62.64% | 0.297 kg | 0.674 kg | **0.798 kg** | 0.484 kg |
| 真值 Actor 数据 + 配对绝对拟合与排序 | **0.445 kg** | **66.25%** | **0.229 kg** | **0.648 kg** | 0.837 kg | **0.438 kg** |

对三个模型使用同一训练集传感尺度，网格 MAE 也从 1.832 kg 降到 0.483、0.440 kg。采集匹配贡献了大部分改进，绝对拟合及排序进一步改善总体质量定位。加载初段最好的单窗模型仍有约 0.8 kg MAE。 [逐工况盲测和逐窗数据](experiments/go2_payload_sliding/world/world_model_blind.json)

## 三种在线更新和测试口径

- **Grid minimum** 是 0–6 kg 全网格中归一化四步预测残差最小的质量。
- **Candidate** 是上一发布值 ±1 kg 以内的局部候选，由残差和先验惩罚共同决定。图中快发组的 Candidate 也显示局部候选。
- **Published mass** 是本次通过门控、实际供 Actor 生成动作的质量估计。验证期间沿用旧发布值。

普通滑窗对小于 0.75 kg 的合格变化直接发布。较大的局部变化冻结候选与旧值，等后续新帧确认。快发分支也冻结首次提案。即使后续窗口的全网格最优移动，验证仍比较原先冻结的两个质量。

| 方法 | 更新周期 | 提案和发布规则 |
| --- | ---: | --- |
| 原版 | 80 ms | 四步非重叠窗口。每次质量变化最多 1 kg，较大的变化需要下一非重叠窗口确认。 |
| 滑窗 | 20 ms | 同样预测四步，窗口每次向前滑一帧。保留 ±1 kg 限幅，局部大步用新到观测确认。 |
| 滑窗 + 快速 | 20 ms | 全网格残差最小点可越过 ±1 kg。冻结候选和旧质量，各自进行四步预测，比较随后新到的末端观测。连续支持才提前发布。 |
| GRU 对照 | 20 ms | 复用 V2 15k 的历史辨识器，质量实际接入同一个真值训练 Actor。 |

控制边界收到本体观测后，估计器使用已完成的四个转移。四步残差可以反复计算候选，重叠的三帧仅用于当前候选评分。快速分支在提出之后每次确认只记最新的一帧，一次不支持会打断连续证据。原版每个 80 ms 窗过程方差加 0.02 kg²，滑窗每 20 ms 加 0.005 kg²。辨识器的推理输入是历史本体观测、已执行动作目标和控制时钟。训练监督、固定回放的真值 Actor 载体及评分使用仿真真值。

开发回放重用种子 170–173 的真值 Actor 轨迹，筛选六组快速发布参数。选参优先限制恒载和侧推误报相对滑窗的增加，再按双向达标及稳态 MAE 排序。卸载选参以事件前已正确识别 5 kg 为附加要求。闭环和留出回放用新种子 **210–213**，每工况每种子 16 个回合。总时长 8 s，前进 0.5 m/s，含两个突变方向、恒 0/5 kg、恒 5 kg 加 85 N 侧推 0.16 s。事件在 3.0–3.4 s 的未知时刻发生。固定回放复用同一实测轨迹。闭环各方法将发布估计直接接回同一 Actor，使用配对初态和事件时刻。

每回合在事件后 **0.50 s** 内进入真值 **±0.50 kg** 且连续持有 **0.20 s** 才达标。另分方向统计事件前 1 s 中已持续辨对至少 0.20 s 的回合，以及这些回合中的达标比例。恒载误报为偏差大于 1 kg 持续 0.16 s。无推从启动 1 s 后相对真值统计，有推从推力开始相对推前 1 s 的估计均值统计，并另报相对真值越界。稳态 MAE 从事件或启动后 1 s 起算。

## 留出结果

### 只换世界模型的配对回放

对两模型输入完全相同的 210–213 号固定轨迹，均用原版 80 ms 更新规则。这里每种工况各有 64 回合。质量为事件后 1 s 开始的稳态 MAE。差值区间按种子和回合配对重采样。

| 工况 | 旧模型 MAE | 匹配模型 MAE | 匹配减旧的 95% 区间 |
| --- | ---: | ---: | ---: |
| 恒 0 kg | 2.717 kg | 0.063 kg | [−2.747, −2.550] kg |
| 0→5 kg | 0.351 kg | 0.380 kg | [−0.056, +0.120] kg |
| 5→0 kg | 3.185 kg | 0.066 kg | [−3.255, −2.976] kg |
| 恒 5 kg 侧推 | 0.426 kg | 0.411 kg | [−0.098, +0.063] kg |

匹配模型显著降低了此前的无载和卸载后偏重。加载稳态差异在这批回合上不明确。恒 0 kg 误报从 64/64 降到 1/64，恒 5 kg 从 53/64 降到 43/64。侧推相对误报从 16/64 升到 40/64，外力对质量残差仍有影响。 [同日志逐回合比较及区间](experiments/go2_payload_sliding/evaluation/world_comparison_summary.json) · [旧新模型事件对齐曲线](experiments/go2_payload_sliding/evaluation/world_comparison_grid_local_published.png)

### 三种时钟与发布规则

六组快速参数在开发集上都超过了相对滑窗最多增加 10 个百分点的误报容差。按预先登记的规则，选取超额最少的参数。全网格提案要求四步残差至少改善 15%，新到观测需连续 4 帧各改善至少 4%，连续段累计至少改善 10%。候选需距旧质量至少 1.25 kg，最久验证 12 个控制步。开发回放中滑窗和快速组的加载达标分别为 27/64 和 21/64，卸载为 46/64 和 38/64。 [六组开发结果](experiments/go2_payload_sliding/evaluation/development_summary.json) · [锁定参数](experiments/go2_payload_sliding/evaluation/selection_locked.json)

| 方法 | 固定回放加载 | 固定回放卸载 | 固定回放条件卸载 | 闭环加载 | 闭环卸载 | 闭环条件卸载 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原版 80 ms | 0/64 | 0/64 | 0/57 | 0/64 | 0/64 | 0/63 |
| 滑窗 20 ms | 16/64 | 42/64 | 31/46 | 25/64 | 24/64 | 21/52 |
| 滑窗 + 快速 | 20/64 | 40/64 | 29/48 | 20/64 | 21/64 | 17/44 |
| GRU | 59/64 | 64/64 | 64/64 | 57/64 | 64/64 | 64/64 |

条件卸载的分母是事件前已辨对 5 kg 的回合数。加载前四组均为 64/64 通过 0 kg 的前置判据，因此加载总达标数与前置正确后的达标数完全相同。闭环保存 **1,280 回合**，另有 **320 条固定载体轨迹**供四个方法配对回放。两种世界模型滑窗明显加快了发布，但本轮快速发布相比普通滑窗在闭环中少达标 5 个加载回合和 3 个卸载回合。GRU 是这组测试中最接近双向 0.5 s 目标的在线辨识器。 [固定回放汇总](experiments/go2_payload_sliding/evaluation/heldout_replay_summary.json) · [闭环汇总](experiments/go2_payload_sliding/evaluation/heldout_closed_summary.json)

| 闭环方法 | 恒 0 kg 误报 | 恒 5 kg 误报 | 侧推相对误报 | 侧推绝对越界 | 稳态 MAE，恒 0 / 恒 5 / 加载 / 卸载 / 侧推（kg） |
| --- | ---: | ---: | ---: | ---: | --- |
| 原版 | 0/64 | 30/64 | 36/64 | 43/64 | 0.051 / 0.386 / 0.333 / 0.074 / 0.377 |
| 滑窗 | 0/64 | 19/64 | 54/64 | 58/64 | 0.132 / 0.465 / 0.454 / 0.129 / 0.520 |
| 滑窗 + 快速 | 3/64 | 46/64 | 59/64 | 57/64 | 0.132 / 0.497 / 0.497 / 0.132 / 0.519 |
| GRU | 0/64 | 0/64 | 6/64 | 6/64 | 0.266 / 0.168 / 0.167 / 0.265 / 0.236 |

加载后四组的稳态平面速度 RMSE 都约为 0.044 m/s，卸载后约为 0.050–0.051 m/s。速度变化很小，质量误差和辨识速度的差异仍然明显。侧推失稳分别为 5、4、5、5 回合，其余工况各组均为零失稳。 [控制与质量曲线](experiments/go2_payload_sliding/evaluation/heldout_closed_events.png)

## 延迟和误报还卡在哪里

下表只统计完全位于事件之后开始的四步窗。入带是 0.5 s 内至少一次命中 ±0.5 kg。发布保持是同样在 0.5 s 内入带且连续保持 0.2 s。网格保持将原始残差最优值直接持有到下一次更新，用于查看模型候选的稳定性。每格分母为 64。

| 工况 | 方法 | 全网格入带 | 限幅候选入带 | 发布入带 | 发布持续达标 | 网格保持达标 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 加载 | 原版 | 40 | 0 | 0 | 0 | 0 |
| 加载 | 滑窗 | 63 | 64 | 63 | 25 | 0 |
| 加载 | 滑窗 + 快速 | 63 | 62 | 56 | 20 | 0 |
| 卸载 | 原版 | 64 | 0 | 0 | 0 | 61 |
| 卸载 | 滑窗 | 64 | 64 | 61 | 24 | 25 |
| 卸载 | 滑窗 + 快速 | 64 | 63 | 63 | 21 | 24 |

- **加载先受候选波动限制。** 两种逐帧方法的全网格最优中位数在事件初段一度碰到 6 kg 上限，随后又回落。快速组 63/64 回合至少一次出现带内全网格最优，带内最优连续保持为 0/64。最终 56/64 回合短暂入带，20/64 保持达标。带内全网格快提案在 11/64 回合形成，其中 9/64 实际发布。
- **卸载的模型证据已经明显改善。** 原版的全网格最优有 61/64 回合达到离线保持判据，中位初次入带约为 0.12 s。同组的 80 ms 调度、±1 kg 和多窗确认使限幅候选在截止前仍无法入带。20 ms 滑窗的最终发布有 61/64 短暂入带，24/64 保持达标。快速组有 34/64 回合发布过带内快候选，但后续更新使部分回合又出带。
- **同时区分延迟与误报。** 快速组成功提案至释放中位数为 80 ms，单机器人调用 P95 为 11.51 ms。一些侧推窗口的全网格最优从 5 kg 降至约 3 kg。匹配训练数据覆盖质量扰动，侧推属于额外的测试扰动。现有质量残差会把部分侧向冲击当作载荷变化，放宽发布会暴露这个问题。
- **额外的开发回放。** 也试算了逐帧汇总 4 个互不重叠四步窗的全网格残差。等权汇总把开发集恒 5 kg 误报降到 2/64，加载达标 21/64、条件卸载联合达标 42/64，侧推误报仍为 53/64。这项只在开发日志上试算，作为观察残差平滑的对照。

![留出闭环按事件对齐的全网格最优、限幅候选与已发布质量](experiments/go2_payload_sliding/evaluation/heldout_closed_mass_steps_only.png)

曲线只展示 0→5 kg 与 5→0 kg 阶跃。实线为 64 个回合的中位数，阴影为第 25 至 75 百分位，横向虚线为真实附加质量。80 ms 的候选在两次求解之间沿用上次值。 [同日志回放的候选和发布曲线](experiments/go2_payload_sliding/evaluation/heldout_replay_grid_local_published.png) · [逐事件延迟诊断](experiments/go2_payload_sliding/evaluation/latency_diagnoses.json)

### 单机器人更新耗时

使用实际 N=1 的五个留出轨迹样本，每个工况剔除前 10 次有效更新。GPU 采用同步墙钟计时，CPU 使用 2 个 Torch 线程，计时覆盖估计器更新函数。

| 方法 | 每设备测量次数 | RTX 4080 SUPER P95 | i9-14900KF P95 |
| --- | ---: | ---: | ---: |
| 原版 | 425 | 10.11 ms | 7.67 ms |
| 滑窗 | 1,835 | 11.05 ms | 8.08 ms |
| 滑窗 + 快速 | 1,835 | 11.51 ms | 8.23 ms |
| GRU | 1,955 | 0.129 ms | 0.236 ms |

各组在本机的所有计时样本都小于 20 ms。当前 0.5 s 的持续识别差异在质量候选及发布轨迹里可见。完整部署的单次控制链路还包含窗口维护、传感、Actor 和执行通信。 [CUDA 计时](experiments/go2_payload_sliding/evaluation/timing_cuda_0.json) · [CPU 计时](experiments/go2_payload_sliding/evaluation/timing_cpu.json)

## 复现实验

在仓库根目录运行以下命令。复跑需要原始平地 Actor、真值质量 Actor、V2 GRU、旧 s31 世界模型和开发集的固定轨迹。各输入的仓库相对路径见 [评测协议](experiments/go2_payload_sliding/evaluation/protocol.json) 和 [训练配置](experiments/go2_payload_sliding/world/training_config.json)。仿真策略检查点需保留同目录的 `task_config.json`。采集入口支持 `--original` 和 `--actor`，评测入口还支持 `--gru`、`--world` 和 `--development`。

本目录发布了汇总指标、锁定参数、曲线和选中的匹配世界模型权重。原始轨迹和既有 Actor 的检查点来自此前工作目录，复跑时按协议提供。已有采集或训练输出时，可给采集命令指定新的 `--output`、给训练命令指定对应的 `--dataset` 和新的 `--output-dir`，并相应修改评测参数。

```bash
uv run --no-sync python scripts/collect_go2_matched_payload.py --device cpu --workers 4
PYTHONPATH=. uv run --no-sync python scripts/train_go2_matched_payload.py
root=logs/round4/go2_payload_matched
args=(--output "$root/evaluation" --world "$root/world/world_model_selected.pt"
      --heldout-seeds 210 211 212 213 --extended-grid)
for phase in development heldout reference timing; do
  PYTHONPATH=. uv run --no-sync python scripts/run_go2_payload_round4.py "$phase" "${args[@]}"
done
PYTHONPATH=. uv run --no-sync python scripts/run_go2_payload_round4.py timing "${args[@]}" --device cpu
```

[实验根目录](experiments/go2_payload_sliding/) · [开发集及留出协议](experiments/go2_payload_sliding/evaluation/protocol.json) · [开发集参数锁](experiments/go2_payload_sliding/evaluation/selection_locked.json)

### 代码与数据

- [Sliding 与 Sliding + Fast 的估计器](../src/tasks/locomotion/go2_supermimic/rl/payload_round4_filter.py)
- [采集入口](../scripts/collect_go2_matched_payload.py) · [匹配世界模型训练](../scripts/train_go2_matched_payload.py) · [回放与闭环评测](../scripts/run_go2_payload_round4.py)
- [训练指标 CSV](experiments/go2_payload_sliding/world/world_model_metrics.csv) · [模型权重](experiments/go2_payload_sliding/world/world_model_selected.pt)

24 项辨识回归、3 项匹配模型 CPU 回归和一次完整 GPU 训练验收通过。

相关研究用动作与状态历史估计硬件变化，或用可微模型训练控制策略。本实验将可微模型用作在线质量评分，主要结论由上面的 Go2 配对实验和新种子闭环给出。 [Rapid Embodiment Adaptation for Quadrupedal Locomotion，§III-C、§V-A](https://arxiv.org/html/2608.01506v2) · [SuperMimic](https://arxiv.org/abs/2610.28480)
