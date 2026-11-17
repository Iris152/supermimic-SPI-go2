# Go2 SuperMimic 在线载荷辨识实验

## 目标与论文依据

本实验验证：Go2 按固定前进速度行走时，在机身上突然增加 5 kg 载荷，策略仅根据因果本体历史估计变化并恢复速度跟踪。参考论文是 [Rapid Embodiment Adaptation for Quadrupedal Locomotion](https://arxiv.org/abs/2608.01506)。论文使用历史适应器从约 0.4 s 的运动历史估计身体参数，再把估计参数送入条件化策略；本文的估计对象聚焦在 Go2 机身载荷。论文没有使用 SuperMimic 可微世界模型做参数辨识，因此这里的世界模型一致性项属于本项目扩展，下面的实验数字也只代表本地仿真结果。

## 实现

- 训练环境的名义 Go2 base body 质量作为零点，启动时额外载荷在 0–5 kg 均匀采样。每个回合以 0.5 概率在第 100、150、200、250 或 300 个控制步增加 5 kg，因此训练见到 0–10 kg 的载荷范围。
- actor 使用 20 帧、45/47 维本体观测历史。独立 GRU estimator 输出 0–10 kg 的载荷估计；MoE actor 将估计质量与历史潜特征、速度估计和当前观测一起用于动作生成。策略推理路径没有仿真 body mass 或 `TaskState.context` 输入。
- Go2 关节位置执行器采用 PD 增益：hip/thigh/calf 的 `Kp=(20,20,40)`、`Kd=(1,1,2)`；控制 decimation 为 4，物理步长 0.005 s，策略控制周期为 0.02 s。两个 SuperMimic 训练快照的这些增益相同。
- 可微 Go2 世界模型以估计质量作为动力学条件。在训练估计器时冻结世界模型，对质量稳定的回放转移计算可微单步物理状态残差；质量突变附近仍使用历史载荷标签监督，避免把跨突变转移误判成固定参数动力学。
- SuperMimic 的 imagination 从真实回放历史启动，沿可微世界模型展开 24 步。每个想象步都由估计质量条件化动力学，actor 通过 imagined returns 学习相应动作；质量估计值对想象状态转移 detach，避免策略奖励梯度扭曲质量标定。当前动力学一致性约束只使用窗口首个稳定转移，后续多步残差尚未加入。
- 物理载荷写入 MuJoCo-Warp 的 base body mass 数组并重算常量。该阶段将负载近似为位于 base body 质心的点质量，未单独建立有偏移的负载刚体或缩放惯量；仿真库也会对此近似发出提醒。

## 正式训练

训练配置为 [go2_payload_s1_4080.json](../logs/supermimic/configs/go2_payload_s1_4080.json)，运行配置快照为本次 run 下的 `task_config.json` 和 `params/*.yaml`。正式运行使用 RTX 4080 SUPER、1024 个并行环境、CUDA Graph、BF16 actor/world model/critic，训练 3000 轮，完整完成并保存了检查点。

| 指标 | 已记录结果 |
|---|---:|
| 训练轮数 | 3000 / 3000 |
| 累计环境步数 | 7,690,240 |
| 最后一轮平均奖励 | 78.73 |
| 最后一轮线速度 RMSE | 0.1504 m/s |
| 最后一轮 world model loss | 0.3228 |
| 最后一轮失败次数 | 0 |
| 最终检查点 | `logs/supermimic/go2_supermimic/2026-11-17_00-54-51_769213_payload-s1-1024/model_3000.pt` |

原始基线的 TensorBoard 曲线来自 1,000 → 5,000 → 20,000 轮的 warm-start 链，使用 64 个环境；载荷自适应实验使用 1,024 个环境训练 3,000 轮。两者训练预算和并行环境数量不同，曲线适合观察各自收敛趋势，不应视为严格同预算对照。

![Go2 SuperMimic baseline and payload-adaptive training curves](figures/go2_supermimic_training_curves.png)

训练从第 500 轮起每 500 轮保存检查点；TensorBoard 事件文件、ONNX 策略和完整任务配置也在同一运行目录。一次 2 轮非图化 smoke run 和一次 CUDA Graph smoke run 也都通过。后续用最终 checkpoint 实际完成了恢复加载和额外一轮训练。

## 5 kg 突变评测

评测脚本为 `scripts/evaluate_go2_payload.py`，结果保存在 `logs/supermimic/go2_supermimic/2026-11-17_00-54-51_769213_payload-s1-1024/eval_payload_5kg.json`。使用 8 个环境、8 秒、固定命令 `(vx, vy, wz)=(0.5, 0, 0)`，在 3.0 s 决策边界给所有环境增加 5 kg。三个分支使用同一检查点和相同仿真种子：

| 分支 | 突变前 vx RMSE | 突变后 vx RMSE | 突变后最大 vx 误差 | 跌倒环境 |
|---|---:|---:|---:|---:|
| 无适应（actor 输入质量固定为 0） | 0.139 m/s | 0.150 m/s | 0.360 m/s | 0 / 8 |
| 历史估计（部署策略） | 0.133 m/s | 0.120 m/s | 0.294 m/s | 0 / 8 |
| Oracle（仅评测使用真实质量） | 0.140 m/s | 0.121 m/s | 0.307 m/s | 0 / 8 |

历史估计策略的突变后 RMSE 比无适应低约 20.0%。估计质量在突变后 0.4 s 的 8 环境均值为 4.96 kg；全部环境都能进入并连续保持在 ±0.5 kg 区间，平均收敛延迟为 0.435 s，最慢为 0.46 s。Oracle 只用于离线对照；生产策略的 actor 输入来自其 GRU 估计值。所有分支均未触发跌倒；本评测为 8 环境、单种子、固定速度和单一载荷事件，不能据此声称跨种子稳健性或真实机器人安全性。

评测脚本关闭环境自动终止，以便统一测完整时长；跌倒率按环境在突变后是否曾触发硬终止统计。此次结果中的 0/8 表示这 8 个环境突变后都没有触发硬终止。

## 复现

在项目根目录运行训练：

```bash
uv run --no-sync python scripts/train.py Unitree-Go2-SuperMimic-Flat \
  --task-config logs/supermimic/configs/go2_payload_s1_4080.json \
  --num-envs 1024 --device cuda:0 --max-iterations 3000 \
  --save-interval 500 --log-interval 25 --metric-interval 10 \
  --run-name payload-s1-1024
```

播放策略并手动控制速度：

```bash
uv run --no-sync python scripts/play.py Unitree-Go2-SuperMimic-Flat \
  --checkpoint-file logs/supermimic/go2_supermimic/2026-11-17_00-54-51_769213_payload-s1-1024/model_3000.pt \
  --num-envs 1 --device cuda:0 --viewer viser
```

生成固定 0.5 m/s 行走并在 3 s 突加 5 kg 的演示视频：

```bash
uv run --no-sync python scripts/demo_go2_payload.py \
  --checkpoint-file logs/supermimic/go2_supermimic/2026-11-17_00-54-51_769213_payload-s1-1024/model_3000.pt \
  --num-envs 1 --seconds 10 --shock-step 150 --device cuda:0
```

结果视频：`logs/supermimic/go2_supermimic/2026-11-17_00-54-51_769213_payload-s1-1024/videos/play/rl-video-step-0.mp4`。重新播放时可在 `scripts/play.py` 命令后加 `--video --video-length 500` 录制常规策略视频；突加载演示应运行上面的专用脚本。

执行物理、质量标签、actor 信息隔离、世界模型质量梯度及 TorchScript 检查：

```bash
uv run --no-sync python tools/validate_go2_payload_adaptation.py --device cuda:0 --num-envs 4
```

## 限制与下一步

当前验证是仿真中的集中质心点负载，暂未建模负载安装偏心和转动惯量变化。评测样本量和种子数有限；需要多种子、多速度、不同突变时刻与地形的配对评测。世界模型一致性项当前仅约束窗口首个稳定单步转移，下一步应逐个重建窗口内的 20 帧因果历史，在稳定转移后缀上累加多步模型残差，并评估其对估计误差和速度跟踪的影响。演示/评测之外没有把仿真器真值传给 actor；尚未进行真机测试。
