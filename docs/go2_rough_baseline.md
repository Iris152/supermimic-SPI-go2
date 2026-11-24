# Go2 原始 SuperMimic 基础策略的 rough 训练

## 训练方案

本实验训练 quadruped_lab 原始 5 帧 MoE 速度策略，不启用载荷质量估计器。训练沿用原策略的模型规模、奖励、域随机化和优化器配置，使用 64 个并行环境、随机种子 0、20,000 轮，从随机初始化开始。

训练配置保存在 [`configs/go2_rough_baseline.json`](../configs/go2_rough_baseline.json)。机身摩擦、编码器偏置和质心位置继续随机化，附加质量随机化关闭。

为覆盖指定的台阶、斜坡和凸凹地面，rough 地形地图包括平地、上／下斜坡高度场、随机凸凹网格、四种尺寸的上台阶和相应的下台阶家族。每个家族包含 6 个难度等级。

训练命令如下：

```bash
uv run --no-sync python scripts/train.py Unitree-Go2-SuperMimic-Rough \
  --task-config configs/go2_rough_baseline.json \
  --device cuda:0 --num-envs 64 --seed 0 --max-iterations 20000 \
  --save-interval 5000 --log-interval 25 --run-name rough-baseline-s0-20k
```

## 可视化播放

训练完成后，使用 run 目录中的 `model_20000.pt` 播放。通过 `--terrain-family` 固定地形家族，`--terrain-level` 固定难度行。难度范围是 0–5，level 5 为最高等级。

```bash
CHECKPOINT=logs/supermimic/go2_supermimic/<rough-run>/model_20000.pt

uv run --no-sync python scripts/play.py Unitree-Go2-SuperMimic-Rough \
  --checkpoint-file "$CHECKPOINT" --num-envs 1 --device cuda:0 --viewer viser \
  --terrain-family pyramid_stairs_0 --terrain-level 5

uv run --no-sync python scripts/play.py Unitree-Go2-SuperMimic-Rough \
  --checkpoint-file "$CHECKPOINT" --num-envs 1 --device cuda:0 --viewer viser \
  --terrain-family pyramid_stairs_inv_0 --terrain-level 5

uv run --no-sync python scripts/play.py Unitree-Go2-SuperMimic-Rough \
  --checkpoint-file "$CHECKPOINT" --num-envs 1 --device cuda:0 --viewer viser \
  --terrain-family hf_pyramid_slope --terrain-level 5

uv run --no-sync python scripts/play.py Unitree-Go2-SuperMimic-Rough \
  --checkpoint-file "$CHECKPOINT" --num-envs 1 --device cuda:0 --viewer viser \
  --terrain-family hf_pyramid_slope_inv --terrain-level 5

uv run --no-sync python scripts/play.py Unitree-Go2-SuperMimic-Rough \
  --checkpoint-file "$CHECKPOINT" --num-envs 1 --device cuda:0 --viewer viser \
  --terrain-family box_random_grid --terrain-level 5
```

家族后缀 `_inv` 表示倒置地形。未传入 `--terrain-family` 时，播放每次重置会随机选择家族和难度。Viser 界面中的速度控制面板可调节 `vx`、`vy` 和 `wz`，用来观察不同运动指令下的过地形表现。

## 训练结果

正式训练完成 20,000/20,000 轮，使用 RTX 4080 SUPER、64 个环境和 3,200,640 个仿真转移，训练计时约 56 分 44 秒。最终 checkpoint 为 [`model_20000.pt`](../logs/supermimic/go2_supermimic/2026-11-24_18-06-48_528201_rough-baseline-s0-20k/model_20000.pt)，同目录保留 5,000、10,000、15,000 轮 checkpoint、ONNX、TensorBoard 日志、任务配置和计时摘要。

在 level 5 上进一步固定每个地形家族进行 8 秒评测，每个家族使用 16 个并行环境，命令为 `(vx, vy, wz)=(0.5, 0, 0)`。结果保存在 [`evaluation_rough_families.json`](../logs/supermimic/go2_supermimic/2026-11-24_18-06-48_528201_rough-baseline-s0-20k/evaluation_rough_families.json)。

| 地形 | 平面速度 RMSE (m/s) | 16 个环境中曾摔倒数 |
|---|---:|---:|
| 上斜坡 | 0.524 | 1 |
| 下斜坡 | 0.396 | 1 |
| 随机凸凹网格 | 0.149 | 0 |
| 上台阶，宽度 0.18 m | 0.178 | 0 |
| 上台阶，宽度 0.20 m | 0.166 | 0 |
| 上台阶，宽度 0.22 m | 0.164 | 0 |
| 上台阶，宽度 0.25 m | 0.172 | 0 |
| 下台阶，宽度 0.18 m | 0.366 | 0 |
| 下台阶，宽度 0.20 m | 0.359 | 0 |
| 下台阶，宽度 0.22 m | 0.353 | 0 |
| 下台阶，宽度 0.25 m | 0.334 | 0 |

斜坡家族各有 1/16 个环境出现过失败，其他固定地形的 16 个环境均未出现失败。结果反映这一组 seed、8 秒时长和最高地形等级，不代表所有随机种子下的保证。

复现地形评测：

```bash
uv run --no-sync python scripts/evaluate_go2_rough.py \
  --checkpoint-file logs/supermimic/go2_supermimic/2026-11-24_18-06-48_528201_rough-baseline-s0-20k/model_20000.pt \
  --num-envs 16 --seconds 8 --terrain-level 5 --device cuda:0
```

独立 1 轮 smoke run 仅用于确认世界模型、Actor/Critic 优化器和 checkpoint／ONNX 导出链路可运行，没有用它报告策略性能。
