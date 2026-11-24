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

正式训练结束后在此记录实际最终轮数、checkpoint 路径、训练日志、策略评测结果和失败信息。smoke 运行只验证一次优化与 checkpoint／ONNX 导出流程，不作为策略性能结果。
