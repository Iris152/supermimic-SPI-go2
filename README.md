# 🐾 Quadruped Lab

基于 **MjLab** 的四足机器人运动控制项目，面向 **Unitree Go2**，支持平地与粗糙地形的速度跟踪、策略训练、可视化播放和策略导出。

提供 SuperMimic 盲速度跟踪任务，使用混合专家历史策略与可微世界模型。

| 算法 | 平地任务 | 粗糙地形任务 |
| --- | --- | --- |
| SuperMimic | `Unitree-Go2-SuperMimic-Flat` | `Unitree-Go2-SuperMimic-Rough` |


## 🚀 快速开始

环境要求：Linux x86_64、Python 3.11；GPU 训练使用兼容 CUDA 13.0 的 NVIDIA 驱动。以下命令均在仓库根目录执行。

```bash
bash setup.sh --torch-backend cu130
export PATH="$HOME/.local/bin:$PATH"
uv run --no-sync python -B tools/check_install.py --device cuda
```

安装脚本会准备 uv、Python 和项目虚拟环境。CPU 安装与更多选项见 [安装指南](docs/setup.md)；日常运行保留 `--no-sync`，沿用已安装的后端。

## 🧠 训练

```bash
# SuperMimic：平地盲速度跟踪
uv run --no-sync python scripts/train.py Unitree-Go2-SuperMimic-Flat \
  --device cuda:0 --num-envs 64 --max-iterations 1000
```

粗糙地形使用表中对应的 `Rough` 任务。环境数与训练轮数按资源和实验目标调整；SuperMimic 至少使用 2 个并行环境，其他训练预算见 [任务指南](docs/go2_supermimic.md)。

默认产物目录：

- **SuperMimic**：`logs/supermimic/go2_supermimic/<运行标识>/`

训练只保存检查点；需要部署文件时，独立导出 TorchScript、ONNX 和元数据：

```bash
uv run --no-sync python scripts/export.py '<实验目录>/model_1000.pt' '<导出目录>'
```

导出时需保留检查点同目录的 `task_config.json`。

## 📊 当前模型实测

当前保存的 [10000 轮模型](model/2026-12-08_13-26-54_665815/model_10000.pt) 于 2026-12-08 使用单张 RTX 4090 训练，任务为 `Unitree-Go2-SuperMimic-Rough`，4096 个并行环境，seed=0，共采集 1.024 亿条真实训练转移（不含预填）。末段指第 9501–10000 轮，对应日志中 9510–10000 的 50 个窗口。

| 指标 | 结果 | 统计口径 |
| --- | ---: | --- |
| 训练入口总耗时 | **25 分 52.7 秒** | 含初始化、预填、编译、训练、日志与保存；不含解释器启动 |
| 初始化 / 预填 / 首轮耗时 | 6.95 / 35.18 / 279.16 秒 | 首轮包含编译与 CUDA Graph 捕获，未单独拆分其耗时 |
| 末段平均单轮耗时 | **124.69 毫秒** | 完整窗口墙钟，含同步、护栏与日志 |
| 真实训练转移吞吐 | 全程 6.60 万 / 末段 8.21 万条/秒 | 全程以入口总耗时为分母；均不含预填转移 |
| 末段阶段耗时 | 采集 57.54 / 世界模型 24.00 / 策略与价值更新 41.89 毫秒/轮 | 阶段计时，不包含全部窗口开销 |
| 末段平均地形等级 ↑ | **3.43** | 课程等级范围 0–5 |
| 末段平面线速度跟踪 RMSE ↓ | **0.354 m/s** | `sqrt(mean(task/tracking_linear_mse))`，包含 x、y 两轴误差平方和 |
| 末段偏航角速度跟踪 RMSE ↓ | **0.248 rad/s** | `sqrt(mean(task/tracking_angular_mse))` |
| 末段回合失败率 ↓ | **0.51%** | 36 次失败 /（36 次失败 + 7015 次超时结束） |
| 全程非有限数值 / 跳过更新 | **均为 0** | 世界模型 5 万次、策略 1 万次、价值网络 20 万次更新全部完成 |

首轮与预填合计占总耗时约 20.2%，末段阶段计时中采集耗时最多。第 4510–5000 轮与末段相比，线速度 RMSE 为 0.356→0.354 m/s、偏航 RMSE 为 0.258→0.248 rad/s，平均地形等级为 3.38→3.43，后半程这些训练指标的改善幅度较小。效果数据包含训练探索噪声、域随机化与地形课程；本表未进行确定性策略的独立评估，超时结束也不代表跟踪任务成功。

数据来源：[计时汇总](model/2026-12-08_13-26-54_665815/timing_summary.json)、[训练事件](model/2026-12-08_13-26-54_665815/events.out.tfevents.1796707621.XN-4090-GPU2.1249931.0)、[运行配置](model/2026-12-08_13-26-54_665815/params/run.yaml)。

## 🎮 策略播放

将检查点路径替换为实际文件，并选择与训练一致的任务：

```bash
# 播放 SuperMimic 策略
uv run --no-sync python scripts/play.py Unitree-Go2-SuperMimic-Flat \
  --checkpoint-file '<实验目录>/model_1000.pt' --num-envs 1
```

查看器默认自动选择 MuJoCo 窗口或 Viser 浏览器界面，也可通过 `--viewer native` / `--viewer viser` 指定。添加 `--video True` 可将录像保存到实验目录的 `videos/play/`。

没有检查点时，可用 `--agent zero --num-envs 1` 查看环境。SuperMimic 播放需要保留检查点同目录的 `task_config.json`。完整参数可在训练或播放命令后添加 `--help` 查看。

## 项目结构

```text
src/tasks/   # 任务环境、奖励与课程
src/config/  # 机器人与任务配置
src/assets/  # 机器人模型与场景资源
agents/      # SuperMimic 算法
scripts/     # 训练、播放与导出入口
tools/       # 训练环境安装与检查
docs/        # 安装与任务用法
```

## 文档与许可

- [SuperMimic 任务指南](docs/go2_supermimic.md)：配置、续训、评估与导出。
- [算法说明](agents/README.md)：算法组件、接口与来源。
- [Go2 配置](src/config/go2/)：机器人、控制与任务参数。

项目采用 [MIT 许可](LICENSE)；引入的算法与机器人资产遵循各自目录中的许可及来源说明。
