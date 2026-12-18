# 第四轮复现与产物索引

本次完整代码、历史依赖和约 40 GiB 原始记录均保存在服务器。Windows 阅读副本附主模型、冻结 Actor、代码增量、表格和训练日志，原始物理轨迹与全部消融权重以服务器为准。没有生成压缩包，也没有自动提交或推送。

## 1　工作区及运行入口

服务器 `a@100.70.21.103`，主机 `a-System-Product-Name`，分支 `pace-supermimic-go2-round4-unified-adaptive-world-model`。前三轮基准为 `130a3af`。在该项目工作区执行，不要在其他机器上对迁移后的路径直接使用原文件时间锁。

```powershell
ssh -i "$HOME\.ssh\id_ed25519_gpu_b" a@100.70.21.103
```

```bash
cd /home/a/文档/supermimic-go2/quadruped_supermimic-pace-test/quadruped_supermimic-main
git branch --show-current
bash scripts/reproduce_round4.sh verify
```

`verify` 需要现有的 `build/round3.so`、`build/round4.so`、各轮检查点和本轮原始轨迹。执行自动化测试并重新核对数据，临时编译离线诊断库，不触发训练。原锁使用文件大小与纳秒时间，部分依赖为绝对路径。按原位置复核，搬迁副本后应以新目录独立重跑。当前已实测该入口。原始运行把耗时的阶段拆开执行，未用整套入口再训练第二遍。

**从头复现实验**时，使用从未使用过的名称创建独立副本。只读引用现有虚拟环境、原模型与前三轮数据，新的模型和结果写在 `logs/round4/replays/<名称>/logs/round4/` 下。预留至少 50 GiB 空间。不要在已有正式产物目录单独运行会创建训练、采集或冻结文件的子命令。

```bash
bash scripts/reproduce_round4.sh full experiment_01
```

环境为 Python 3.11，PyTorch 2.14.1+cu130，MuJoCo 3.11.0，NumPy 2.4.6，SciPy 1.17.1，Matplotlib 3.11.2，g++、OpenMP、EGL、Noto CJK。原始训练用 `--seconds 665` 达到 15,504 次更新，复现默认 `--steps 15504` 固定更新预算。仓库明确要求本地训练净时长至少 600 秒。更快的机器若提前结束，时长测试会中止后续评测，应在独立副本改用 `--seconds 665` 并报告实际步数。数值受设备、运行库、批处理顺序与接触非光滑性影响。新实验选择规则相同，最佳步数和最终取值可能不同。

## 2　检查点

| 角色 | 服务器仓库内路径 | 实际用法 |
|---|---|---|
| 原始参考 | `model/2026-12-09_00-28-07_149407/model_10000.pt` | 原 Actor 参考 |
| 首轮学习动力学 | `logs/pace_flat_round1_v2/pace_go2_flat/2026-12-10_11-42-12_460746_seed42_cmd_torque_v2/model_10000.pt` | `world_model` 下 8 个权重和偏置张量、固定归一化统计 |
| 主策略 | `logs/round2/v1/actor.pt` | 监督适配后的 5×59 Actor，全部第四轮方法共享 |
| 第三轮匹配策略 | `logs/round3/actors/{301,302,303}/{00,01,10,11}.pt` | 增广和补偿因子 |
| 第三轮递推模型 | `logs/round3/world/{301,302,303}/{pace,blind_d}.pt` | 旧对照、提议和诊断 |
| 本轮完整模型 | `logs/round4/world/{401,402,403}/tune.pt` | 依次选第 12504、14504、14504 步，各自独立评测，不是集成 |
| 等容量和小数据对照 | 同目录 `scratch.pt`、`frozen.pt`、`blind_d.pt`、`tune1.pt`、`scratch1.pt`、`tune4.pt`、`scratch4.pt` | 三种子共 24 件，逐件检查点路径、样本量、选模步数和主干位移见 `logs/round4/lineage.csv` |
| 阈值和时序 | `logs/round4/lock.json`、`profile.json` | 在线取 `cfg`。校准文件随模型交付，推理不读真实工况和未来指令 |

以下为服务器上加载三个完整控制器的示例。返回的控制器只要已有传感观测、过去遥测及其新鲜标记。仅用 `tune.pt` 不能单独替代策略和估计器。

```bash
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python - <<'PY'
import json
from src.round4.evaluation import ROOT, setup
cfg = json.loads((ROOT/'lock.json').read_text())['cfg']
for seed in (401,402,403):
    policy, controller, active = setup('full',seed,1,'cpu',cfg)
    policy.selector = controller
    assert active and not any(p.requires_grad for p in controller.model.parameters())
    print(seed,sum(p.numel() for p in controller.model.parameters()))
PY
```

## 3　分阶段命令及结果

以下名称都在 `scripts/` 下，具体命令、线程和顺序可直接查看 `reproduce_round4.sh`。后列均相对 `logs/round4/`。

| 研究环节 | 入口 | 产物或读取说明 |
|---|---|---|
| 独立物理和传感边界 | `build_round4.sh`、`round4_observer.py` | `physics/raw/` 的 104 份原始分组，`physics/*.csv` 及重放诊断脚本，含 00 至 11 的相同母状态干预 |
| 原世界模型复用 | `round4_legacy.py` 的 run、stats、context、context-stats、decompose、states | `legacy/{run,condition_run,states,metrics,condition_metrics}.npz`，初态分组、条件代换和配对表见该目录 CSV |
| 正式分叉采集与时延探针 | `round4_collect.py`、`round4_probe.py` | `phases/48100.pt` 至 `48107.pt`，`48200.pt` 选模、`48201.pt` 校准。`data/` 为旧六相位先导，训练未使用。`transfer_balanced.log` 为正式探针 |
| 训练与校准 | `train_round4.py`、`round4_calibrate.py` | `training.log`、`world/config.json`、`world/summary.json`，每臂同名 CSV 和最佳 JSON，`calibration.csv` |
| 开发与冻结 | `round4_run.py develop`、`round4_extend.py`、`round4_gain.py`、`round4_select.py`、`round4_run.py freeze` | `development/selection.json`、`extension/decision.json`、`extension.csv`、`gain_diagnostic.csv`、`selection/final.json`、`lock.json`。开发复核补全了倍率 0.5 的诊断覆盖断言，原最终比较只用 2、1、0，三者原数据齐全 |
| 持续控制 | `round4_run.py closed` 或 `long` | `closed/` 和 `long/` 各有 `schedule.npz` 及逐方法种子 NPZ 和 JSON。原实验按 `--part 0` 和 `--part 1` 分两路，均 `--total 2 --threads 10`，入口按同一顺序单路执行 |
| 分叉验证 | `round4_gradient.py`、`round4_gradient_metrics.py`、`round4_gradient_verify.py`、`round4_gradient_efficiency.py`、`round4_gradient_windows.py` | `gradient/formal/<种子>/<分组>/mother.npz`、`step_*.npz`、`sample.npz`、`efficiency.npz` 和 12 份汇总 CSV。`dev`、`phase`、`solver` 为诊断 |
| 路径与时延 | `round4_mechanism.py`、`round4_lineage.py`、`round4_timing.py` | `mechanism.csv`、`mechanism.npz`、`lineage.csv`、`timing.json`、`timing_cpu.npz`、`timing_cuda.npz` |
| 统计与可视化 | `round4_stats.py`、`round4_tables.py`、`round4_figures.py`、`round4_gradient_figures.py` | 各闭环目录内 `summary.csv`、`paired.csv`、`training_uncertainty.csv`、`seeds.csv`、`aligned.npz`、`events.csv`、`durable.csv`、`worst.csv`，另有 `event_signals.csv` 和报告图件 |
| 验收 | `audit_round4.py`、`round4_verify.py` | `audit_first.log`、`integrated.log`、`long_stats.log` 和 `docs/work/review/`。标准化重放 `replay_path.log` 替代初次矩阵分批不一致的 `mechanism.log` |

主程序在 `src/round4/`。`batch.cpp`、`physics.py` 管理物理仿真和等效采样，`protocol.py` 定义实验日程，`evaluation.py` 保持控制与评分分离。`port.py`、`evidence.py`、`controller.py` 为部署适配，学习算法在 `agents/supermimic/transfer4.py`。`legacy.py`、`legacy_refresh.cpp`、`gradient.py` 属于独立诊断。回归入口为 `tests/round4/`。不向控制器传递实验工况或仿真器对象。

## 4　原始数组读取

`schedule.npz` 内 `cmd` 为完整外部指令，`params` 为真实日程，`event` 为绝对控制拍，`ids` 为传感随机源。各方法输出从第 50 拍开始，事件号需减 50 才能索引。`out` 的列 0 至 2 为独立评价速度，3 至 4 为投影重力，5 至 16 为末子步实际力矩，17 至 20 为力矩均方、峰值、触限比例、跌倒标记。`du` 是已选修正。完整方法还保留 `obs`、`innovation`、`z`、`grad`、`reason`、`initial_packet`、`after` 和新鲜标记。`after[t]` 只能进入下一次决策。

`reason` 中 0 为放行，1 为收益不足，2 为预热，3 为无效反馈或非有限数，4 为风险门槛，5 为支撑与滑移，6 为姿态或角速率。多原因同时存在时保留最后生效的高优先级原因。连续闭环与分叉的有害率分母不同。单次动作效果只在分叉母时刻可测，不能把连续两拍误差之差当作反事实收益。

## 5　图件与修改清单

两张架构图依据服务器的 `cvpr-figure` 技能生成。输入是 `docs/figures/round4/{paper,offline,online}.yaml`，曲线是 `round4_crops.py` 从校准集首条记录提取的 `sensors.png` 和 `branches.png`，无未替换占位符。位图为 600 dpi，另有 SVG、PDF、PPTX 和两段双栏 LaTeX，见 [figures.tex](figures/round4/figures.tex)。在支持中文的双栏文稿编译后检查页数。验证器离线图的两个独立框用于并列对照，在线图的 PACE、PD 为缩写，两图均为零错误零警告。

```bash
bash scripts/reproduce_round4.sh figure review_01
```

重绘进入 `logs/round4/render_review_01/`，不覆盖现有图。PowerPoint 一旦手工修改，后续以该 PPTX 为唯一源文件，使用技能内 `scripts/export_pptx.py` 导出 PDF，不用 YAML 覆盖人工改动。

详细新增文件、来源、字节数及 Git 忽略状态见 `logs/round4/files.tsv`。`changes.diff` 提供逐文件源码、规格和正式文档差异。大数据、图像及二进制文件按路径在清单中定位。所有前三轮代码和日志保留。
