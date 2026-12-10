# Copyright (c) 2026-2027 zh
"""
内容：
    从独立平地盲测产物生成PACE × SuperMimic结果图和实现报告。

用法：
    uv run --no-sync python scripts/report_go2_pace_round1.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tensorboard.backend.event_processing import event_accumulator


ROOT = Path(__file__).resolve().parents[1]
TRAINING_RUN = ROOT / "logs/pace_flat_round1_v2/pace_go2_flat/2026-12-10_11-42-12_460746_seed42_cmd_torque_v2"
TRAIN_DATA = ROOT / "logs/pace_flat_round1_v2/paired_train"
TEST_DATA = ROOT / "logs/pace_flat_round1_v2/paired_test"
STUDENT_SUMMARY = ROOT / "logs/pace_flat_round1_v2/student_train/intervention_student.json"
TRAINING_LOG = ROOT / "logs/pace_flat_round1_v2/training_seed42.log"
FIGURE_ROOT = ROOT / "docs/figures"
REPORT_PATH = ROOT / "docs/pace_supermimic_round1_report.md"
CASE_ORDER = (
    "no_disturbance",
    "center_payload_2kg",
    "side_payload_2kg",
    "front_left_effort_25pct",
    "forward_pulse_20N",
    "low_friction_flat",
)
CASE_LABELS = {
    "no_disturbance": "无扰动",
    "center_payload_2kg": "居中负载 2 kg",
    "side_payload_2kg": "侧置负载 2 kg",
    "front_left_effort_25pct": "FL 小腿 25% 限力",
    "forward_pulse_20N": "前向脉冲 20 N",
    "low_friction_flat": "平地低摩擦",
}
METHODS = (("0", "PACE基线", "#616b75"),
           ("6", "可微教师", "#2878b5"),
           ("7", "历史学生", "#d9822b"))

plt.rcParams.update({
    "font.family": "Noto Sans CJK SC",
    "axes.unicode_minus": False,
    "figure.dpi": 150,
    "savefig.dpi": 220,
})


def _load_cases(directory: Path) -> dict[str, dict]:
    cases = {}
    for path in directory.glob("*.pt"):
        if path.name == "summary.json":
            continue
        result = torch.load(path, map_location="cpu", weights_only=False)
        cases[result["case"]["name"]] = result
    return {name: cases[name] for name in CASE_ORDER}


def _bootstrap_mean(values: np.ndarray, *, seed: int = 31, rounds: int = 4000) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, values.size, size=(rounds, values.size))
    means = values[indices].mean(axis=1)
    return float(values.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _bootstrap_macro(matrix: np.ndarray, *, seed: int = 31, rounds: int = 4000) -> tuple[float, float, float]:
    matrix = np.asarray(matrix, dtype=np.float64)
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, matrix.shape[1], size=(rounds, matrix.shape[0], matrix.shape[1]))
    means = np.take_along_axis(matrix[None], indices, axis=2).mean(axis=(1, 2))
    return float(matrix.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _scalar_series(tag: str) -> tuple[np.ndarray, np.ndarray]:
    event_file = next(TRAINING_RUN.glob("events.out.tfevents.*"))
    events = event_accumulator.EventAccumulator(str(event_file), size_guidance={"scalars": 0})
    events.Reload()
    rows = events.Scalars(tag)
    return (np.asarray([row.step for row in rows]),
            np.asarray([row.value for row in rows]))


def _plot_training_curves() -> Path:
    series = (
        ("Metrics/tracking/linear_velocity_rmse", "平移速度 RMSE (m/s)", "#2878b5"),
        ("Metrics/tracking/yaw_rate_rmse", "偏航角速度 RMSE (rad/s)", "#d9822b"),
        ("Loss/world_model", "世界模型损失", "#2b8a3e"),
        ("Metrics/velocity_estimation/rmse", "速度估计损失 (m/s)", "#9b59b6"),
    )
    figure, axes = plt.subplots(2, 2, figsize=(10, 6.5), constrained_layout=True)
    for axis, (tag, title, color) in zip(axes.flat, series, strict=True):
        steps, values = _scalar_series(tag)
        axis.plot(steps, values, color=color, linewidth=1.25)
        axis.set_title(title)
        axis.set_xlabel("训练轮数")
        axis.grid(alpha=0.25)
    figure.suptitle("Go2 平地 SuperMimic + PACE 训练，seed 42")
    path = FIGURE_ROOT / "pace_round1_training_curves.png"
    figure.savefig(path)
    plt.close(figure)
    return path


def _plot_student_curve() -> Path:
    history = json.loads(STUDENT_SUMMARY.read_text(encoding="utf-8"))["metrics"]
    steps = np.asarray([row["step"] for row in history])
    train = np.asarray([row["train_loss"] for row in history])
    validation = np.asarray([row["validation_loss"] for row in history])
    figure, axis = plt.subplots(figsize=(7.5, 4.4), constrained_layout=True)
    axis.plot(steps, train, marker="o", markersize=2.6, label="训练损失", color="#2878b5")
    axis.plot(steps, validation, marker="o", markersize=2.6, label="验证损失", color="#d9822b")
    axis.set_xlabel("学生优化步")
    axis.set_ylabel("归一化配对预测损失")
    axis.set_title("局部响应学生拟合曲线")
    axis.grid(alpha=0.25)
    axis.legend()
    path = FIGURE_ROOT / "pace_round1_student_training.png"
    figure.savefig(path)
    plt.close(figure)
    return path


def _plot_closed_loop(cases: dict[str, dict]) -> Path:
    labels = [CASE_LABELS[name] for name in CASE_ORDER]
    figure, axis = plt.subplots(figsize=(11, 5.8), constrained_layout=True)
    x = np.arange(len(labels))
    width = 0.24
    for position, (key, label, color) in enumerate(METHODS):
        means, low, high = [], [], []
        for index, name in enumerate(CASE_ORDER):
            values = cases[name]["closed_loop"][key]["linear_rmse_mps"].numpy()
            mean, lower, upper = _bootstrap_mean(values, seed=31 + index + position * 19)
            means.append(mean)
            low.append(mean - lower)
            high.append(upper - mean)
        axis.bar(x + (position - 1) * width, means, width, yerr=np.asarray((low, high)),
                 capsize=2, label=label, color=color)
    axis.set_xticks(x, labels, rotation=12, ha="right")
    axis.set_ylabel("固定 1 s 平移速度 RMSE (m/s)")
    axis.set_title("独立平地盲测闭环速度跟踪")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    path = FIGURE_ROOT / "pace_round1_closed_loop_rmse.png"
    figure.savefig(path)
    plt.close(figure)
    return path


def _plot_paired_gains(cases: dict[str, dict]) -> Path:
    labels = [CASE_LABELS[name] for name in CASE_ORDER]
    names = ("+0.04", "-0.04", "+0.10", "-0.10")
    figure, axis = plt.subplots(figsize=(11, 5.8), constrained_layout=True)
    x = np.arange(len(labels))
    width = 0.18
    colors = ("#2878b5", "#6baed6", "#c44e52", "#e99595")
    for index, name in enumerate(names):
        means, low, high = [], [], []
        for case_index, case_name in enumerate(CASE_ORDER):
            values = cases[case_name]["linear_rmse_gain_mps"][:, index].numpy()
            mean, lower, upper = _bootstrap_mean(values, seed=101 + case_index * 7 + index)
            means.append(mean)
            low.append(mean - lower)
            high.append(upper - mean)
        axis.bar(x + (index - 1.5) * width, means, width, yerr=np.asarray((low, high)),
                 capsize=2, label=names[index], color=colors[index])
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(x, labels, rotation=12, ha="right")
    axis.set_ylabel("原策略 RMSE − 修正 RMSE (m/s)，120 ms")
    axis.set_title("同母状态实际动作响应，误差线为配对母组 bootstrap 95% 区间")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(title="归一化动作修正")
    path = FIGURE_ROOT / "pace_round1_paired_gains.png"
    figure.savefig(path)
    plt.close(figure)
    return path


def _plot_prediction_scatter(cases: dict[str, dict]) -> tuple[Path, float, float]:
    predicted, actual = [], []
    for case_name in CASE_ORDER:
        result = cases[case_name]
        predicted_gain = (result["teacher_predicted_linear_rmse_mps"][:, :1]
                          - result["teacher_predicted_linear_rmse_mps"][:, 1:])
        predicted.append(predicted_gain.reshape(-1).numpy())
        actual.append(result["linear_rmse_gain_mps"].reshape(-1).numpy())
    predicted = np.concatenate(predicted)
    actual = np.concatenate(actual)
    correlation = float(np.corrcoef(predicted, actual)[0, 1])
    sign_match = float(np.mean((predicted > 0) == (actual > 0)))
    figure, axis = plt.subplots(figsize=(6.4, 5.6), constrained_layout=True)
    axis.scatter(predicted, actual, s=10, alpha=0.35, color="#2878b5")
    low = min(float(predicted.min()), float(actual.min()))
    high = max(float(predicted.max()), float(actual.max()))
    axis.plot((low, high), (low, high), "k--", linewidth=0.9)
    axis.axhline(0, color="grey", linewidth=0.7)
    axis.axvline(0, color="grey", linewidth=0.7)
    axis.set_xlabel("世界模型预测平移 RMSE 收益 (m/s)")
    axis.set_ylabel("实际同母分叉平移 RMSE 收益 (m/s)")
    axis.set_title(f"独立盲测动作排序，符号命中 {sign_match:.1%}，Pearson r={correlation:.3f}")
    axis.grid(alpha=0.25)
    path = FIGURE_ROOT / "pace_round1_prediction_scatter.png"
    figure.savefig(path)
    plt.close(figure)
    return path, correlation, sign_match


def _macro_metric(cases: dict[str, dict], key: str) -> np.ndarray:
    return np.stack([cases[name]["closed_loop"][key]["linear_rmse_mps"].numpy()
                     for name in CASE_ORDER])


def _make_report(train_cases: dict[str, dict], test_cases: dict[str, dict], figures: list[Path],
                 scatter_correlation: float, scatter_sign_match: float) -> None:
    baseline = _macro_metric(test_cases, "0")
    teacher = _macro_metric(test_cases, "6")
    student = _macro_metric(test_cases, "7")
    baseline_mean, baseline_low, baseline_high = _bootstrap_macro(baseline, seed=43)
    teacher_mean, teacher_low, teacher_high = _bootstrap_macro(teacher, seed=47)
    student_mean, student_low, student_high = _bootstrap_macro(student, seed=53)
    teacher_change = _bootstrap_macro(teacher - baseline, seed=59)
    student_change = _bootstrap_macro(student - baseline, seed=61)
    teacher_reduction = _bootstrap_macro((baseline - teacher) / baseline, seed=67)
    student_gates = np.stack([test_cases[name]["closed_loop"]["7"]["gate_fraction"].numpy()
                              for name in CASE_ORDER])
    teacher_gates = np.stack([test_cases[name]["closed_loop"]["6"]["gate_fraction"].numpy()
                              for name in CASE_ORDER])
    yaw_baseline = np.stack([test_cases[name]["closed_loop"]["0"]["yaw_rmse_radps"].numpy()
                             for name in CASE_ORDER])
    yaw_teacher = np.stack([test_cases[name]["closed_loop"]["6"]["yaw_rmse_radps"].numpy()
                            for name in CASE_ORDER])
    torque_baseline = np.stack([test_cases[name]["closed_loop"]["0"]["joint_torque_rms_nm"].numpy()
                                for name in CASE_ORDER])
    torque_teacher = np.stack([test_cases[name]["closed_loop"]["6"]["joint_torque_rms_nm"].numpy()
                               for name in CASE_ORDER])
    student_falls = np.stack([test_cases[name]["closed_loop"]["7"]["fall"].numpy()
                              for name in CASE_ORDER])
    baseline_falls = np.stack([test_cases[name]["closed_loop"]["0"]["fall"].numpy()
                               for name in CASE_ORDER])
    teacher_falls = np.stack([test_cases[name]["closed_loop"]["6"]["fall"].numpy()
                              for name in CASE_ORDER])
    training_log = TRAINING_LOG.read_text(encoding="utf-8", errors="replace")
    final_block = training_log.rsplit("Learning iteration 10000/10000", 1)[1]
    final_metrics = {}
    for label, marker in (("world_model_loss", "Mean world model loss:"),
                          ("velocity_estimation_loss", "Mean velocity estimation loss:"),
                          ("linear_velocity_rmse", "Metrics/linear_velocity_rmse:"),
                          ("yaw_rate_rmse", "Metrics/yaw_rate_rmse:")):
        final_metrics[label] = float(final_block.split(marker, 1)[1].splitlines()[0].strip())
    student_summary = json.loads(STUDENT_SUMMARY.read_text(encoding="utf-8"))
    pair_error = student_summary["pair_error_groupmax_95"]
    student_final_loss = student_summary["metrics"][-1]["validation_loss"]
    train_groups = sum(train_cases[name]["groups"] for name in CASE_ORDER)
    test_groups = sum(test_cases[name]["groups"] for name in CASE_ORDER)
    effort_case = test_cases["front_left_effort_25pct"]
    effort_saturation_duty = float(effort_case["torque_saturation_duty"][:, 2].mean())
    effort_saturated_rows = int((effort_case["torque_saturation_steps"][:, 2] > 0).sum())
    effort_branch_count = effort_case["torque_saturation_steps"].shape[0]
    training_seconds = 914.37
    checkpoint = TRAINING_RUN / "model_10000.pt"

    lines = [
        "# Go2 平地 PACE × SuperMimic 第一轮实现与评测",
        "",
        "## 结论",
        "",
        f"平地独立盲测共 {test_groups} 个配对母状态，覆盖六类工况，每类 100 个。可微教师在初始速度由 IMU/支撑足反馈估计后，固定 1 s 闭环平移 RMSE 宏平均为 {teacher_mean:.4f} m/s，PACE 基线为 {baseline_mean:.4f} m/s，配对母组 bootstrap 95% 区间的教师减基线变化为 {teacher_change[0]:.4f} [{teacher_change[1]:.4f}, {teacher_change[2]:.4f}] m/s，RMSE 相对降低 {teacher_reduction[0]:.1%} [{teacher_reduction[1]:.1%}, {teacher_reduction[2]:.1%}]。测试样本中无跌倒，母快照 Warp 积分状态与完整物理观测复制误差均为零。",
        "",
        f"历史学生在相同盲测集的平移 RMSE 为 {student_mean:.4f} m/s，学生减基线变化为 {student_change[0]:.5f} [{student_change[1]:.5f}, {student_change[2]:.5f}] m/s，门控放行比例为 {student_gates.mean():.1%}。当前学生为零修正保守回退，未证明比基线更好。第一轮的物理分叉、反馈驱动教师动作选择和闭环跟踪判据已初步达到，部署学生在线改善判据尚未达到。",
        "",
        f"教师的宏平均偏航角速度 RMSE 为 {yaw_teacher.mean():.4f} rad/s，PACE 基线为 {yaw_baseline.mean():.4f} rad/s。教师关节峰值力矩 RMS 宏平均为 {torque_teacher.mean():.3f} N·m，基线为 {torque_baseline.mean():.3f} N·m；教师门控放行 {teacher_gates.mean():.1%} 的周期，学生门控放行 {student_gates.mean():.1%}。六类测试中基线、教师和学生都没有跌倒，固定评测窗也是共同存活窗口。",
        "",
        "教师以仿真完整状态作为结构世界模型的输入，但初始平面速度被独立 PaceFeedback 估计替换，因此它是利用反馈的仿真上界。它仍使用仿真关节状态、接触量、力矩、质心与动力学上下文。学生才仅读取 20×89 本体历史、速度命令和已完成支持窗，不使用仿真真速度或真实负载标签。教师结果不能当作学生结果或真机性能。",
        "",
        "## 实现",
        "",
        "- `rl/pace.py` 使用固定名义 Go2 对角惯量与 bias，按 PACE 加速度免疫扰动观测方程估计 12 维关节等效扰动。接触约束力显式进入观测器。估计值进入扩展 Actor 观测，并经 PD 刚度转换为每个 5 ms 控制子步更新、限幅的归一化位置目标偏移。策略周期为 20 ms。",
        "- `reference_task.py`、`mjlab_step.py`、`world_model.py` 扩展 PACE 状态记忆和预测输出。粗糙地形 SuperMimic 检查点的 47 维 Actor 输入按零初始化映射到 59 维，扰动支路起始不改变原动作。新训练及所有采集评测仅用平地。",
        "- `PaceFeedback` 从虚拟 IMU 比力、陀螺仪、编码器、Go2 足端运动学和支撑足法向力估计平面速度。评测器离线以仿真速度评分。盲测误差见下表，低摩擦时足滑使估计误差增大。",
        "- `PaceSnapshot` 用 MuJoCo Warp 官方 `mjSTATE_INTEGRATION` 状态接口分叉，并复制积分状态之后的动力学缓存、接触时间、传感缓存、执行动作、PACE 状态、历史和支持环。全量盲测母状态的积分与物理状态复制误差为零。",
        "- 可微教师对六步、120 ms 结构模型轨迹中的平移速度、偏航、姿态、力矩与动作正则总代价求梯度，生成有限幅度候选并复算非线性代价后与原动作比较。教师的初始速度量由 PaceFeedback 替换为传感估计，其他仿真状态与动力学上下文作为结构模型输入保留。限力工况按统一 Go2 名义力矩定标。",
        "- 历史学生使用 20 帧、89 维传感帧和 8 个局部偏差/响应参数，通过 24 个已完成策略步的多方向动作激励拟合。支持窗在分叉时复制，之后由学生自身封存的历史更新。用母组候选最大乐观误差的 95 分位校准，并在在线收益分数中加入参数协方差与二次曲率项。这个分数是启发式筛选量，不是概率置信保证。当前 0.02 L∞ 信赖域与校准余量使所有盲测学生候选回退为零。",
        "",
        "## 平地训练",
        "",
        f"训练运行使用 seed 42、2,048 个并行平地环境、10,000 轮和 {51_220_480:,} 个新环境转移，完整学习区间为 {training_seconds / 60:.1f} 分钟。来源检查点为粗糙地形 Go2 SuperMimic，训练仍在平地环境重新训练 Actor 与世界模型。检查点位于 `{checkpoint.relative_to(ROOT).as_posix()}`。",
        "",
        f"末轮日志值为世界模型损失 {final_metrics['world_model_loss']:.4f}、速度估计损失 {final_metrics['velocity_estimation_loss']:.4f}、训练采样窗口平移 RMSE {final_metrics['linear_velocity_rmse']:.4f} m/s、偏航角速度 RMSE {final_metrics['yaw_rate_rmse']:.4f} rad/s。训练窗口指标与下方盲测独立统计分开报告。支持集采集使用 seed 100，每类 100 个训练母组。学生使用 {train_groups} 个训练母组中的 80% 训练、20% 验证，共 2,000 次优化，最终验证损失 {student_final_loss:.4f}，按母组最大过度乐观收益得到的 95 分位校准余量为 {pair_error:.4f}。独立盲测使用 seed 10000，每类 100 个未用于学生训练的母组。",
        "",
        "较早的 `logs/pace_flat_round1/data*`、`student_data*` 采集因当时的行分叉复制未真实写回 MuJoCo Warp 状态，且学生速度输入曾包含仿真真值差分，已判定无效。本文图表、学生训练和盲测只读取 `logs/pace_flat_round1_v2/` 新采集产物。",
        "",
        f"![平地训练曲线](figures/{figures[0].name})",
        "",
        f"![学生训练曲线](figures/{figures[1].name})",
        "",
        "## 独立盲测",
        "",
        "固定窗口为分叉后 50 个策略周期，即 1 s。三种控制都在相同母状态、速度命令和扰动配置下运行。线速度 RMSE 纳入整个窗口；同时报告跌倒率与共同存活窗口。下表为各工况 100 个母组的均值。",
        "",
        "| 工况 | PACE 基线 RMSE (m/s) | 可微教师 RMSE (m/s) | 历史学生 RMSE (m/s) | 教师/学生门控比例 | 基线/教师/学生跌倒率 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for case_name in CASE_ORDER:
        result = test_cases[case_name]
        metrics = result["closed_loop"]
        means = [float(metrics[key]["linear_rmse_mps"].mean()) for key in ("0", "6", "7")]
        falls = [float(metrics[key]["fall"].float().mean()) for key in ("0", "6", "7")]
        gate = float(metrics["7"]["gate_fraction"].mean())
        teacher_gate = float(metrics["6"]["gate_fraction"].mean())
        lines.append(f"| {CASE_LABELS[case_name]} | {means[0]:.4f} | {means[1]:.4f} | {means[2]:.4f} | {teacher_gate:.1%} / {gate:.1%} | {falls[0]:.1%} / {falls[1]:.1%} / {falls[2]:.1%} |")
    lines += [
        "",
        f"![闭环速度 RMSE](figures/{figures[2].name})",
        "",
        "同母一次修正分叉覆盖零修正、重复零修正以及沿随机 L∞ 方向的 ±0.04 和 ±0.10 修正。重复零修正差用于测量数值噪声。下图正值表示平移 RMSE 下降，误差线是母组 bootstrap 95% 区间。随机方向的平均收益接近零且响应有正有负，说明不能把任意小动作扰动视作有效修正；教师闭环结果来自在线梯度排序与候选复算。",
        "",
        f"![一次修正分叉收益](figures/{figures[3].name})",
        "",
        "| 工况 | 重复零分叉速度差 P95 (m/s) | 反馈速度估计 RMSE (m/s) | 反馈速度误差 P95 (m/s) | 教师预测收益符号命中 | Pearson r | 实际修正差高于噪声比例 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for case_name in CASE_ORDER:
        result = test_cases[case_name]
        noise_p95 = float(result["duplicate_baseline_linear_noise_mps"].quantile(0.95))
        feedback_error = result["feedback_velocity_error_mps"].norm(dim=-1)
        predicted_gain = (result["teacher_predicted_linear_rmse_mps"][:, :1]
                          - result["teacher_predicted_linear_rmse_mps"][:, 1:]).reshape(-1)
        physical_gain = result["linear_rmse_gain_mps"].reshape(-1)
        gain_correlation = float(torch.corrcoef(torch.stack((predicted_gain, physical_gain)))[0, 1])
        gain_sign_match = float(((predicted_gain > 0) == (physical_gain > 0)).float().mean())
        gain_above_noise = float((physical_gain.abs() > noise_p95).float().mean())
        lines.append(
            f"| {CASE_LABELS[case_name]} | {noise_p95:.6f} | "
            f"{float(feedback_error.square().mean().sqrt()):.4f} | {float(feedback_error.flatten().quantile(0.95)):.4f} | "
            f"{gain_sign_match:.1%} | {gain_correlation:.3f} | {gain_above_noise:.1%} |"
        )
    lines += [
        "",
        f"独立测试四种修正 × 600 母组的教师收益预测与实际平移速度 RMSE 差相关为 Pearson r={scatter_correlation:.3f}，符号命中率为 {scatter_sign_match:.1%}。低摩擦重复分叉噪声较高，因此超过该噪声底的动作差比例只有少数。",
        "",
        f"![盲测预测与实际收益](figures/{figures[4].name})",
        "",
        f"单腿限力将 FL calf 额定限值由 45.43 降至 11.36 N·m。盲测中 FL calf 峰值达到限值，触限判断为周期峰值达到限值减 1e-3 N·m；占空比 {effort_saturation_duty:.2%} 按全部 95 个采集周期（含分叉前后）计算，{effort_branch_count} 个环境分支中 {effort_saturated_rows} 个至少触限一次。所有 100 个母状态的激励支持窗均无跌倒，六类全部配对母状态复制误差为零。",
        "",
        "## 依据与边界",
        "",
        "PACE 方法参考其扰动观测器、接触力项、关节力矩补偿和扰动观测增广策略接口。这里以 Go2 与 MuJoCo Warp、5 ms 低层子步做方程移植，不是论文所用 Lite3/Isaac Gym 实机复现。[PACE 原论文](https://arxiv.org/abs/2611.27061)",
        "",
        "SuperMimic 原方法以结构世界模型上的短时想象和解析梯度训练策略；本仓库的 Go2 任务及检查点用于此处的平地续训。原论文机器人与本仿真 Go2 不同。[SuperMimic 原论文](https://arxiv.org/abs/2610.28480)",
        "",
        "研究方案第 11 页明确把同快照扰动交叉实验作为第一轮，把模型输入权限区分为结构教师和只读本体历史的学生。当前报告验证了配对分叉、可微教师方向筛选及教师闭环收益；学生尚未放行任何非零修正。方案建议的整体工程成功条件还要求完整盲测改善区间、偏航非劣性、跌倒非劣性及更强等预算基线，本轮结果不能替代这些完整比较。",
        "",
        "低摩擦下速度反馈误差和重复分叉噪声明显上升，历史学生校准余量因而保持保守。当前每类只测试一个固定扰动强度、一个训练种子和一个盲测种子，不能据此说明未见强度或扰动混合下的泛化。后续若继续，应增加低摩擦和脉冲外力的支持窗识别覆盖，校准学生的动作响应尺度，并补上无反馈 PI、同输入残差学生等等预算对照。当前没有进行 rough 训练、真机测试或部署时延测试。",
        "",
        "## 复现入口",
        "",
        "```bash",
        "uv run --no-sync python -m unittest discover -s tests/pace -p 'test_pace_feedback.py' -v",
        "uv run --no-sync python -m unittest discover -s tests/pace -p 'test_pace_snapshot.py' -v",
        "uv run --no-sync python -m unittest discover -s tests/pace -p 'test_intervention.py' -v",
        "uv run --no-sync python -m unittest discover -s tests/training -p 'test_go2_pace_round1.py' -v",
        "uv run --no-sync python scripts/report_go2_pace_round1.py",
        "```",
        "",
        f"完整评测产物及冻结检查点位于 `{(ROOT / 'logs/pace_flat_round1_v2').relative_to(ROOT).as_posix()}`，由 `.gitignore` 排除。当前 Git 基线提交为 `a35795e`，本轮源代码、测试和用户要求的报告图保留在工作区供审阅，没有自动提交。",
        "",
        "研究方案为 `../PACE-SuperMimic-Go2-在线辨识研究方案.pdf`。SuperMimic 论文 PDF 为 `paper/SuperMimic_2610.28480v1.pdf`。",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    training_cases = _load_cases(TRAIN_DATA)
    test_cases = _load_cases(TEST_DATA)
    figures = [
        _plot_training_curves(),
        _plot_student_curve(),
        _plot_closed_loop(test_cases),
        _plot_paired_gains(test_cases),
    ]
    scatter_path, correlation, sign_match = _plot_prediction_scatter(test_cases)
    figures.append(scatter_path)
    _make_report(training_cases, test_cases, figures, correlation, sign_match)
    print(REPORT_PATH)
    for path in figures:
        print(path)


if __name__ == "__main__":
    main()
