#!/bin/bash
# Copyright (c) 2026-2027 zh
# 仓库根目录使用 bash scripts/reproduce_round4.sh verify 或 full 新实验名。
# full 使用独立副本，只读取已有三轮依赖。figure 从已有架构图规格生成可编辑图件。
set -euo pipefail
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
mode=${1:?expected verify, figure or full}
case "$mode" in
    full)
        name=${2:?supply an unused name}
        [[ "$name" =~ ^[A-Za-z0-9_-]+$ ]]
        parent="$PWD"
        run="$parent/logs/round4/replays/$name"
        mkdir -p "$parent/logs/round4/replays"
        mkdir "$run"
        cp -a agents src scripts tests "$run/"
        mkdir -p "$run/logs" "$run/docs/figures/round4"
        cp docs/figures/round4/*.yaml docs/figures/round4/figures.tex "$run/docs/figures/round4/"
        for dir in .venv model logs/pace_flat_round1_v2 logs/round2 logs/round3; do
            ln -s "$parent/$dir" "$run/$dir"
        done
        cd "$run"
        ;;
    verify) test -f logs/round4/lock.json ;;
    figure) test -f logs/round4/phases/48201.pt ;;
    *) exit 2 ;;
esac
py=.venv/bin/python
d=logs/round4
mkdir -p "$d/tmp" "$d/mpl"
export MPLCONFIGDIR="$PWD/$d/mpl" TMPDIR="$PWD/$d/tmp"
if [[ "$mode" == figure ]]; then
    # 将新图写入单独目录，防止覆盖已经手动编辑的 PPTX。
    f=docs/figures/round4
    sk="$HOME/.codex/skills/cvpr-figure/scripts"
    dst="$d/render_${2:?supply an unused name}"
    [[ "$2" =~ ^[A-Za-z0-9_-]+$ ]]
    mkdir "$dst"
    cp "$f"/*.yaml "$f"/{branches,sensors}.png "$dst/"
    for fig in offline online; do
        python3 "$sk/render.py" "$dst/$fig.yaml" -o "$dst/$fig" -f svg,pdf,png,pptx --dpi 600
        python3 "$sk/validate.py" "$dst/$fig.yaml" --svg "$dst/$fig.svg"
    done
    exit
fi
if [[ "$mode" == full ]]; then
    exec > >(tee "$d/full.log") 2>&1
    bash scripts/build_round3.sh
    bash scripts/build_round4.sh
    "$py" -m unittest discover -s tests/round4 -p test_physics.py -v
    for op in run stats context context-stats decompose states; do
        "$py" scripts/round4_legacy.py "$op" --device cuda
    done
    "$py" scripts/round4_observer.py --collect
    "$py" scripts/round4_observer.py --summary
    for stage in dev phase solver; do
        "$py" scripts/round4_gradient.py "$stage"
        "$py" scripts/round4_gradient_metrics.py "$stage"
        "$py" scripts/round4_gradient_verify.py "$stage"
    done
    "$py" scripts/round4_collect.py
    "$py" scripts/round4_probe.py
    "$py" -m unittest discover -s tests/round4 -p test_training.py -v
    # 原运行用 665 秒软预算，联合执行 15504 次更新。重放固定更新数，使用时长参数可另行做预算实验。
    "$py" -u scripts/train_round4.py --steps 15504 > "$d/training.log" 2>&1
    "$py" scripts/round4_calibrate.py
    "$py" scripts/round4_run.py develop
    "$py" scripts/round4_extend.py
    "$py" scripts/round4_gain.py
    "$py" scripts/round4_select.py
    "$py" scripts/round4_run.py freeze
    "$py" scripts/audit_round4.py
    for stage in closed long; do
        "$py" scripts/round4_run.py "$stage" --threads 10
        "$py" scripts/round4_stats.py "$stage"
    done
    "$py" scripts/round4_gradient.py formal
    "$py" scripts/round4_gradient_metrics.py formal
    "$py" scripts/round4_gradient_verify.py formal
    "$py" scripts/round4_gradient_efficiency.py
    "$py" scripts/round4_gradient_windows.py
    "$py" scripts/round4_timing.py
    "$py" scripts/round4_lineage.py
    "$py" scripts/round4_mechanism.py
    "$py" scripts/round4_tables.py
    "$py" scripts/round4_gradient_figures.py
    "$py" scripts/round4_figures.py
    "$py" scripts/round4_crops.py
else
    "$py" scripts/audit_round4.py
fi
"$py" scripts/round4_verify.py
echo "Verified $PWD"
