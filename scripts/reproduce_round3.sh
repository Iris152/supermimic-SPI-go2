#!/bin/bash
# Copyright (c) 2026-2027 zh
# 仓库根目录运行 bash scripts/reproduce_round3.sh verify，或 full 新实验名。
# full 仅在独立子目录中构建和训练，仅读取已交付的前两轮依赖。
set -euo pipefail
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mode=${1:?expected verify or full}
case "$mode" in
  full)
    name=${2:?supply an unused run name}
    [[ "$name" =~ ^[A-Za-z0-9_-]+$ ]]
    parent="$PWD"
    run="$parent/logs/round3/replays/$name"
    mkdir -p "$parent/logs/round3/replays"
    mkdir "$run"
    cp -a agents src scripts tests "$run/"
    mkdir -p "$run/logs"
    for dir in .venv model logs/round2 logs/pace_flat_round1_v2; do
        ln -s "$parent/$dir" "$run/$dir"
    done
    cd "$run"
    ;;
  verify) test -f logs/round3/lock.json ;;
  *) exit 2 ;;
esac
py=.venv/bin/python
d=logs/round3
mkdir -p "$d"/{audit,observer,mpl,gradient}
export MPLCONFIGDIR="$PWD/$d/mpl" TMPDIR="$PWD/$d/audit"
if [[ "$mode" == full ]]; then
    bash scripts/build_round2.sh
    bash scripts/build_round3.sh
    "$py" -m unittest discover -s tests/round3 -v >"$d/precheck.log" 2>&1
    "$py" scripts/round3_gradient.py dev >"$d/gradient/dev31.log" 2>&1
    "$py" scripts/round3_gradient_metrics.py dev >"$d/gradient/dev31_summary.log"
    "$py" scripts/round3_observer.py >"$d/observer/collect.log"
    "$py" -u scripts/round3_actor_train.py --steps 34400 >"$d/actor_train.log" 2>&1
    "$py" -u scripts/round3_collect.py "$d/data" >"$d/collect.log" 2>&1
    "$py" -u scripts/train_response3.py --steps 51204 >"$d/training.log" 2>&1
    for stage in simple extend develop freeze; do
        "$py" -u scripts/round3_run.py "$stage" >"$d/$stage.log" 2>&1
    done
fi
"$py" -m unittest discover -s tests/round3 -v >"$d/regression.log" 2>&1
"$py" scripts/round3_actor_verify.py "$d/actors" >"$d/actor_validation.log"
"$py" scripts/audit_round3.py --trained --lock "$d/lock.json" >"$d/audit_final.log" 2>&1
if [[ "$mode" == full ]]; then
    "$py" -u scripts/round3_run.py blind >"$d/blind_run.log" 2>&1
    "$py" -u scripts/round3_run.py long >"$d/long_run.log" 2>&1
    "$py" -u scripts/round3_gradient.py formal >"$d/gradient/formal.log" 2>&1
    "$py" -u scripts/round3_timing.py >"$d/timing.log"
    "$py" -u scripts/round3_calf.py >"$d/calf_study.log" 2>&1
    "$py" -u scripts/round3_routes.py >"$d/routes_check.log" 2>&1
fi
"$py" scripts/round3_observer.py --summarize >"$d/observer/rebuild.log"
"$py" scripts/round3_counterfactual.py >"$d/diagnostic.log"
"$py" scripts/round3_gradient_metrics.py formal >"$d/gradient/rebuild.log"
"$py" scripts/round3_gradient_verify.py >"$d/gradient/replay.log"
"$py" scripts/round3_decompose.py
"$py" scripts/round3_stats.py closed
"$py" scripts/round3_stats.py long
"$py" scripts/round3_late.py
"$py" -c 'from scripts.round3_calf import analyze; analyze()'
"$py" -c 'from scripts.round3_routes import summarize; summarize()'
"$py" scripts/validate_round3.py >"$d/validated.log"
"$py" scripts/round3_figures.py
"$py" scripts/round3_tables.py
printf 'Validated outputs in %s/%s\n' "$PWD" "$d"
