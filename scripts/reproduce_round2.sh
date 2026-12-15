#!/bin/bash
# Copyright (c) 2026-2027 zh
# 从完整交付目录，在仓库根目录执行 bash scripts/reproduce_round2.sh logs/round2/repeat
set -euo pipefail
r=${1:?please specify an unused output path under logs/round2}
test ! -e "$r"
mkdir -p "$r"
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MPLCONFIGDIR="$PWD/$r/mpl"
py=.venv/bin/python
bash scripts/build_round2.sh
"$py" -m unittest discover -s tests/round2 -v > "$r/precheck.log" 2>&1
"$py" -u scripts/round2_pilot.py > "$r/pilot.log" 2>&1
"$py" -u scripts/round2_actor.py "$r" > "$r/actor.log" 2>&1
"$py" -u scripts/round2_collect.py "$r" > "$r/collect.log" 2>&1
"$py" -u scripts/train_response2.py --data "$r" --out "$r/models" --seeds 31 41 51 --steps 38400 --device cuda:0 > "$r/train.log" 2>&1
"$py" -u scripts/evaluate_round2.py develop --root "$r" > "$r/develop.log" 2>&1
"$py" -u scripts/refine_round2.py "$r" > "$r/selection.log" 2>&1
"$py" -u scripts/verify_round2.py "$r" > "$r/verify.log" 2>&1
bash scripts/check_round2.sh "$r" selection > "$r/check.log" 2>&1
"$py" -u scripts/evaluate_round2.py blind --root "$r" --run selection --n 100 > "$r/blind.log" 2>&1
"$py" -u scripts/time_round2.py "$r" > "$r/timing.log" 2>&1
"$py" -u scripts/report_round2.py "$r" > "$r/report.log" 2>&1
"$py" -u scripts/tables_round2.py "$r" > "$r/tables.log" 2>&1
"$py" -u scripts/analyze_round2.py "$r" > "$r/diagnostics.log" 2>&1
"$py" -u scripts/validate_round2.py "$r" > "$r/validate.log" 2>&1
"$py" -u scripts/probe_round2.py "$r" > "$r/supplement.log" 2>&1
"$py" scripts/audit_round2.py --actor "$r/actor.pt" --checkpoint "$r/models/31/plain/student.pt" --selection "$r/supplement/settings.json" --output "$r/supplement/audit.json" >> "$r/supplement.log" 2>&1
