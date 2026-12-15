#!/bin/bash
# Copyright (c) 2026-2027 zh
# 运行 bash scripts/check_round2.sh logs/round2/v1 dev
set -eu
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
root=$1
run=$2
for seed in 31 41 51; do
    for arm in distill plain; do
        p="$root/audit_${seed}_$arm"
        .venv/bin/python scripts/audit_round2.py --actor "$root/actor.pt" --checkpoint "$root/models/$seed/$arm/student.pt" --selection "$root/$run/selection.json" --output "$p.json" > "$p.log" 2>&1
        tail -1 "$p.log"
    done
done
.venv/bin/python -m unittest discover -s tests/round2 -v > "$root/tests.log" 2>&1
tail -6 "$root/tests.log"
