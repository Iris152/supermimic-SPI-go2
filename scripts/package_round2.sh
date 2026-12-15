#!/bin/bash
# Copyright (c) 2026-2027 zh
# 在仓库根目录执行 bash scripts/package_round2.sh ../go2-round2.tar.zst
set -euo pipefail
archive=${1:?supply destination .tar.zst}
test ! -e "$archive"
test "$(git branch --show-current)" = pace-supermimic-go2-round2-unprivileged
test -z "$(git status --porcelain)"
r=logs/round2/v1
test "$(cat "$r/blind.exit")" = 0
test -s "$r/summary.json"
test -s docs/pace_supermimic_round2_report.md
test -s docs/round2_ablation_report.md
git rev-parse HEAD > "$r/release_revision.txt"
git diff --stat b53237b HEAD > "$r/release_diff.txt"
# 仓库文件和必要的一轮快照，含独立实验产物。历史分支及同机其他目录不打包。
(
  git ls-files -z
  printf '%s\0' logs/pace_flat_round1_v2/pace_go2_flat/*/{model_10000.pt,task_config.json}
  printf '%s\0' logs/round2/pilot.log docs/work/design/pace_round2.md docs/work/review/{offline,sensor,deploy}.md
  find "$r" -type f ! -name '*.pid' ! -path "$r/mpl/*" ! -path "$r/refine/*" -print0
) | tar --null --no-recursion --files-from=- --transform='s,^,quadruped_supermimic-main/,' -cf - | zstd -1 -T4 -o "$archive"
zstd -dc "$archive" | tar -tf - > "$archive.files"
grep -E '(/(actor|train|val)\.pt$|/blind/full_[0-9]+\.npz$|/student.pt$|/model_10000.pt$|round2.*md$)' "$archive.files"
du -h "$archive"
