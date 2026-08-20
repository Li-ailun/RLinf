#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/lixiang/PROJECT/RLinf"
OUT_ROOT="$ROOT/myscripts/RTC_backups/snapshots"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$OUT_ROOT/$STAMP"

mkdir -p "$OUT/files" "$OUT/existing_backups"

FILES=(
  "myscripts/inference_tools/r1pro_ros_client_node.py"
  "myscripts/inference_tools/serve_r1pro_policy.py"
  "myscripts/inference_tools/run_r1pro_policy_server.sh"
  "myscripts/record_tools/run_r1pro_recap_rollout.sh"
  "rlinf/models/embodiment/openpi_cfg/cfg_rtc_sampler.py"
  "rlinf/models/embodiment/openpi_cfg/openpi_cfg_action_model.py"
  "rlinf/models/embodiment/openpi_cfg/r1pro_policy_adapter.py"
)

cd "$ROOT"

for rel in "${FILES[@]}"; do
  if [[ -f "$rel" ]]; then
    mkdir -p "$OUT/files/$(dirname "$rel")"
    cp -a "$rel" "$OUT/files/$rel"
  else
    echo "[WARN] missing current file: $rel"
  fi
done

# 收集此前性能优化 / RTC 修改产生的 purpose+timestamp 备份。
while IFS= read -r -d '' f; do
  rel="${f#$ROOT/}"
  mkdir -p "$OUT/existing_backups/$(dirname "$rel")"
  cp -a "$f" "$OUT/existing_backups/$rel"
done < <(
  find \
    "$ROOT/myscripts/inference_tools" \
    "$ROOT/rlinf/models/embodiment/openpi_cfg" \
    -maxdepth 1 \
    -type f \
    \( -name '*.bak_*' -o -name '*.backup_*' \) \
    -print0
)

git status --short > "$OUT/git_status.txt"
git diff > "$OUT/working_tree.diff"

{
  echo "RTC snapshot: $STAMP"
  echo "Root: $ROOT"
  echo
  echo "===== git HEAD ====="
  git rev-parse HEAD
  echo
  echo "===== branch ====="
  git branch --show-current
  echo
  echo "===== runtime contract ====="
  echo "rate_hz=15"
  echo "async_prefetch_steps=6"
  echo "requery_steps=10"
  echo "planned RTC handoff delay=4"
  echo "component torch.compile=max-autotune"
} > "$OUT/manifest.txt"

find "$OUT/files" "$OUT/existing_backups" \
  -type f -print0 \
  | sort -z \
  | xargs -0 sha256sum \
  > "$OUT/SHA256SUMS.txt"

echo "[PASS] RTC snapshot created:"
echo "  $OUT"
echo
echo "Files:"
find "$OUT" -maxdepth 3 -type f | sort
