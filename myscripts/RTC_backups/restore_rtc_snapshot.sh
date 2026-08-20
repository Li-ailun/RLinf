#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/lixiang/PROJECT/RLinf"
SNAP_ROOT="$ROOT/myscripts/RTC_backups/snapshots"

if [[ $# -ne 1 ]]; then
  echo "Usage:"
  echo "  $0 YYYYMMDD_HHMMSS"
  echo
  echo "Available snapshots:"
  find "$SNAP_ROOT" -mindepth 1 -maxdepth 1 -type d -printf '  %f\n' | sort
  exit 1
fi

SNAP="$SNAP_ROOT/$1"

if [[ ! -d "$SNAP/files" ]]; then
  echo "[ABORT] snapshot not found: $SNAP"
  exit 1
fi

if [[ "${YES_RESTORE:-0}" != "1" ]]; then
  echo "[ABORT] restore is intentionally locked."
  echo
  echo "Review:"
  echo "  cat '$SNAP/manifest.txt'"
  echo "  cat '$SNAP/git_status.txt'"
  echo
  echo "Then explicitly run:"
  echo "  YES_RESTORE=1 $0 $1"
  exit 1
fi

cd "$ROOT"

# 回滚前再次保存当前状态，避免覆盖后无法回来。
"$ROOT/myscripts/RTC_backups/snapshot_rtc_stack.sh"

while IFS= read -r -d '' src; do
  rel="${src#$SNAP/files/}"
  dst="$ROOT/$rel"
  mkdir -p "$(dirname "$dst")"
  cp -a "$src" "$dst"
  echo "[RESTORE] $rel"
done < <(find "$SNAP/files" -type f -print0)

echo
echo "[PASS] restored RTC source snapshot: $1"
echo "Run tests before real-robot execution."
