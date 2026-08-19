#!/usr/bin/env bash
# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}/packages/openpi-client/src:${REPO_ROOT}:${PYTHONPATH:-}"

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 CHECKPOINT_DIR ASSETS_DIR [server arguments...]"
  exit 2
fi

CHECKPOINT_DIR="$1"
ASSETS_DIR="$2"
shift 2

exec "${REPO_ROOT}/.venv/bin/python" \
  "${REPO_ROOT}/myscripts/inference_tools/serve_r1pro_policy.py" \
  --checkpoint-dir "${CHECKPOINT_DIR}" \
  --assets-dir "${ASSETS_DIR}" \
  "$@"
