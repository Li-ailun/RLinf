#!/usr/bin/env bash
# Only trained native16 CFG checkpoints are accepted. No base-checkpoint fallback.
set -euo pipefail

if [[ $# -eq 0 || "$1" == --help || "$1" == -h ]]; then
  echo "Usage: bash $0 CHECKPOINT [--guidance-scale W] [--guidance-type positive|no_guide] [server options...]"
  echo "CHECKPOINT: global_step_N, its actor directory, or its full_weights.pt."
  if [[ $# -eq 0 ]]; then exit 2; fi
  exit 0
fi
checkpoint="$1"
shift
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
exec "$repo_root/.venv/bin/python" "$repo_root/myscripts/inference_tools/serve_r1pro_policy.py" \
  "$@" --checkpoint-dir "$checkpoint" --backend native16-cfg
