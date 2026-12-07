#!/usr/bin/env bash
# Explicit RLinf interpreter; never activate or alter the separate OpenPI env.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export REPO_PATH="$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/src:$REPO_ROOT/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="${RLINF_PYTHON:-$REPO_ROOT/.venv/bin/python}"

if [[ $# -eq 0 || "$1" == --help || "$1" == -h ]]; then
  echo "Usage: bash toolkits/recap_r1pro/run_native16_recap.sh {returns|value|advantages|cfg} [--smoke] [HYDRA_OVERRIDES...]"
  echo "Set RLINF_NATIVE_DATASET_PATH. Value/advantages also require RLINF_RETURN_MIN/MAX; advantages requires RLINF_VALUE_CHECKPOINT."
  exit 0
fi

stage="$1"
shift
smoke=false
if [[ "${1:-}" == --smoke ]]; then smoke=true; shift; fi
extra=()
case "$stage" in
  returns)
    entry=examples/offline_rl/advantage_labeling/recap/process/compute_returns.py
    config=recap_returns_r1pro_native16
    ;;
  value)
    entry=examples/offline_rl/advantage_labeling/recap/train_value.py
    config=recap_value_r1pro_native16
    ;;
  advantages)
    entry=examples/offline_rl/advantage_labeling/recap/process/compute_advantages.py
    config=recap_advantages_r1pro_native16
    # Always label ALL frames; --smoke only reduces inference batch size.
    if $smoke; then extra+=(advantage.batch_size=1); fi
    ;;
  cfg)
    entry=examples/offline_rl/policy_optimization/cfg_rl/train_cfg.py
    config=cfg_rl_r1pro_native16
    ;;
  *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac

if [[ "$stage" == value || "$stage" == cfg ]]; then
  # mktemp prevents two concurrent launches from mixing event/checkpoint files.
  log_root="${RLINF_LOG_ROOT:-$REPO_ROOT/logs/native16_recap}"
  mkdir -p -- "$log_root"
  log_dir="$(mktemp -d "$log_root/${stage}.XXXXXX")"
  extra+=("runner.logger.log_path=$log_dir")
  if $smoke; then
    extra+=(runner.max_steps=1 runner.save_interval=1 actor.global_batch_size=1
            cluster.component_placement.actor=0
            actor.optim.total_training_steps=1 actor.optim.lr_warmup_steps=0)
  fi
fi

cd -- "$REPO_ROOT"
exec "$PYTHON" -u "$REPO_ROOT/$entry" \
  --config-path "$REPO_ROOT/examples/offline_rl/config" --config-name "$config" \
  "${extra[@]}" "$@"
