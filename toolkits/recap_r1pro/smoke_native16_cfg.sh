#!/usr/bin/env bash
# The round-trip regression doubles as the CPU smoke; it never binds a port.
set -euo pipefail
if [[ $# -ne 0 ]]; then echo "Usage: bash $0" >&2; exit 2; fi
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$HOME/.cache/openpi}"
if [[ "$OPENPI_DATA_HOME" != /* ]]; then OPENPI_DATA_HOME="$PWD/$OPENPI_DATA_HOME"; fi
tokenizer="$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model"
if [[ ! -f "$tokenizer" || ! -r "$tokenizer" ]]; then
  echo "Offline smoke requires an already-cached $tokenizer; no download attempted." >&2
  exit 1
fi
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 TORCH_COMPILE_DISABLE=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$repo_root:$repo_root/src:$repo_root/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
cd -- "$repo_root"
exec "$repo_root/.venv/bin/python" -m pytest -q -p no:cacheprovider \
  tests/unit_tests/test_r1pro_native_cfg_serving.py::test_trained_native_cfg_round_trip
