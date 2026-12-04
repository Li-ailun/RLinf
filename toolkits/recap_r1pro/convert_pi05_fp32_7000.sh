#!/usr/bin/env bash
set -euo pipefail

readonly RLINF_ROOT="/home/lixiang/PROJECT/RLinf"
readonly SOURCE_MODEL="/home/lixiang/PROJECT/openpi/checkpoints/pi05-fp32-7000"
readonly SOURCE_NORM_STATS="${SOURCE_MODEL}/assets/lixiang/stack_plates_and_cups_16d/norm_stats.json"
readonly OUTPUT_MODEL="${RLINF_ROOT}/checkpoints/openpi/pi05-r1pro-16d-fp32-7000"
readonly OUTPUT_NORM_STATS="${OUTPUT_MODEL}/lixiang/stack_plates_and_cups_16d/norm_stats.json"

test -d "${SOURCE_MODEL}/params"
test -f "${SOURCE_NORM_STATS}"
if test -e "${OUTPUT_MODEL}/model.safetensors"; then
  echo "Refusing to overwrite existing checkpoint: ${OUTPUT_MODEL}/model.safetensors" >&2
  exit 2
fi

cd "${RLINF_ROOT}"
export JAX_PLATFORMS=cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false

"${RLINF_ROOT}/.venv/bin/python" -m rlinf.utils.ckpt_convertor.openpi.convert \
  --mode jax_to_openpi \
  --input-model "${SOURCE_MODEL}" \
  --input-norm-stats "${SOURCE_NORM_STATS}" \
  --output-model "${OUTPUT_MODEL}" \
  --output-norm-stats "${OUTPUT_NORM_STATS}" \
  --action-dim 32 \
  --action-horizon 50 \
  --max-token-len 200 \
  --paligemma-variant gemma_2b \
  --action-expert-variant gemma_300m \
  --dtype float32

"${RLINF_ROOT}/.venv/bin/python" \
  "${RLINF_ROOT}/toolkits/recap_r1pro/verify_pi05_r1pro_16d_conversion.py" \
  --source-norm-stats "${SOURCE_NORM_STATS}" \
  --output-model "${OUTPUT_MODEL}" \
  --output-norm-stats "${OUTPUT_NORM_STATS}"
