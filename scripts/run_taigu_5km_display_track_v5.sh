#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/tyh/projects/petroleum/code/GAN-DFN"
cd "${ROOT}"
PYTHON_BIN="${PYTHON_BIN:-/home/tyh/anaconda3/envs/gan-dfn/bin/python3}"

UNIFIED_ROOT="太古界/unified_window/output/taigu_unified_top300_base600_multilog_v1"
SOURCE_DIR="${UNIFIED_ROOT}/step9_sections_5km_style_v4_expanded"
OUTPUT_DIR="${UNIFIED_ROOT}/step9_sections_5km_style_v5_display_track"
CONFIG="太古界/supp_layer/configs/taigu_unified_step9_scale_wiggle_5km_style_v5_display_track.json"

mkdir -p "${OUTPUT_DIR}/section_samples"
cp "${SOURCE_DIR}/section_samples/obn_5km_dfn_2236_4496_pad20ms.npz" \
  "${OUTPUT_DIR}/section_samples/obn_5km_dfn_2236_4496_pad20ms.npz"

"${PYTHON_BIN}" 太古界/supp_layer/plot_supp_step9_scale_wiggle.py \
  --config "${CONFIG}" \
  --section-window-m 5000 \
  --dfn-time-padding-ms 20 \
  --section-time-mode dfn_extent_plus_padding
