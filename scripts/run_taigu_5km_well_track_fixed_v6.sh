#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/tyh/projects/petroleum/code/GAN-DFN"
cd "${ROOT}"
PYTHON_BIN="${PYTHON_BIN:-/home/tyh/anaconda3/envs/gan-dfn/bin/python3}"

UNIFIED_ROOT="太古界/unified_window/output/taigu_unified_top300_base600_multilog_v1"
SOURCE_DIR="${UNIFIED_ROOT}/step9_sections_5km_style_v5_display_track"
OUTPUT_DIR="${UNIFIED_ROOT}/step9_sections_5km_style_v6_well_track_fixed"
CONFIG="太古界/supp_layer/configs/taigu_unified_step9_scale_wiggle_5km_style_v6_well_track_fixed.json"
STEP2_ROOT="太古界/step2_well_log_segments/output/taigu_step2_multilog_v1/埕北古斜405"

mkdir -p "${OUTPUT_DIR}/section_samples"
cp "${SOURCE_DIR}/section_samples/obn_5km_dfn_2236_4496_pad20ms.npz" \
  "${OUTPUT_DIR}/section_samples/obn_5km_dfn_2236_4496_pad20ms.npz"

"${PYTHON_BIN}" scripts/build_large_section_display_well_track.py \
  --mode taigu \
  --top-time-ms 2236 \
  --target-track "${STEP2_ROOT}/埕北古斜405_seg_001.csv" \
  --target-track "${STEP2_ROOT}/埕北古斜405_seg_002.csv" \
  --target-track "${STEP2_ROOT}/埕北古斜405_seg_003.csv" \
  --target-track "${STEP2_ROOT}/埕北古斜405_seg_004.csv" \
  --deviation-file "/data/shared/project-oil/wx数据/埕岛太古界/补充井位曲线-20260709/CBGX405.prn" \
  --output-csv "${OUTPUT_DIR}/display_well_track.csv" \
  --output-summary "${OUTPUT_DIR}/display_well_track_summary.json"

"${PYTHON_BIN}" 太古界/supp_layer/plot_supp_step9_scale_wiggle.py \
  --config "${CONFIG}" \
  --section-window-m 5000 \
  --dfn-time-padding-ms 20 \
  --section-time-mode dfn_extent_plus_padding
