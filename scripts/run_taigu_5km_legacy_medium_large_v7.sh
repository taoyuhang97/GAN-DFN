#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/tyh/projects/petroleum/code/GAN-DFN"
cd "${ROOT}"
PYTHON_BIN="${PYTHON_BIN:-/home/tyh/anaconda3/envs/gan-dfn/bin/python3}"

UNIFIED_ROOT="太古界/unified_window/output/taigu_unified_top300_base600_multilog_v1"
SOURCE_DIR="${UNIFIED_ROOT}/step9_sections_5km_style_v6_well_track_fixed"
OUTPUT_DIR="${UNIFIED_ROOT}/step9_sections_5km_style_v7_legacy_medium_large"
TRANSPLANT_DIR="${UNIFIED_ROOT}/legacy_medium_large_transplant_v1"
CONFIG="太古界/supp_layer/configs/taigu_unified_step9_scale_wiggle_5km_style_v7_legacy_medium_large.json"
LEGACY_INTERSECTIONS="太古界/supp_layer/output/taigu_supp_step9_layered_v6_5km_faults_all_scales_large_outline_style_v4_layer_density/intersections/dfn_intersections.csv"

mkdir -p "${OUTPUT_DIR}/section_samples" "${TRANSPLANT_DIR}"
cp "${SOURCE_DIR}/display_well_track.csv" "${OUTPUT_DIR}/display_well_track.csv"
cp "${SOURCE_DIR}/section_samples/obn_5km_dfn_2236_4496_pad20ms.npz" \
  "${OUTPUT_DIR}/section_samples/obn_5km_dfn_2236_4496_pad20ms.npz"

"${PYTHON_BIN}" 太古界/tools/transplant_legacy_medium_large_traces.py \
  --legacy-intersections "${LEGACY_INTERSECTIONS}" \
  --current-vtk "${UNIFIED_ROOT}/step8/well_corrected_dfn_raw_time.vtk" \
  --well-segments-dir "太古界/step2_well_log_segments/output/taigu_step2_multilog_v1/埕北古斜405" \
  --output-dir "${TRANSPLANT_DIR}"

"${PYTHON_BIN}" 太古界/supp_layer/plot_supp_step9_scale_wiggle.py \
  --config "${CONFIG}" \
  --section-window-m 5000 \
  --dfn-time-padding-ms 20 \
  --section-time-mode dfn_extent_plus_padding
