#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/tyh/projects/petroleum/code/GAN-DFN"
cd "${ROOT}"
PYTHON_BIN="${PYTHON_BIN:-/home/tyh/anaconda3/envs/gan-dfn/bin/python3}"

UNIFIED_ROOT="太古界/unified_window/output/taigu_unified_top300_base600_multilog_v1"
SOURCE_DIR="${UNIFIED_ROOT}/step9_sections_5km_style_v5_display_track"
OUTPUT_DIR="${UNIFIED_ROOT}/step9_sections_5km_style_v6_small2x_legacy_medium_large"
TRANSPLANT_DIR="${UNIFIED_ROOT}/dfn_v6_small2x_legacy_transplant"
CONFIG="太古界/supp_layer/configs/taigu_unified_step9_scale_wiggle_5km_style_v6_small2x_legacy_medium_large.json"
LEGACY_INTERSECTIONS="太古界/supp_layer/output/taigu_supp_step9_layered_v6_5km_faults_all_scales_large_outline_style_v4_layer_density/intersections/dfn_intersections.csv"
CURRENT_PATCHES="${UNIFIED_ROOT}/step8/well_corrected_dfn_fracture_patches.csv"
CURRENT_VTK="${UNIFIED_ROOT}/step8/well_corrected_dfn_raw_time.vtk"
WELL_SEGMENTS="太古界/step2_well_log_segments/output/taigu_step2_multilog_v1/埕北古斜405"

mkdir -p "${OUTPUT_DIR}/section_samples" "${TRANSPLANT_DIR}"
cp "${SOURCE_DIR}/display_well_track.csv" "${OUTPUT_DIR}/display_well_track.csv"
cp "${SOURCE_DIR}/section_samples/obn_5km_dfn_2236_4496_pad20ms.npz" \
  "${OUTPUT_DIR}/section_samples/obn_5km_dfn_2236_4496_pad20ms.npz"

"${PYTHON_BIN}" 太古界/tools/build_taigu_small_density_supplement.py \
  --current-patches-csv "${CURRENT_PATCHES}" \
  --legacy-intersections "${LEGACY_INTERSECTIONS}" \
  --well-segments-dir "${WELL_SEGMENTS}" \
  --output-csv "${OUTPUT_DIR}/small_density_supplement.csv" \
  --summary-json "${OUTPUT_DIR}/small_density_supplement_summary.json" \
  --block-x-min 663454.1449283627 --block-x-max 668454.1449283627 \
  --block-y-min 4239258.704372661 --block-y-max 4244258.704372661 \
  --base-copy-factor 1 \
  --legacy-large-radius-m 100 \
  --legacy-large-target-quantile 0.75 \
  --max-extra-per-anchor 60

"${PYTHON_BIN}" 太古界/tools/transplant_legacy_medium_large_traces.py \
  --legacy-intersections "${LEGACY_INTERSECTIONS}" \
  --current-vtk "${CURRENT_VTK}" \
  --well-segments-dir "${WELL_SEGMENTS}" \
  --output-dir "${TRANSPLANT_DIR}" \
  --small-supplement-csv "${OUTPUT_DIR}/small_density_supplement.csv"

"${PYTHON_BIN}" 太古界/supp_layer/plot_supp_step9_scale_wiggle.py \
  --config "${CONFIG}" \
  --section-window-m 5000 \
  --dfn-time-padding-ms 20 \
  --section-time-mode dfn_extent_plus_padding

"${PYTHON_BIN}" scripts/build_step9_5km_legends.py \
  --taigu-output "${OUTPUT_DIR}" \
  --taigu-well-label "埕北古斜405井轨迹"
