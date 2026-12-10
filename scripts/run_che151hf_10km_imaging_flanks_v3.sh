#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/tyh/projects/petroleum/code/GAN-DFN"
cd "${ROOT}"
PYTHON_BIN="${PYTHON_BIN:-/home/tyh/anaconda3/envs/gan-dfn/bin/python3}"
FORMAL_ROOT="优化阶段二/正式主线"
PRESENTATION_ROOT="${FORMAL_ROOT}/output/step9_section_presentation/mine_v1"
SOURCE_DIR="${PRESENTATION_ROOT}/che151hf_10km_small40_size150_v2_fresh_intersections"
OUTPUT_DIR="${PRESENTATION_ROOT}/che151hf_10km_small40_size150_imaging_flanks_v3"
DERIVED_ROOT="${FORMAL_ROOT}/output/formal_mine_multiscale_flow_v1_seg1/step8_derived_small40pct_size150pct_scale_categories_v2"
STEP8_ROOT="${FORMAL_ROOT}/output/formal_mine_multiscale_flow_v1_seg1/step8_well_correction_small10x_medium_unlimited_v1"
IMAGING_GROUPS="${FORMAL_ROOT}/step3_imaging_supervision_samples/output/formal_rebuild/groups/车151HF_沙三段.csv"

if [[ -e "${OUTPUT_DIR}/scale_wiggle_summary.json" ]]; then
  echo "Completed output already exists: ${OUTPUT_DIR}" >&2
  exit 1
fi
mkdir -p "${OUTPUT_DIR}/section_samples" "${OUTPUT_DIR}/intersections"
cp "${SOURCE_DIR}/section_samples/seisamp_10km_dfn_pad20ms.npz" \
  "${OUTPUT_DIR}/section_samples/seisamp_10km_dfn_pad20ms.npz"
cp "${SOURCE_DIR}/display_well_track.csv" "${OUTPUT_DIR}/display_well_track.csv"

"${PYTHON_BIN}" scripts/adjust_che151hf_10km_imaging_display.py \
  --source-intersections "${SOURCE_DIR}/intersections/dfn_intersections.csv" \
  --imaging-groups "${IMAGING_GROUPS}" \
  --display-track "${OUTPUT_DIR}/display_well_track.csv" \
  --output-dir "${OUTPUT_DIR}/intersections"

"${PYTHON_BIN}" "${FORMAL_ROOT}/step9_section_visualize/build_cheye1_scale_wiggle_sections.py" \
  --config "${FORMAL_ROOT}/step9_section_visualize/configs/formal_mine_multiscale_flow_v1.json" \
  --well-name "车151HF" \
  --dfn-patch-csv "${DERIVED_ROOT}/derived_dfn_fracture_patches.csv" \
  --input-vtk "${STEP8_ROOT}/well_corrected_dfn_raw_time.vtk" \
  --imaging-log-csv "${IMAGING_GROUPS}" \
  --output-dir "${OUTPUT_DIR}" \
  --section-window-m 10000 \
  --dfn-time-padding-ms 20 \
  --section-time-mode dfn_extent_plus_padding \
  --reuse-dfn-intersections-csv "${OUTPUT_DIR}/intersections/dfn_intersections_display_adjusted.csv" \
  --intersection-output-csv "${OUTPUT_DIR}/intersections/dfn_intersections.csv" \
  --display-well-track-csv "${OUTPUT_DIR}/display_well_track.csv" \
  --max-traces 200

"${PYTHON_BIN}" scripts/build_step9_5km_legends.py --sand-output "${OUTPUT_DIR}"
cp "${OUTPUT_DIR}/10_all_scales_yz_t4_t7.png" \
  "${OUTPUT_DIR}/style_v3_che151hf_10km_all_scales_yz.png"
