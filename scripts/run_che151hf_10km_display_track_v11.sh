#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/tyh/projects/petroleum/code/GAN-DFN"
cd "${ROOT}"
PYTHON_BIN="${PYTHON_BIN:-/home/tyh/anaconda3/envs/gan-dfn/bin/python3}"

FORMAL_ROOT="优化阶段二/正式主线"
PRESENTATION_ROOT="${FORMAL_ROOT}/output/step9_section_presentation/mine_v1"
STEP8_ROOT="${FORMAL_ROOT}/output/formal_mine_multiscale_flow_v1_seg1/step8_well_correction_small10x_medium_unlimited_v1"
SOURCE_DIR="${PRESENTATION_ROOT}/che151hf_10km_expanded900_v10"
OUTPUT_DIR="${PRESENTATION_ROOT}/che151hf_10km_expanded900_display_track_v11"
IMAGING_GROUPS="${FORMAL_ROOT}/step3_imaging_supervision_samples/output/formal_rebuild/groups/车151HF_沙三段.csv"

mkdir -p "${OUTPUT_DIR}/section_samples" "${OUTPUT_DIR}/intersections"
cp "${SOURCE_DIR}/section_samples/seisamp_10km_dfn_pad20ms.npz" \
  "${OUTPUT_DIR}/section_samples/seisamp_10km_dfn_pad20ms.npz"

"${PYTHON_BIN}" "${FORMAL_ROOT}/step9_section_visualize/build_cheye1_scale_wiggle_sections.py" \
  --config "${FORMAL_ROOT}/step9_section_visualize/configs/formal_mine_multiscale_flow_v1.json" \
  --well-name "车151HF" \
  --dfn-patch-csv "${STEP8_ROOT}/well_corrected_dfn_fracture_patches.csv" \
  --input-vtk "${STEP8_ROOT}/well_corrected_dfn_raw_time.vtk" \
  --imaging-log-csv "${IMAGING_GROUPS}" \
  --output-dir "${OUTPUT_DIR}" \
  --section-window-m 10000 \
  --dfn-time-padding-ms 20 \
  --section-time-mode dfn_extent_plus_padding \
  --reuse-dfn-intersections-csv "${SOURCE_DIR}/intersections/dfn_intersections.csv" \
  --intersection-output-csv "${OUTPUT_DIR}/intersections/dfn_intersections.csv" \
  --display-well-track-csv "${OUTPUT_DIR}/display_well_track.csv" \
  --max-traces 200

"${PYTHON_BIN}" scripts/build_step9_5km_legends.py \
  --sand-output "${OUTPUT_DIR}"
cp "${OUTPUT_DIR}/10_all_scales_yz_t4_t7.png" \
  "${OUTPUT_DIR}/style_v3_che151hf_10km_all_scales_yz.png"
