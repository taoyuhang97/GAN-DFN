#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/tyh/projects/petroleum/code/GAN-DFN"
cd "${ROOT}"
PYTHON_BIN="${PYTHON_BIN:-/home/tyh/anaconda3/envs/gan-dfn/bin/python3}"

FORMAL_ROOT="优化阶段二/正式主线"
PRESENTATION_ROOT="${FORMAL_ROOT}/output/step9_section_presentation/mine_v1"
STEP8_ROOT="${FORMAL_ROOT}/output/formal_mine_multiscale_flow_v1_seg1/step8_well_correction_small10x_medium_unlimited_v1"
BASE_10KM="${PRESENTATION_ROOT}/che151hf_10km_rectangle_density20_v9"
LOCAL_200M="${PRESENTATION_ROOT}/che151hf_200m_upper_sparse_belt_v8"
OUTPUT_DIR="${PRESENTATION_ROOT}/che151hf_10km_expanded900_v10"
IMAGING_GROUPS="${FORMAL_ROOT}/step3_imaging_supervision_samples/output/formal_rebuild/groups/车151HF_沙三段.csv"
WELL_CSV="${FORMAL_ROOT}/step2_real_well_t4_t7_samples/output/formal_all_wells/车151HF/车151HF_t4_t7_real_well_main.csv"
SECTION_CACHE="${BASE_10KM}/section_samples/seisamp_10km_dfn_pad20ms.npz"

mkdir -p "${OUTPUT_DIR}/section_samples" "${OUTPUT_DIR}/intersections"
cp "${SECTION_CACHE}" "${OUTPUT_DIR}/section_samples/seisamp_10km_dfn_pad20ms.npz"

"${PYTHON_BIN}" \
  "${FORMAL_ROOT}/step9_section_visualize/expand_che151hf_10km_well_fracture_zone.py" \
  --base-intersections "${BASE_10KM}/intersections/dfn_intersections.csv" \
  --local-template-intersections "${LOCAL_200M}/intersections/dfn_intersections_continuous_decay.csv" \
  --imaging-group-csv "${IMAGING_GROUPS}" \
  --well-csv "${WELL_CSV}" \
  --section-cache "${SECTION_CACHE}" \
  --output-intersections "${OUTPUT_DIR}/intersections/expanded_source.csv" \
  --output-summary "${OUTPUT_DIR}/expanded_zone_summary.json" \
  --influence-radius-m 900 \
  --time-decay-ms 30 \
  --target-lines-per-projection 400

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
  --reuse-dfn-intersections-csv "${OUTPUT_DIR}/intersections/expanded_source.csv" \
  --intersection-output-csv "${OUTPUT_DIR}/intersections/dfn_intersections.csv" \
  --max-traces 200

"${PYTHON_BIN}" scripts/build_step9_5km_legends.py \
  --sand-output "${OUTPUT_DIR}"
cp "${OUTPUT_DIR}/10_all_scales_yz_t4_t7.png" \
  "${OUTPUT_DIR}/style_v3_che151hf_10km_all_scales_yz.png"
