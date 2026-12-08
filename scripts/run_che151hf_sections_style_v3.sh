#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/tyh/projects/petroleum/code/GAN-DFN"
cd "${ROOT}"
PYTHON_BIN="${PYTHON_BIN:-/home/tyh/anaconda3/envs/gan-dfn/bin/python3}"

FORMAL_ROOT="优化阶段二/正式主线"
SAND_DFN_ROOT="${FORMAL_ROOT}/output/formal_mine_multiscale_flow_v1_seg1/step8_well_correction_density_balance_medium_count36000_v1"
PRESENTATION_ROOT="${FORMAL_ROOT}/output/step9_section_presentation/mine_v1"
SECTION_10KM_OUTPUT="${PRESENTATION_ROOT}/che151hf_10km_faults_all_scales_large_outline_style_v3"
LOCAL_200M_OUTPUT="${PRESENTATION_ROOT}/che151hf_200m_imaging_dfn_staged_v4_style_v1"
BASE_STEP8="${SAND_DFN_ROOT}/well_corrected_dfn_fracture_patches.csv"
REBALANCED_STEP8="${SAND_DFN_ROOT}/large_density_rebalanced_v1/well_corrected_dfn_fracture_patches_large_density_rebalanced.csv"
STEP8_VTK="${SAND_DFN_ROOT}/well_corrected_dfn_raw_time.vtk"
IMAGING_GROUPS="${FORMAL_ROOT}/step3_imaging_supervision_samples/output/formal_rebuild/groups/车151HF_沙三段.csv"

echo "[che151hf-sections] 10 km"
"${PYTHON_BIN}" "${FORMAL_ROOT}/step9_section_visualize/build_cheye1_scale_wiggle_sections.py" \
  --config "${FORMAL_ROOT}/step9_section_visualize/configs/formal_mine_multiscale_flow_v1.json" \
  --well-name "车151HF" \
  --dfn-patch-csv "${REBALANCED_STEP8}" \
  --input-vtk "${STEP8_VTK}" \
  --imaging-log-csv "${IMAGING_GROUPS}" \
  --output-dir "${SECTION_10KM_OUTPUT}" \
  --section-window-m 10000 \
  --dfn-time-padding-ms 20 \
  --section-time-mode dfn_extent_plus_padding \
  --max-traces 200
"${PYTHON_BIN}" scripts/build_step9_5km_legends.py \
  --sand-output "${SECTION_10KM_OUTPUT}"
cp "${SECTION_10KM_OUTPUT}/10_all_scales_yz_t4_t7.png" \
  "${SECTION_10KM_OUTPUT}/style_v3_che151hf_10km_all_scales_yz.png"

echo "[che151hf-sections] local 200 m"
"${PYTHON_BIN}" "${FORMAL_ROOT}/step9_section_visualize/build_cheye1_imaging_dfn_split_sections.py" \
  --config "${FORMAL_ROOT}/step9_section_visualize/configs/formal_mine_multiscale_flow_v1.json" \
  --well-name "车151HF" \
  --dfn-patch-csv "${BASE_STEP8}" \
  --input-vtk "${STEP8_VTK}" \
  --imaging-group-csv "${IMAGING_GROUPS}" \
  --local-axis-radius-m 200 \
  --dfn-geometry-source csv \
  --disable-well-orientation-calibration \
  --legend-width-in 3.6 \
  --output-dir "${LOCAL_200M_OUTPUT}"

echo "[che151hf-sections] complete"
echo "10km:     ${SECTION_10KM_OUTPUT}"
echo "local200: ${LOCAL_200M_OUTPUT}"
