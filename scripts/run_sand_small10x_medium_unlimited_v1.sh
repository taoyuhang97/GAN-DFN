#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/tyh/projects/petroleum/code/GAN-DFN"
cd "${ROOT}"
PYTHON_BIN="${PYTHON_BIN:-/home/tyh/anaconda3/envs/gan-dfn/bin/python3}"

FORMAL_ROOT="优化阶段二/正式主线"
VERSION="small10x_medium_unlimited_v1"
STEP7A_CONFIG="${FORMAL_ROOT}/step7a_small_scale_dfn/configs/formal_mine_multiscale_flow_v1_${VERSION}.json"
STEP7A_OUTPUT="${FORMAL_ROOT}/output/formal_mine_multiscale_flow_v1/step7a_small_scale_${VERSION}"
STEP7B_CONFIG="${FORMAL_ROOT}/step7b_multiscale_initial_dfn/configs/formal_mine_multiscale_flow_v1_medium_unlimited_${VERSION}.json"
STEP7B_OUTPUT="${FORMAL_ROOT}/output/formal_mine_multiscale_flow_v1_seg1/step7b_medium_unlimited_${VERSION}"
STEP7D_CONFIG="${FORMAL_ROOT}/step7d_multiscale_fused_dfn/configs/formal_mine_multiscale_flow_v1_seg1_${VERSION}.json"
STEP7D_OUTPUT="${FORMAL_ROOT}/output/formal_mine_multiscale_flow_v1_seg1/step7d_fused_${VERSION}"
STEP8_CONFIG="${FORMAL_ROOT}/step8_dfn_well_correction/configs/formal_mine_multiscale_flow_v1_seg1_${VERSION}.json"
STEP8_OUTPUT="${FORMAL_ROOT}/output/formal_mine_multiscale_flow_v1_seg1/step8_well_correction_${VERSION}"
STEP8_CSV="${STEP8_OUTPUT}/well_corrected_dfn_fracture_patches.csv"
STEP8_VTK="${STEP8_OUTPUT}/well_corrected_dfn_raw_time.vtk"
PRESENTATION_ROOT="${FORMAL_ROOT}/output/step9_section_presentation/mine_v1"
SECTION_10KM_OUTPUT="${PRESENTATION_ROOT}/che151hf_10km_${VERSION}"
LOCAL_200M_OUTPUT="${PRESENTATION_ROOT}/che151hf_200m_${VERSION}"
IMAGING_GROUPS="${FORMAL_ROOT}/step3_imaging_supervision_samples/output/formal_rebuild/groups/车151HF_沙三段.csv"

"${PYTHON_BIN}" scripts/build_sand_small10x_medium_unlimited_configs.py

echo "[sand-${VERSION}] Step7A"
"${PYTHON_BIN}" "${FORMAL_ROOT}/step7a_small_scale_dfn/build_small_scale_dfn.py" \
  --config "${STEP7A_CONFIG}"

echo "[sand-${VERSION}] Step7B"
"${PYTHON_BIN}" "${FORMAL_ROOT}/step7b_multiscale_initial_dfn/build_medium_scale_dfn_v4.py" \
  --config "${STEP7B_CONFIG}"
"${PYTHON_BIN}" "${FORMAL_ROOT}/step7b_multiscale_initial_dfn/export_existing_dfn_vtk.py" \
  --config "${STEP7B_CONFIG}"

echo "[sand-${VERSION}] Step7D"
"${PYTHON_BIN}" "${FORMAL_ROOT}/step7d_multiscale_fused_dfn/build_multiscale_fused_dfn.py" \
  --config "${STEP7D_CONFIG}"

echo "[sand-${VERSION}] Step8"
"${PYTHON_BIN}" "${FORMAL_ROOT}/step8_dfn_well_correction/correct_dfn_with_well_controls.py" \
  --config "${STEP8_CONFIG}"

echo "[sand-${VERSION}] Che151HF 10 km"
"${PYTHON_BIN}" "${FORMAL_ROOT}/step9_section_visualize/build_cheye1_scale_wiggle_sections.py" \
  --config "${FORMAL_ROOT}/step9_section_visualize/configs/formal_mine_multiscale_flow_v1.json" \
  --well-name "车151HF" \
  --dfn-patch-csv "${STEP8_CSV}" \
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

echo "[sand-${VERSION}] Che151HF local 200 m"
"${PYTHON_BIN}" "${FORMAL_ROOT}/step9_section_visualize/build_cheye1_imaging_dfn_split_sections.py" \
  --config "${FORMAL_ROOT}/step9_section_visualize/configs/formal_mine_multiscale_flow_v1.json" \
  --well-name "车151HF" \
  --dfn-patch-csv "${STEP8_CSV}" \
  --input-vtk "${STEP8_VTK}" \
  --imaging-group-csv "${IMAGING_GROUPS}" \
  --local-axis-radius-m 200 \
  --dfn-geometry-source csv \
  --disable-well-orientation-calibration \
  --legend-width-in 3.6 \
  --output-dir "${LOCAL_200M_OUTPUT}"

echo "[sand-${VERSION}] complete"
echo "step7a:   ${STEP7A_OUTPUT}"
echo "step7b:   ${STEP7B_OUTPUT}"
echo "step7d:   ${STEP7D_OUTPUT}"
echo "step8:    ${STEP8_OUTPUT}"
echo "10km:     ${SECTION_10KM_OUTPUT}"
echo "local200: ${LOCAL_200M_OUTPUT}"
