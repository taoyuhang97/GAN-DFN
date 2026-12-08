#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/tyh/projects/petroleum/code/GAN-DFN"
cd "${ROOT}"
PYTHON_BIN="${PYTHON_BIN:-/home/tyh/anaconda3/envs/gan-dfn/bin/python3}"

FORMAL_ROOT="优化阶段二/正式主线"
STEP8_CONFIG="${FORMAL_ROOT}/step8_dfn_well_correction/configs/formal_mine_multiscale_flow_v1_seg1_continuous_decay_v1.json"
STEP8_OUTPUT="${FORMAL_ROOT}/output/formal_mine_multiscale_flow_v1_seg1/step8_well_correction_continuous_decay_v1"
STEP8_CSV="${STEP8_OUTPUT}/well_corrected_dfn_fracture_patches.csv"
STEP8_VTK="${STEP8_OUTPUT}/well_corrected_dfn_raw_time.vtk"
PRESENTATION_ROOT="${FORMAL_ROOT}/output/step9_section_presentation/mine_v1"
SECTION_10KM_OUTPUT="${PRESENTATION_ROOT}/cheye1_10km_continuous_decay_v1"
LOCAL_200M_OUTPUT="${PRESENTATION_ROOT}/cheye1_200m_continuous_decay_v1"
IMAGING_GROUPS=(
  "${FORMAL_ROOT}/step3_imaging_supervision_samples/output/formal_rebuild/groups/车页1导眼_沙三段.csv"
  "${FORMAL_ROOT}/step3_imaging_supervision_samples/output/formal_rebuild/groups/车页1导眼_沙四段.csv"
)

# Use the existing Step7D DFN as the single source of truth. The imaging
# controls are applied once in this Step8 run and are never re-applied to a
# previously corrected Step8 output.
echo "[sand-cheye1-continuous] Step8 from Step7D"
"${PYTHON_BIN}" "${FORMAL_ROOT}/step8_dfn_well_correction/correct_dfn_with_well_controls.py" \
  --config "${STEP8_CONFIG}"

echo "[sand-cheye1-continuous] Cheye1 10 km"
"${PYTHON_BIN}" "${FORMAL_ROOT}/step9_section_visualize/build_cheye1_scale_wiggle_sections.py" \
  --config "${FORMAL_ROOT}/step9_section_visualize/configs/formal_mine_multiscale_flow_v1.json" \
  --well-name "车页1导眼" \
  --dfn-patch-csv "${STEP8_CSV}" \
  --input-vtk "${STEP8_VTK}" \
  --imaging-log-csv "${IMAGING_GROUPS[0]}" \
  --imaging-log-csv "${IMAGING_GROUPS[1]}" \
  --output-dir "${SECTION_10KM_OUTPUT}" \
  --section-window-m 10000 \
  --dfn-time-padding-ms 20 \
  --section-time-mode dfn_extent_plus_padding \
  --max-traces 200
"${PYTHON_BIN}" scripts/build_step9_5km_legends.py \
  --sand-output "${SECTION_10KM_OUTPUT}"
cp "${SECTION_10KM_OUTPUT}/10_all_scales_yz_t4_t7.png" \
  "${SECTION_10KM_OUTPUT}/style_v3_cheye1_10km_all_scales_yz.png"

echo "[sand-cheye1-continuous] Cheye1 local 200 m"
"${PYTHON_BIN}" "${FORMAL_ROOT}/step9_section_visualize/build_cheye1_imaging_dfn_split_sections.py" \
  --config "${FORMAL_ROOT}/step9_section_visualize/configs/formal_mine_multiscale_flow_v1.json" \
  --well-name "车页1导眼" \
  --dfn-patch-csv "${STEP8_CSV}" \
  --input-vtk "${STEP8_VTK}" \
  --imaging-group-csv "${IMAGING_GROUPS[0]}" \
  --imaging-group-csv "${IMAGING_GROUPS[1]}" \
  --local-axis-radius-m 200 \
  --dfn-geometry-source csv \
  --disable-well-orientation-calibration \
  --legend-width-in 3.6 \
  --output-dir "${LOCAL_200M_OUTPUT}"

echo "[sand-cheye1-continuous] complete"
echo "step8:    ${STEP8_OUTPUT}"
echo "10km:     ${SECTION_10KM_OUTPUT}"
echo "local200: ${LOCAL_200M_OUTPUT}"
