#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/tyh/projects/petroleum/code/GAN-DFN"
cd "${ROOT}"
PYTHON_BIN="${PYTHON_BIN:-/home/tyh/anaconda3/envs/gan-dfn/bin/python3}"

"${PYTHON_BIN}" \
  优化阶段二/正式主线/step9_section_visualize/redraw_che151hf_200m_from_existing_intersections.py \
  --config 优化阶段二/正式主线/step9_section_visualize/configs/formal_mine_multiscale_flow_v1.json \
  --input-dir 优化阶段二/正式主线/output/step9_section_presentation/mine_v1/che151hf_200m_well_density_seismic_v7 \
  --output-dir 优化阶段二/正式主线/output/step9_section_presentation/mine_v1/che151hf_200m_upper_sparse_belt_v8 \
  --reuse-existing-intersections \
  --full-imaging-log \
  --seismic-symmetric-limit 6297.28167968749 \
  --rebalance-synthetic-lines \
  --target-density-lines-per-projection 720 \
  --imaging-density-sigma-ms 6.0 \
  --synthetic-density-floor 0.04 \
  --orientation-time-scale-ms 25.0 \
  --orientation-azimuth-jitter-deg 4.0 \
  --orientation-dip-jitter-deg 2.5 \
  --upper-no-fracture-retention 0.70 \
  --no-fracture-well-clearance-m 6.0 \
  --low-dip-threshold-deg 60.0 \
  --development-belt-along-std-m 18.0 \
  --development-belt-normal-std-m 9.0
