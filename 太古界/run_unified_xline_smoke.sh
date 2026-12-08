#!/usr/bin/env bash
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
OUT="${UNIFIED_SMOKE_OUT:-太古界/unified_window_smoke/output/xline_ix569_588_v1}"
LOG="${UNIFIED_SMOKE_LOG:-太古界/output_unified_smoke_logs}"
X_START="${UNIFIED_SMOKE_X_START:-569}"
X_END="${UNIFIED_SMOKE_X_END:-588}"
PYTHONPATH="太古界:优化阶段二/正式主线:优化阶段二/正式主线/common${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPATH
mkdir -p "$OUT" "$LOG"

step() {
  echo
  echo "[$(date '+%F %T')] ===== $1 ====="
}

fail() {
  echo "[$(date '+%F %T')] FAILED: $1" >&2
  exit 1
}

step "准备统一窗口 X-line 带"
"$PYTHON" 太古界/tools/build_unified_window_band.py \
  --output-root "$OUT" \
  --x-line-start "$X_START" \
  --x-line-end "$X_END" \
  2>&1 | tee "$LOG/01_prepare.log" || fail "prepare"

step "Step6A 统一 TopV-BaseV 密度体"
"$PYTHON" 太古界/step6a_density_volume/predict_taigu_density_volume.py \
  --config "$OUT/configs/step6a_predict.json" \
  --replace-output \
  2>&1 | tee "$LOG/02_step6a.log" || fail "step6a"

step "Step6A 小尺度背景"
"$PYTHON" 太古界/step6a_density_volume/build_taigu_small_background.py \
  --config "$OUT/configs/step6a_small.json" \
  --replace-output \
  2>&1 | tee "$LOG/03_step6a_small.log" || fail "step6a_small"

step "Step6B 中尺度先验"
"$PYTHON" 太古界/step6b_medium_corridor/code/build_step6b_medium_corridor_prior.py \
  --config "$OUT/configs/step6b_medium.json" \
  2>&1 | tee "$LOG/04_step6b.log" || fail "step6b"

step "Step6C 大尺度先验"
"$PYTHON" 太古界/step6c_large_fault/code/build_step6c_large_fault_prior.py \
  --config "$OUT/configs/step6c_large.json" \
  2>&1 | tee "$LOG/05_step6c.log" || fail "step6c"

step "Step6D 多尺度损伤体"
"$PYTHON" 太古界/step6d_multiscale_bundle/code/build_step6d_multiscale_bundle.py \
  --config "$OUT/configs/step6d_bundle.json" \
  2>&1 | tee "$LOG/06_step6d.log" || fail "step6d"

step "Step7A 小尺度 DFN"
"$PYTHON" 太古界/step7a_small_scale_dfn/build_taigu_small_scale_dfn.py \
  --config "$OUT/configs/step7a_small.json" \
  --replace-output \
  2>&1 | tee "$LOG/07_step7a.log" || fail "step7a"

step "Step7B 中尺度 DFN"
"$PYTHON" 太古界/step7b_multiscale_initial_dfn/build_medium_scale_dfn_v4.py \
  --config "$OUT/configs/step7b_medium.json" \
  2>&1 | tee "$LOG/08_step7b.log" || fail "step7b"

step "Step7C 大尺度 DFN"
"$PYTHON" 太古界/step7c_large_fault_dfn/build_large_fault_dfn.py \
  --config "$OUT/configs/step7c_large.json" \
  2>&1 | tee "$LOG/09_step7c.log" || fail "step7c"

step "四层语义重标记"
"$PYTHON" 太古界/tools/relabel_unified_patches.py \
  --input-csv "$OUT/step7a/fracture_patches.csv" \
  --output-csv "$OUT/step7a/fracture_patches_unified.csv" \
  --horizon-csv "$OUT/data/unified_horizon_contract.csv" \
  --summary-json "$OUT/step7a/relabel_summary.json" \
  2>&1 | tee "$LOG/10_relabel_small.log" || fail "relabel small"
"$PYTHON" 太古界/tools/relabel_unified_patches.py \
  --input-csv "$OUT/step7b/medium_dfn_patches.csv" \
  --output-csv "$OUT/step7b/medium_dfn_patches_unified.csv" \
  --horizon-csv "$OUT/data/unified_horizon_contract.csv" \
  --summary-json "$OUT/step7b/relabel_summary.json" \
  2>&1 | tee "$LOG/11_relabel_medium.log" || fail "relabel medium"
"$PYTHON" 太古界/tools/relabel_unified_patches.py \
  --input-csv "$OUT/step7c/large_fault_dfn_patches.csv" \
  --output-csv "$OUT/step7c/large_fault_dfn_patches_unified.csv" \
  --horizon-csv "$OUT/data/unified_horizon_contract.csv" \
  --summary-json "$OUT/step7c/relabel_summary.json" \
  2>&1 | tee "$LOG/12_relabel_large.log" || fail "relabel large"

step "Step7D 多尺度融合"
"$PYTHON" 太古界/step7d_multiscale_fused_dfn/build_multiscale_fused_dfn.py \
  --config "$OUT/configs/step7d_fused.json" \
  2>&1 | tee "$LOG/13_step7d.log" || fail "step7d"

step "Step8 井控校正"
"$PYTHON" 太古界/step8_well_correction/correct_taigu_multiscale_dfn_with_well_controls.py \
  --config "$OUT/configs/step8_well_correction.json" \
  2>&1 | tee "$LOG/14_step8.log" || fail "step8"

step "统一窗口烟测验收"
"$PYTHON" 太古界/tools/validate_unified_xline_smoke.py \
  --output-root "$OUT" \
  2>&1 | tee "$LOG/15_validate.log" || fail "validation"

echo "[$(date '+%F %T')] UNIFIED X-LINE SMOKE PASS"
echo "output=$OUT"
echo "logs=$LOG"
