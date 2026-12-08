#!/usr/bin/env bash
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
OUT="${UNIFIED_FULL_OUT:-太古界/unified_window/output/taigu_unified_top300_base600_multilog_v1}"
LOG="${UNIFIED_FULL_LOG:-太古界/output_unified_full_mine_logs}"
CLEAN_INTERMEDIATES_ON_SUCCESS="${UNIFIED_FULL_CLEAN_INTERMEDIATES:-1}"
mkdir -p "$LOG"
export PYTHONPATH="太古界:优化阶段二/正式主线:优化阶段二/正式主线/common${PYTHONPATH:+:$PYTHONPATH}"

step() {
  echo
  echo "[$(date '+%F %T')] ===== $1 ====="
}

fail() {
  echo "[$(date '+%F %T')] FAILED: $1" >&2
  exit 1
}

require_pass() {
  "$PYTHON" - "$1" <<'PY' || exit 1
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
payload = json.loads(path.read_text(encoding="utf-8"))
status = str(payload.get("status", ""))
if not status.startswith("pass"):
    raise SystemExit(f"{path}: status={status}")
print(f"[gate] {path}: {status}")
PY
}

require_pass "$OUT/prepared_summary.json"
require_pass "$OUT/step6a/prediction_summary.json"

step "Step6A 小尺度背景（断点续跑）"
"$PYTHON" 太古界/step6a_density_volume/build_taigu_small_background.py \
  --config "$OUT/configs/step6a_small.json" \
  --replace-output \
  2>&1 | tee "$LOG/03_step6a_small_resume.log" || fail "Step6A small background resume"
require_pass "$OUT/step6a_small/small_background_qc.json"

step "Step6B 中尺度裂缝带"
"$PYTHON" 太古界/step6b_medium_corridor/code/build_step6b_medium_corridor_prior.py \
  --config "$OUT/configs/step6b_medium.json" \
  2>&1 | tee "$LOG/04_step6b.log" || fail "Step6B"
require_pass "$OUT/step6b/medium_corridor_qc.json"

step "Step6C 大尺度断层先验"
"$PYTHON" 太古界/step6c_large_fault/code/build_step6c_large_fault_prior.py \
  --config "$OUT/configs/step6c_large.json" \
  2>&1 | tee "$LOG/05_step6c.log" || fail "Step6C"
require_pass "$OUT/step6c/large_fault_qc.json"

step "Step6D 多尺度损伤体"
"$PYTHON" 太古界/step6d_multiscale_bundle/code/build_step6d_multiscale_bundle.py \
  --config "$OUT/configs/step6d_bundle.json" \
  2>&1 | tee "$LOG/06_step6d.log" || fail "Step6D"
require_pass "$OUT/step6d/multiscale_bundle_summary.json"

step "Step7A 小尺度 DFN"
"$PYTHON" 太古界/step7a_small_scale_dfn/build_taigu_small_scale_dfn.py \
  --config "$OUT/configs/step7a_small.json" \
  --replace-output \
  2>&1 | tee "$LOG/07_step7a.log" || fail "Step7A"
require_pass "$OUT/step7a/step7a_summary.json"

step "Step7B 中尺度 DFN"
"$PYTHON" 太古界/step7b_multiscale_initial_dfn/build_medium_scale_dfn_v4.py \
  --config "$OUT/configs/step7b_medium.json" \
  2>&1 | tee "$LOG/08_step7b.log" || fail "Step7B"
require_pass "$OUT/step7b/medium_dfn_summary.json"

step "Step7C 大尺度 DFN"
"$PYTHON" 太古界/step7c_large_fault_dfn/build_large_fault_dfn.py \
  --config "$OUT/configs/step7c_large.json" \
  2>&1 | tee "$LOG/09_step7c.log" || fail "Step7C"
require_pass "$OUT/step7c/large_fault_dfn_summary.json"

step "四层语义重标记"
"$PYTHON" 太古界/tools/relabel_unified_patches.py \
  --input-csv "$OUT/step7a/fracture_patches.csv" \
  --output-csv "$OUT/step7a/fracture_patches_unified.csv" \
  --horizon-csv "$OUT/data/unified_horizon_contract.csv" \
  --summary-json "$OUT/step7a/relabel_summary.json" \
  2>&1 | tee "$LOG/10_relabel_small.log" || fail "relabel small"
require_pass "$OUT/step7a/relabel_summary.json"
"$PYTHON" 太古界/tools/relabel_unified_patches.py \
  --input-csv "$OUT/step7b/medium_dfn_patches.csv" \
  --output-csv "$OUT/step7b/medium_dfn_patches_unified.csv" \
  --horizon-csv "$OUT/data/unified_horizon_contract.csv" \
  --summary-json "$OUT/step7b/relabel_summary.json" \
  2>&1 | tee "$LOG/11_relabel_medium.log" || fail "relabel medium"
require_pass "$OUT/step7b/relabel_summary.json"
"$PYTHON" 太古界/tools/relabel_unified_patches.py \
  --input-csv "$OUT/step7c/large_fault_dfn_patches.csv" \
  --output-csv "$OUT/step7c/large_fault_dfn_patches_unified.csv" \
  --horizon-csv "$OUT/data/unified_horizon_contract.csv" \
  --summary-json "$OUT/step7c/relabel_summary.json" \
  2>&1 | tee "$LOG/12_relabel_large.log" || fail "relabel large"
require_pass "$OUT/step7c/relabel_summary.json"

step "Step7D 多尺度融合"
"$PYTHON" 太古界/step7d_multiscale_fused_dfn/build_multiscale_fused_dfn.py \
  --config "$OUT/configs/step7d_fused.json" \
  2>&1 | tee "$LOG/13_step7d.log" || fail "Step7D"
require_pass "$OUT/step7d/fused_multiscale_summary.json"

step "Step8 井控校正"
"$PYTHON" 太古界/step8_well_correction/correct_taigu_multiscale_dfn_with_well_controls.py \
  --config "$OUT/configs/step8_well_correction.json" \
  2>&1 | tee "$LOG/14_step8.log" || fail "Step8"
require_pass "$OUT/step8/well_corrected_dfn_summary.json"

step "全矿区统一窗口验收"
"$PYTHON" 太古界/tools/validate_unified_xline_smoke.py \
  --output-root "$OUT" \
  2>&1 | tee "$LOG/15_validate.log" || fail "full-mine validation"

if [ "$CLEAN_INTERMEDIATES_ON_SUCCESS" = "1" ]; then
  step "验收通过后清理大体积中间体"
  cleanup_targets=(
    "$OUT/step6a/predicted_fracture_density.sgy"
    "$OUT/step6a_small"
    "$OUT/step6b/medium_corridor_prior.sgy"
    "$OUT/step6b/medium_corridor_components.npz"
    "$OUT/step6b/medium_corridor_components_raw_time.vtk"
    "$OUT/step6c/large_fault_prior.sgy"
    "$OUT/step6c/large_fault_prior_components.npz"
    "$OUT/step6d/background_small_density.sgy"
    "$OUT/step6d/large_damage_small_density.sgy"
  )
  for path in "${cleanup_targets[@]}"; do
    if [ -d "$path" ]; then
      /bin/rm -r -- "$path"
    elif [ -f "$path" ]; then
      /bin/rm -- "$path"
    fi
  done
fi

echo "[$(date '+%F %T')] UNIFIED FULL-MINE RESUME PASS"
echo "output=$OUT"
echo "logs=$LOG"
