#!/usr/bin/env bash
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
OUT="${UNIFIED_FULL_OUT:-太古界/unified_window/output/taigu_unified_top300_base600_multilog_v1}"
LOG="${UNIFIED_FULL_LOG:-太古界/output_unified_full_mine_logs}"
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

require_pass "$OUT/step7a/step7a_summary.json"
require_pass "$OUT/step7a/relabel_summary.json"
require_pass "$OUT/step7b/medium_dfn_summary.json"
require_pass "$OUT/step7b/relabel_summary.json"
require_pass "$OUT/step7c/large_fault_dfn_summary.json"
require_pass "$OUT/step7c/relabel_summary.json"

step "Step7D 多尺度融合（边界 QC 修订后续跑）"
"$PYTHON" 太古界/step7d_multiscale_fused_dfn/build_multiscale_fused_dfn.py \
  --config "$OUT/configs/step7d_fused.json" \
  2>&1 | tee "$LOG/13_step7d_retry.log" || fail "Step7D retry"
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

echo "[$(date '+%F %T')] UNIFIED FULL-MINE STEP7D RESUME PASS"
echo "output=$OUT"
echo "logs=$LOG"
