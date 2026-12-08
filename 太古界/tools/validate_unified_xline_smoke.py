#!/usr/bin/env python3
"""Validate the unified TopV-BaseV X-line-band smoke chain."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    root = parse_args().output_root.resolve()
    paths = {
        "prepared": root / "prepared_summary.json",
        "step6a": root / "step6a/prediction_summary.json",
        "step6b": root / "step6b/medium_corridor_qc.json",
        "step6c": root / "step6c/large_fault_qc.json",
        "step6d": root / "step6d/multiscale_bundle_summary.json",
        "step7a": root / "step7a/step7a_summary.json",
        "step7b": root / "step7b/medium_dfn_summary.json",
        "step7c": root / "step7c/large_fault_dfn_summary.json",
        "relabel_small": root / "step7a/relabel_summary.json",
        "relabel_medium": root / "step7b/relabel_summary.json",
        "relabel_large": root / "step7c/relabel_summary.json",
        "step7d": root / "step7d/fused_multiscale_summary.json",
        "step8": root / "step8/well_corrected_dfn_summary.json",
    }
    payloads = {name: read_json(path) for name, path in paths.items()}
    step6a = payloads["step6a"]
    unified = dict(step6a.get("unified_window_extension", {}))
    semantic_counts = dict(step6a.get("prediction_counts_by_semantic_layer", {}))
    final_csv = root / "step8/well_corrected_dfn_fracture_patches.csv"
    final = pd.read_csv(final_csv, low_memory=False)
    final_layer_counts = {
        str(key): int(value)
        for key, value in final["LayerGroup"].value_counts().sort_index().items()
    }
    layer_codes = {
        "上部复合层": 1,
        "太古界风化壳": 2,
        "上部补充层": 3,
        "基底以下补充层": 4,
    }
    checks = {
        "prepared_pass": payloads["prepared"].get("status") == "pass",
        "step6a_pass": step6a.get("status") == "pass",
        "unified_window_enabled": bool(unified.get("enabled")),
        "top_extension_is_300ms": float(unified.get("top_extension_ms", 0.0))
        == 300.0,
        "bottom_extension_is_600ms": float(
            unified.get("bottom_extension_ms", 0.0)
        )
        == 600.0,
        "all_four_semantic_sample_sets_nonempty": all(
            int(semantic_counts.get(layer, 0)) > 0 for layer in layer_codes
        ),
        "step6b_pass": payloads["step6b"].get("status") == "pass",
        "step6c_pass": payloads["step6c"].get("status") == "pass",
        "step6d_pass": payloads["step6d"].get("status") == "pass",
        "step7a_pass": payloads["step7a"].get("status") == "pass",
        "step7b_pass": payloads["step7b"].get("status") == "pass",
        "step7c_pass": payloads["step7c"].get("status") == "pass",
        "relabel_small_pass": payloads["relabel_small"].get("status") == "pass",
        "relabel_medium_pass": payloads["relabel_medium"].get("status")
        == "pass",
        "relabel_large_pass": payloads["relabel_large"].get("status") == "pass",
        "step7d_pass": payloads["step7d"].get("status") == "pass",
        "step8_pass": str(payloads["step8"].get("status", "")).startswith("pass"),
        "final_csv_exists": final_csv.exists() and len(final) > 0,
        "final_all_four_layers_represented": set(final_layer_counts)
        == set(layer_codes),
        "final_layer_codes_match_names": bool(
            (
                final[["LayerGroup", "LayerCode"]]
                .drop_duplicates()
                .assign(
                    ExpectedCode=lambda frame: frame["LayerGroup"].map(layer_codes)
                )
                .eval("LayerCode == ExpectedCode")
                .all()
            )
        ),
        "final_contains_small_medium_large": set(
            final["FractureScale"].astype(str).str.lower().unique()
        )
        == {"small", "medium", "large"},
    }
    summary = {
        "status": "pass" if all(checks.values()) else "fail",
        "output_root": str(root),
        "checks": checks,
        "step6a_semantic_sample_counts": semantic_counts,
        "step6a_sample_axis": step6a.get("sample_axis"),
        "step7_patch_counts": {
            "small": int(
                payloads["step7a"].get(
                    "accepted_patch_count",
                    payloads["step7a"].get("post_spacing_patch_count", 0),
                )
            ),
            "medium": int(payloads["step7b"].get("patch_count", 0)),
            "large": int(payloads["step7c"].get("patch_count", 0)),
        },
        "step7d_patch_count": int(payloads["step7d"].get("patch_count", 0)),
        "step8_patch_count": int(
            payloads["step8"].get("output", {}).get("patch_count", len(final))
        ),
        "final_layer_counts": final_layer_counts,
        "final_fracture_scale_counts": {
            str(key): int(value)
            for key, value in final["FractureScale"].value_counts().items()
        },
        "failures": [name for name, passed in checks.items() if not passed],
    }
    output = root / "validation_summary.json"
    output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
