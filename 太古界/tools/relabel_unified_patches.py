#!/usr/bin/env python3
"""Relabel two-model-layer DFN patches into the four unified Taigu semantic layers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


LAYER_CODE = {
    "上部复合层": 1,
    "太古界风化壳": 2,
    "上部补充层": 3,
    "基底以下补充层": 4,
}
MODEL_LAYER = {
    "上部补充层": "上部复合层",
    "上部复合层": "上部复合层",
    "太古界风化壳": "太古界风化壳",
    "基底以下补充层": "太古界风化壳",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--horizon-csv", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    return parser.parse_args()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def semantic_layer(
    time_ms: float,
    top_v: float,
    top: float,
    mid: float,
    base: float,
    base_v: float,
) -> str | None:
    if not all(np.isfinite(v) for v in (time_ms, top_v, top, mid, base, base_v)):
        return None
    if top_v <= time_ms < top:
        return "上部补充层"
    if top <= time_ms < mid:
        return "上部复合层"
    if mid <= time_ms <= base:
        return "太古界风化壳"
    if base < time_ms <= base_v:
        return "基底以下补充层"
    return None


def row_value(row: Any, *names: str) -> Any:
    for name in names:
        if hasattr(row, name):
            return getattr(row, name)
    raise AttributeError(f"none of the row fields exist: {names}")


def main() -> int:
    args = parse_args()
    patches = pd.read_csv(args.input_csv.resolve(), low_memory=False)
    horizon = pd.read_csv(
        args.horizon_csv.resolve(),
        encoding="utf-8-sig",
        usecols=[
            "TraceIdx",
            "X",
            "Y",
            "TopVTimeMs",
            "TopTimeMs",
            "MidTimeMs",
            "BaseTimeMs",
            "BaseVTimeMs",
            "SurfaceValid",
        ],
    )
    for column in horizon.columns:
        horizon[column] = pd.to_numeric(horizon[column], errors="coerce")
    horizon = horizon.dropna(subset=["TraceIdx", "X", "Y"]).reset_index(drop=True)
    tree = cKDTree(horizon[["X", "Y"]].to_numpy(dtype=np.float64))

    output = patches.copy()
    for source, target in (
        ("X", "CenterX"),
        ("Y", "CenterY"),
        ("TIME", "CenterTime"),
    ):
        if target not in output.columns and source in output.columns:
            output[target] = output[source]
    original_layer = (
        output["LayerGroup"].astype(str)
        if "LayerGroup" in output.columns
        else pd.Series("", index=output.index, dtype=str)
    )
    output["ModelLayerGroup"] = original_layer
    assigned: list[str] = []
    trace_ids: list[int] = []
    local_values: list[tuple[float, float, float, float, float, float]] = []
    distances: list[float] = []
    fallback_count = 0

    for row in output.itertuples(index=False):
        center_x = float(row_value(row, "CenterX", "X"))
        center_y = float(row_value(row, "CenterY", "Y"))
        center_time = float(row_value(row, "CenterTime", "TIME"))
        distance, index = tree.query([center_x, center_y], k=1)
        local = horizon.iloc[int(index)]
        top_v = float(local["TopVTimeMs"])
        top = float(local["TopTimeMs"])
        mid = float(local["MidTimeMs"])
        base = float(local["BaseTimeMs"])
        base_v = float(local["BaseVTimeMs"])
        layer = semantic_layer(center_time, top_v, top, mid, base, base_v)
        if layer is None:
            model_layer = str(row_value(row, "LayerGroup"))
            layer = (
                "基底以下补充层"
                if model_layer == "太古界风化壳" and center_time > base
                else "上部补充层"
                if model_layer == "上部复合层" and center_time < top
                else model_layer
            )
            fallback_count += 1
        assigned.append(layer)
        trace_ids.append(int(local["TraceIdx"]))
        local_values.append((top_v, top, mid, base, base_v, float(distance)))
        distances.append(float(distance))

    output["LayerGroup"] = assigned
    output["LayerCode"] = [LAYER_CODE.get(layer, 0) for layer in assigned]
    output["ModelLayerGroup"] = [MODEL_LAYER.get(layer, layer) for layer in assigned]
    output["SemanticLayerCode"] = output["LayerCode"]
    output["SourceTraceIdx"] = trace_ids
    local_array = np.asarray(local_values, dtype=np.float64)
    output["LocalTopVTimeMs"] = local_array[:, 0]
    output["LocalTopTimeMs"] = local_array[:, 1]
    output["LocalMidTimeMs"] = local_array[:, 2]
    output["LocalBaseTimeMs"] = local_array[:, 3]
    output["LocalBaseVTimeMs"] = local_array[:, 4]
    output["HorizonLookupDistanceM"] = local_array[:, 5]
    output["TimeWindowMin"] = [
        {
            "上部补充层": row[0],
            "上部复合层": row[1],
            "太古界风化壳": row[2],
            "基底以下补充层": row[3],
        }.get(layer, np.nan)
        for layer, row in zip(assigned, local_values)
    ]
    output["TimeWindowMax"] = [
        {
            "上部补充层": row[1],
            "上部复合层": row[2],
            "太古界风化壳": row[3],
            "基底以下补充层": row[4],
        }.get(layer, np.nan)
        for layer, row in zip(assigned, local_values)
    ]
    output["LayerThickness"] = (
        pd.to_numeric(output["TimeWindowMax"], errors="coerce")
        - pd.to_numeric(output["TimeWindowMin"], errors="coerce")
    )
    output["HorizonCenterInside"] = (
        pd.to_numeric(output["CenterTime"], errors="coerce").between(
            pd.to_numeric(output["TimeWindowMin"], errors="coerce"),
            pd.to_numeric(output["TimeWindowMax"], errors="coerce"),
            inclusive="both",
        )
    ).astype(np.uint8)
    if output["LayerGroup"].eq("基底以下补充层").any():
        output.loc[
            output["LayerGroup"].eq("基底以下补充层"), "ConstraintLevel"
        ] = "low_confidence_proxy"

    output_path = args.output_csv.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False, encoding="utf-8-sig")
    counts = {
        str(key): int(value)
        for key, value in output["LayerGroup"].value_counts().sort_index().items()
    }
    summary = {
        "status": "pass",
        "input_csv": str(args.input_csv.resolve()),
        "output_csv": str(output_path),
        "patch_count": int(len(output)),
        "layer_counts": counts,
        "model_layer_counts": {
            str(key): int(value)
            for key, value in output["ModelLayerGroup"]
            .value_counts()
            .sort_index()
            .items()
        },
        "fallback_center_count": int(fallback_count),
        "center_inside_assigned_layer_count": int(
            output["HorizonCenterInside"].sum()
        ),
        "horizon_lookup_distance_m": {
            "min": float(np.min(distances)) if distances else None,
            "max": float(np.max(distances)) if distances else None,
            "mean": float(np.mean(distances)) if distances else None,
        },
        "checks": {
            "at_least_one_semantic_layer": bool(counts),
            "all_layer_codes_recognized": bool(
                output["LayerCode"].astype(int).isin(LAYER_CODE.values()).all()
            ),
        },
    }
    summary["status"] = (
        "pass" if all(summary["checks"].values()) else "fail"
    )
    write_json(args.summary_json.resolve(), summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
