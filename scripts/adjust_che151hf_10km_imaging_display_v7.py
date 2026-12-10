#!/usr/bin/env python3
"""Rebalance v6 display traces against adjacent imaging-window density."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def select_spread(indices: pd.Index, frame: pd.DataFrame, limit: int, lower_h: float, first_time: float) -> pd.Index:
    if len(indices) <= limit:
        return indices
    candidates = frame.loc[indices].copy()
    candidates["horizontal_cell"] = np.floor((candidates["center_h"] - lower_h) / 75.0).astype(int)
    candidates["time_cell"] = np.floor((candidates["center_time"] - first_time) / 10.0).astype(int)
    candidates["priority"] = pd.util.hash_pandas_object(
        candidates[["patch_id", "projection", "center_time"]], index=False
    ).to_numpy(dtype=np.uint64)
    candidates = candidates.sort_values(["horizontal_cell", "time_cell", "priority"])
    candidates["cell_rank"] = candidates.groupby(["horizontal_cell", "time_cell"]).cumcount()
    candidates = candidates.sort_values(["cell_rank", "priority"])
    return candidates.index[:limit]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-audit", type=Path, required=True)
    parser.add_argument("--imaging-groups", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--background-ratio", type=float, default=1.2)
    args = parser.parse_args()
    if args.background_ratio <= 0:
        raise ValueError("background ratio must be positive")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    audit = pd.read_csv(args.input_audit, encoding="utf-8-sig")
    audit["previous_action"] = audit["adjustment_action"]
    audit["adjustment_action"] = "retained_source"
    synthetic = audit["source_category"].eq("imaging_guided_display_synthetic")
    audit.loc[synthetic, "adjustment_action"] = "retained_synthetic"
    observed = pd.read_csv(
        args.imaging_groups,
        usecols=["TIME", "X", "Y", "HasFracture", "Frac_Azimuth", "Frac_Dip"],
    )
    observed = observed[
        observed["HasFracture"].eq(1)
        & observed["Frac_Azimuth"].notna()
        & observed["Frac_Dip"].notna()
    ]
    if observed.empty:
        raise ValueError("no imaging fracture events")
    first_time, last_time = float(observed["TIME"].min()), float(observed["TIME"].max())
    duration = last_time - first_time
    if duration <= 0:
        raise ValueError("imaging time range must be positive")
    bounds = {
        "XZ": (float(observed["X"].min()), float(observed["X"].max())),
        "YZ": (float(observed["Y"].min()), float(observed["Y"].max())),
    }
    audit["center_h"] = (audit["h1"] + audit["h2"]) / 2.0
    stats = {}
    for projection, (lower, upper) in bounds.items():
        small = audit["projection"].eq(projection) & audit["scale"].eq("small")
        in_time = audit["center_time"].between(first_time, last_time)
        inside = small & in_time & audit["center_h"].between(lower, upper)
        left = small & in_time & audit["center_h"].between(lower - 600.0, lower, inclusive="left")
        right = small & in_time & audit["center_h"].between(upper, upper + 600.0, inclusive="right")
        flank_count = int((left | right).sum())
        target_inside = min(int((inside & ~synthetic).sum()), round(
            flank_count * (upper - lower) / 1200.0 * args.background_ratio
        ))
        source_indices = audit.index[inside & ~synthetic]
        keep = select_spread(source_indices, audit, target_inside, lower, first_time)
        audit.loc[source_indices.difference(keep), "adjustment_action"] = "thinned_background_match"
        audit.loc[audit.index[inside & synthetic], "adjustment_action"] = "removed_internal_synthetic"

        below = small & audit["center_h"].between(lower, upper) & audit["center_time"].gt(last_time) & audit["center_time"].le(last_time + 100.0)
        below_source = int((below & ~synthetic).sum())
        target_below = max(below_source, round(
            flank_count * (upper - lower) / 1200.0 * (100.0 / duration) * args.background_ratio
        ))
        below_synthetic = audit.index[below & synthetic]
        keep_below = select_spread(below_synthetic, audit, max(0, target_below - below_source), lower, last_time)
        audit.loc[below_synthetic.difference(keep_below), "adjustment_action"] = "thinned_below_background_match"
        stats[projection] = {
            "rectangle_horizontal_m": [lower, upper],
            "flank_count_left_right_600m": [int(left.sum()), int(right.sum())],
            "target_inside": target_inside,
            "retained_inside_source": len(keep),
            "removed_inside_synthetic": int((inside & synthetic).sum()),
            "target_below": target_below,
            "retained_below_synthetic": len(keep_below),
            "retained_below_source": below_source,
        }

    removed = audit["adjustment_action"].str.startswith(("thinned", "removed"))
    adjusted = audit.loc[~removed].drop(columns=["previous_action", "center_h"])
    audit.drop(columns=["center_h"]).to_csv(output_dir / "adjustment_audit.csv", index=False)
    adjusted.to_csv(output_dir / "dfn_intersections_display_adjusted.csv", index=False)
    summary = {
        "status": "pass",
        "input_audit": str(args.input_audit.resolve()),
        "imaging_groups": str(args.imaging_groups.resolve()),
        "time_window_ms": [first_time, last_time],
        "background_ratio": args.background_ratio,
        "background_policy": "small-scale line counts in the same observed time window, adjacent 600 m on each side; normalize by horizontal width; no mandatory addition count",
        "source_line_count": int((~synthetic).sum()),
        "input_synthetic_line_count": int(synthetic.sum()),
        "output_line_count": len(adjusted),
        "actions": audit["adjustment_action"].value_counts().to_dict(),
        "by_projection": stats,
        "limitation": "2D display density matching only; fixed absolute time window is not a stratigraphic-coordinate comparison; imaging measurements are not individually mapped to source intersection IDs",
        "scope": "Step9 display only; Step8 DFN and VTK unchanged",
    }
    (output_dir / "adjustment_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
