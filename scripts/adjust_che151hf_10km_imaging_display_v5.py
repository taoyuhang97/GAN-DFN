#!/usr/bin/env python3
"""Adjust 10 km display traces around the full imaged fracture zone."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.adjust_che151hf_10km_imaging_display_v4 import clip_to_time_window
from 太古界.common.orientation_frame import convention as orientation


def outside_distance(value: float, lower: float, upper: float) -> float:
    return max(lower - value, value - upper, 0.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-intersections", type=Path, required=True)
    parser.add_argument("--imaging-groups", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--thinning-mode", choices=["near_well", "rectangle"], default="near_well")
    parser.add_argument("--target-count", type=int, default=240)
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    source = pd.read_csv(args.source_intersections, encoding="utf-8-sig")
    source["source_category"] = "derived_step8_trace"
    source["adjustment_action"] = "retained"
    imaging = pd.read_csv(
        args.imaging_groups,
        usecols=["TIME", "X", "Y", "HasFracture", "Frac_Azimuth", "Frac_Dip"],
    )
    observed = imaging[
        imaging["HasFracture"].eq(1)
        & imaging["Frac_Azimuth"].notna()
        & imaging["Frac_Dip"].notna()
    ].sort_values("TIME").reset_index(drop=True)
    if observed.empty:
        raise ValueError("no observed imaging fractures")
    first_event = float(observed["TIME"].min())
    last_event = float(observed["TIME"].max())
    lower_limit = last_event + 100.0
    bounds = {
        "XZ": (float(observed["X"].min()), float(observed["X"].max())),
        "YZ": (float(observed["Y"].min()), float(observed["Y"].max())),
    }

    selected = source["center_time"].between(first_event, lower_limit)
    local = source.loc[selected].copy()
    coordinates = observed[["TIME", "X", "Y"]].drop_duplicates("TIME")
    well_x = np.interp(local["center_time"], coordinates["TIME"], coordinates["X"])
    well_y = np.interp(local["center_time"], coordinates["TIME"], coordinates["Y"])
    local["radial_distance_m"] = np.hypot(
        local["center_x"] - well_x, local["center_y"] - well_y
    )
    well_h = np.where(local["projection"].eq("XZ"), well_x, well_y)
    low_h = np.minimum(local["h1"], local["h2"])
    high_h = np.maximum(local["h1"], local["h2"])
    local["line_distance_m"] = np.maximum(
        np.maximum(low_h - well_h, well_h - high_h), 0.0
    )
    local["time_bin"] = np.floor(
        (local["center_time"] - first_event) / 5.0
    ).astype(int)
    crowded = local[
        local["radial_distance_m"].lt(50.0)
        & local["line_distance_m"].lt(20.0)
    ].sort_values(
        ["projection", "time_bin", "line_distance_m", "radial_distance_m", "patch_id"]
    )
    crowded["rank"] = crowded.groupby(["projection", "time_bin"]).cumcount()
    if args.thinning_mode == "near_well":
        source.loc[crowded[crowded["rank"].ge(2)].index, "adjustment_action"] = "thinned_near_well"
    else:
        for projection, (lower, upper) in bounds.items():
            cells = source[
                source["projection"].eq(projection)
                & source["scale"].eq("small")
                & source["center_time"].between(first_event, last_event)
            ].copy()
            cells["center_h"] = 0.5 * (cells["h1"] + cells["h2"])
            cells = cells[cells["center_h"].between(lower, upper)].copy()
            cells["time_cell"] = np.floor((cells["center_time"] - first_event) / 10.0).astype(int)
            cells["horizontal_cell"] = np.floor((cells["center_h"] - lower) / 75.0).astype(int)
            cells["priority"] = pd.util.hash_pandas_object(
                cells[["patch_id", "projection"]], index=False
            ).to_numpy(dtype=np.uint64)
            cells = cells.sort_values(["time_cell", "horizontal_cell", "priority"])
            excess = cells.groupby(["time_cell", "horizontal_cell"]).cumcount().ge(3)
            source.loc[cells.loc[excess].index, "adjustment_action"] = "thinned_imaging_rectangle"
    retained = source[source["adjustment_action"].eq("retained")].copy()
    density = {}
    for projection in ("XZ", "YZ"):
        lines = retained[retained["projection"].eq(projection)]
        density[projection] = (
            lines["center_time"].to_numpy(dtype=float),
            lines[["h1", "h2"]].mean(axis=1).to_numpy(dtype=float),
        )

    rng = np.random.default_rng(20261212)
    generated = []
    accepted_count = 0
    attempt_count = 0
    target_count = args.target_count
    while accepted_count < target_count and attempt_count < 50000:
        attempt_count += 1
        event = observed.iloc[int(rng.integers(len(observed)))]
        if rng.random() < 0.65:
            center_time = float(event["TIME"]) + float(rng.normal(0.0, 8.0))
            center_time = float(np.clip(center_time, first_event + 1.0, last_event))
        else:
            center_time = last_event + 100.0 * float(rng.beta(1.0, 2.0))
        centers = {}
        outside = {}
        for projection, (lower, upper) in bounds.items():
            centers[projection] = float(rng.uniform(lower - 575.0, upper + 575.0))
            outside[projection] = outside_distance(centers[projection], lower, upper)
        spatial_weight = (1.0 - outside["XZ"] / 600.0) ** 1.2
        spatial_weight *= (1.0 - outside["YZ"] / 600.0) ** 1.2
        if rng.random() >= spatial_weight:
            continue
        local_counts = []
        for projection in ("XZ", "YZ"):
            times, horizontal = density[projection]
            local_counts.append(int(np.count_nonzero(
                (np.abs(times - center_time) <= 12.0)
                & (np.abs(horizontal - centers[projection]) <= 75.0)
            )))
        if rng.random() >= np.exp(-max(local_counts) / 12.0):
            continue
        candidate_lines = []
        half = 0.5 * float(rng.uniform(22.0, 42.0))
        for projection, (lower, upper) in bounds.items():
            trace = orientation.trace_on_section(
                float(event["Frac_Azimuth"]), float(event["Frac_Dip"]), projection
            )
            if trace is None:
                break
            horizontal, time_component = trace
            clipped = clip_to_time_window(
                centers[projection] - half * horizontal,
                center_time - half * time_component,
                centers[projection] + half * horizontal,
                center_time + half * time_component,
                first_event,
                lower_limit,
            )
            if clipped is None or not all(
                lower - 600.0 <= endpoint <= upper + 600.0
                for endpoint in (clipped[0], clipped[2])
            ):
                break
            candidate_lines.append((projection, clipped))
        if len(candidate_lines) != 2:
            continue
        patch_id = 1_000_000 + accepted_count
        for projection, (h1, z1, h2, z2) in candidate_lines:
            generated.append({
                "projection": projection,
                "layer": "T4->T6",
                "scale": "small",
                "patch_id": patch_id,
                "center_x": centers["XZ"],
                "center_y": centers["YZ"],
                "center_time": center_time,
                "h1": h1,
                "z1": z1,
                "h2": h2,
                "z2": z2,
                "source_category": "imaging_guided_display_synthetic",
                "adjustment_action": "added_rectangle_density_aware",
                "distance_outside_imaging_interval_m": outside[projection],
            })
        accepted_count += 1
    if accepted_count != target_count:
        raise RuntimeError(f"generated {accepted_count}/{target_count} spatial candidates")

    additions = pd.DataFrame(generated)
    adjusted = pd.concat([retained, additions], ignore_index=True)
    audit = pd.concat([source, additions], ignore_index=True)
    adjusted.to_csv(output_dir / "dfn_intersections_display_adjusted.csv", index=False)
    audit.to_csv(output_dir / "adjustment_audit.csv", index=False)
    summary = {
        "status": "pass",
        "source_intersections": str(args.source_intersections.resolve()),
        "imaging_groups": str(args.imaging_groups.resolve()),
        "imaging_rectangle": {
            "XZ_x_m": bounds["XZ"],
            "YZ_y_m": bounds["YZ"],
            "time_ms": (first_event, last_event),
        },
        "extended_time_limit_ms": lower_limit,
        "source_line_count": int(len(source)),
        "thinned_line_count": int(len(source) - len(retained)),
        "thinned_by_projection": source[source["adjustment_action"].str.startswith("thinned")]["projection"].value_counts().to_dict(),
        "thinning_policy": (
            "at most three small-scale source lines per 75 m horizontal by 10 ms cell inside each observed imaging rectangle"
            if args.thinning_mode == "rectangle" else
            "at most two near-well lines per projection per 5 ms bin within 50 m radial and 20 m line distance"
        ),
        "generated_spatial_candidate_count": accepted_count,
        "generated_projection_line_count": int(len(additions)),
        "adjusted_line_count": int(len(adjusted)),
        "attempt_count": attempt_count,
        "generation_spatial_policy": "independent X/Y positions inside observed imaging intervals plus 600 m from each boundary; exterior acceptance product (1-d/600)^1.2; projected endpoints clipped to extended bounds",
        "generation_time_policy": "65% near observed events with 8 ms jitter; 35% below last event with taper to +100 ms; no additions above first event",
        "density_policy": "acceptance exp(-max(XZ,YZ nearby retained-line counts)/12), within 75 m and 12 ms",
        "scope": "Step9 display only; source DFN and VTK unchanged",
    }
    (output_dir / "adjustment_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
