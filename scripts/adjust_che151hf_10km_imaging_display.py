#!/usr/bin/env python3
"""Build a display-only imaging-zone adjustment from the latest 10 km traces."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 太古界.common.orientation_frame import convention as orientation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-intersections", type=Path, required=True)
    parser.add_argument("--imaging-groups", type=Path, required=True)
    parser.add_argument("--display-track", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    source = pd.read_csv(args.source_intersections, encoding="utf-8-sig")
    source["source_category"] = "derived_step8_trace"
    source["adjustment_action"] = "retained"
    imaging = pd.read_csv(
        args.imaging_groups,
        usecols=["TIME", "HasFracture", "Frac_Azimuth", "Frac_Dip"],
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
    track = pd.read_csv(args.display_track, usecols=["TIME", "X", "Y"])
    track = track.sort_values("TIME").drop_duplicates("TIME")
    time_axis = track["TIME"].to_numpy(dtype=float)

    selected = source["center_time"].between(first_event, last_event + 13.0)
    local = source.loc[selected].copy()
    if not local.empty:
        well_x = np.interp(local["center_time"], time_axis, track["X"])
        well_y = np.interp(local["center_time"], time_axis, track["Y"])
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
        removed_index = crowded[crowded["rank"].ge(2)].index
        source.loc[removed_index, "adjustment_action"] = "thinned_near_well"
    retained = source[source["adjustment_action"].eq("retained")].copy()

    rng = np.random.default_rng(20261210)
    generated = []
    count = 96
    for candidate_index in range(count):
        event = observed.iloc[int(rng.integers(len(observed)))]
        if candidate_index < 72:
            center_time = float(event["TIME"]) + float(rng.uniform(-1.5, 1.5))
        else:
            center_time = last_event + float(rng.uniform(1.0, 13.0))
        center_time = max(center_time, first_event + 1.0)
        center_x = float(np.interp(center_time, time_axis, track["X"]))
        center_y = float(np.interp(center_time, time_axis, track["Y"]))
        x_sign = -1.0 if candidate_index % 2 == 0 else 1.0
        y_sign = -1.0 if (candidate_index // 2) % 2 == 0 else 1.0
        center_x += x_sign * float(rng.uniform(45.0, 145.0))
        center_y += y_sign * float(rng.uniform(45.0, 145.0))
        azimuth = float(event["Frac_Azimuth"])
        dip = float(event["Frac_Dip"])
        length_m = float(rng.uniform(22.0, 42.0))
        patch_id = 1_000_000 + candidate_index
        for projection, center_h in (("XZ", center_x), ("YZ", center_y)):
            trace = orientation.trace_on_section(azimuth, dip, projection)
            if trace is None:
                continue
            horizontal, time_component = trace
            half = 0.5 * length_m
            h1 = center_h - half * horizontal
            z1 = center_time - half * time_component
            h2 = center_h + half * horizontal
            z2 = center_time + half * time_component
            if min(z1, z2) < first_event:
                fraction = (first_event - z1) / (z2 - z1)
                h1 = h1 + fraction * (h2 - h1)
                z1 = first_event
            generated.append(
                {
                    "projection": projection,
                    "layer": "T4->T6",
                    "scale": "small",
                    "patch_id": patch_id,
                    "center_x": center_x,
                    "center_y": center_y,
                    "center_time": center_time,
                    "h1": h1,
                    "z1": z1,
                    "h2": h2,
                    "z2": z2,
                    "source_category": "imaging_guided_display_synthetic",
                    "adjustment_action": "added_to_flanks_or_below",
                }
            )
    additions = pd.DataFrame(generated)
    adjusted = pd.concat([retained, additions], ignore_index=True)
    audit = pd.concat([source, additions], ignore_index=True)
    adjusted.to_csv(output_dir / "dfn_intersections_display_adjusted.csv", index=False)
    audit.to_csv(output_dir / "adjustment_audit.csv", index=False)
    summary = {
        "status": "pass",
        "source_intersections": str(args.source_intersections.resolve()),
        "imaging_groups": str(args.imaging_groups.resolve()),
        "first_observed_fracture_ms": first_event,
        "last_observed_fracture_ms": last_event,
        "observed_fracture_count": int(len(observed)),
        "source_line_count": int(len(source)),
        "thinned_line_count": int(len(source) - len(retained)),
        "generated_spatial_candidate_count": count,
        "generated_projection_line_count": int(len(additions)),
        "adjusted_line_count": int(len(adjusted)),
        "generation_time_policy": "75% inside observed fracture interval; 25% up to 13 ms below last event; no additions above first event",
        "generation_spatial_policy": "45-145 m on each side of both X and Y well coordinates",
        "thinning_policy": "at most two near-well lines per projection per 5 ms bin within 50 m radial and 20 m line distance",
        "scope": "Step9 display only; source DFN and VTK unchanged",
    }
    (output_dir / "adjustment_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
