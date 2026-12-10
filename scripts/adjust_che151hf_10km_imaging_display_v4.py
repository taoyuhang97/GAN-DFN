#!/usr/bin/env python3
"""Build a display-only, density-aware imaging-zone adjustment for the 10 km section."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 太古界.common.orientation_frame import convention as orientation


def clip_to_time_window(h1, z1, h2, z2, lower, upper):
    if z1 == z2:
        return None if not lower <= z1 <= upper else (h1, z1, h2, z2)
    clipped_low = max(min(z1, z2), lower)
    clipped_high = min(max(z1, z2), upper)
    if clipped_high <= clipped_low:
        return None
    low_h = h1 + (clipped_low - z1) * (h2 - h1) / (z2 - z1)
    high_h = h1 + (clipped_high - z1) * (h2 - h1) / (z2 - z1)
    if z1 < z2:
        return low_h, clipped_low, high_h, clipped_high
    return high_h, clipped_high, low_h, clipped_low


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
    lower_limit = last_event + 100.0
    track = pd.read_csv(args.display_track, usecols=["TIME", "X", "Y"])
    track = track.sort_values("TIME").drop_duplicates("TIME")
    time_axis = track["TIME"].to_numpy(dtype=float)
    x_axis = track["X"].to_numpy(dtype=float)
    y_axis = track["Y"].to_numpy(dtype=float)

    selected = source["center_time"].between(first_event, lower_limit)
    local = source.loc[selected].copy()
    well_x = np.interp(local["center_time"], time_axis, x_axis)
    well_y = np.interp(local["center_time"], time_axis, y_axis)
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

    density = {}
    for projection, axis in (("XZ", x_axis), ("YZ", y_axis)):
        lines = retained[retained["projection"].eq(projection)]
        times = lines["center_time"].to_numpy(dtype=float)
        horizontal = lines[["h1", "h2"]].mean(axis=1).to_numpy(dtype=float)
        relative_horizontal = horizontal - np.interp(times, time_axis, axis)
        density[projection] = (times, relative_horizontal)

    rng = np.random.default_rng(20261211)
    generated = []
    accepted_count = 0
    attempt_count = 0
    target_count = 160
    while accepted_count < target_count and attempt_count < 50000:
        attempt_count += 1
        event = observed.iloc[int(rng.integers(len(observed)))]
        if rng.random() < 0.65:
            center_time = float(event["TIME"]) + float(rng.normal(0.0, 8.0))
            center_time = float(np.clip(center_time, first_event + 1.0, last_event))
        else:
            center_time = last_event + 100.0 * float(rng.beta(1.0, 2.0))
        anchor_x = float(np.interp(center_time, time_axis, x_axis))
        anchor_y = float(np.interp(center_time, time_axis, y_axis))
        radial_distance = 575.0 * float(np.sqrt(rng.random()))
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        offset_x = radial_distance * np.cos(angle)
        offset_y = radial_distance * np.sin(angle)
        center_x = anchor_x + offset_x
        center_y = anchor_y + offset_y
        spatial_weight = (1.0 - radial_distance / 600.0) ** 1.2
        if rng.random() >= spatial_weight:
            continue
        local_counts = []
        for projection, offset in (("XZ", offset_x), ("YZ", offset_y)):
            times, relative_horizontal = density[projection]
            local_counts.append(int(np.count_nonzero(
                (np.abs(times - center_time) <= 12.0)
                & (np.abs(relative_horizontal - offset) <= 75.0)
            )))
        crowd_weight = np.exp(-max(local_counts) / 12.0)
        if rng.random() >= crowd_weight:
            continue
        azimuth = float(event["Frac_Azimuth"])
        dip = float(event["Frac_Dip"])
        length_m = float(rng.uniform(22.0, 42.0))
        candidate_lines = []
        for projection, center_h, anchor_h in (
            ("XZ", center_x, anchor_x), ("YZ", center_y, anchor_y)
        ):
            trace = orientation.trace_on_section(azimuth, dip, projection)
            if trace is None:
                break
            horizontal, time_component = trace
            half = 0.5 * length_m
            clipped = clip_to_time_window(
                center_h - half * horizontal,
                center_time - half * time_component,
                center_h + half * horizontal,
                center_time + half * time_component,
                first_event,
                lower_limit,
            )
            if clipped is None or max(abs(clipped[0] - anchor_h), abs(clipped[2] - anchor_h)) > 600.0:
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
                "center_x": center_x,
                "center_y": center_y,
                "center_time": center_time,
                "h1": h1,
                "z1": z1,
                "h2": h2,
                "z2": z2,
                "source_category": "imaging_guided_display_synthetic",
                "adjustment_action": "added_density_aware_flanks_or_below",
                "distance_to_well_m": radial_distance,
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
        "first_observed_fracture_ms": first_event,
        "last_observed_fracture_ms": last_event,
        "below_limit_ms": lower_limit,
        "source_line_count": int(len(source)),
        "thinned_line_count": int(len(source) - len(retained)),
        "generated_spatial_candidate_count": accepted_count,
        "generated_projection_line_count": int(len(additions)),
        "adjusted_line_count": int(len(adjusted)),
        "attempt_count": attempt_count,
        "generation_time_policy": "65% near observed events with 8 ms jitter; 35% below last event with triangular taper to +100 ms; vertices clipped to observed-first through last+100 ms",
        "generation_spatial_policy": "isotropic offsets to 575 m; acceptance decays as (1-r/600)^1.2; all projected endpoints within 600 m",
        "density_policy": "acceptance exp(-max(XZ,YZ nearby retained-line counts)/12), within 75 m and 12 ms",
        "track_below_log_policy": "last measured display-track position used as spatial anchor only",
        "scope": "Step9 display only; source DFN and VTK unchanged",
    }
    (output_dir / "adjustment_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
