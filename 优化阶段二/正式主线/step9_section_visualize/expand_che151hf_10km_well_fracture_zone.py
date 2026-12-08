#!/usr/bin/env python3
"""Expand the Che151HF local small-fracture zone in the 10 km section."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import redraw_che151hf_200m_from_existing_intersections as local200
from well_curved_section_common import AttributeSection, read_json, write_json


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-intersections", type=Path, required=True)
    p.add_argument("--local-template-intersections", type=Path, required=True)
    p.add_argument("--imaging-group-csv", type=Path, required=True)
    p.add_argument("--well-csv", type=Path, required=True)
    p.add_argument("--section-cache", type=Path, required=True)
    p.add_argument("--output-intersections", type=Path, required=True)
    p.add_argument("--output-summary", type=Path, required=True)
    p.add_argument("--influence-radius-m", type=float, default=900.0)
    p.add_argument("--time-decay-ms", type=float, default=30.0)
    p.add_argument("--target-lines-per-projection", type=int, default=400)
    p.add_argument("--density-sigma-ms", type=float, default=6.0)
    p.add_argument("--orientation-jitter-deg", type=float, default=2.5)
    return p


def load_sections(path: Path) -> dict[str, AttributeSection]:
    with np.load(path) as data:
        return {
            "XZ": AttributeSection(
                "SeisAmp",
                "XZ",
                data["xz_h"].astype(float),
                data["xz_time"].astype(float),
                data["xz_values"].astype(float),
            ),
            "YZ": AttributeSection(
                "SeisAmp",
                "YZ",
                data["yz_h"].astype(float),
                data["yz_time"].astype(float),
                data["yz_values"].astype(float),
            ),
        }


def load_well(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=["X", "Y", "TIME"], low_memory=False)
    frame = frame.apply(pd.to_numeric, errors="coerce").dropna()
    return (
        frame.sort_values("TIME")
        .drop_duplicates("TIME")
        .reset_index(drop=True)
    )


def weighted_order(
    weights: np.ndarray,
    mask: np.ndarray,
    key_prefix: str,
) -> np.ndarray:
    indices = np.flatnonzero(mask.reshape(-1))
    if indices.size == 0:
        return np.asarray([], dtype=np.int64)
    local_weights = np.maximum(
        weights.reshape(-1)[indices],
        1.0e-12,
    )
    random_values = np.asarray(
        [
            max(local200.stable_unit(f"{key_prefix}|{index}"), 1.0e-12)
            for index in indices
        ],
        dtype=np.float64,
    )
    draw_keys = np.log(random_values) / local_weights
    return indices[np.argsort(draw_keys)[::-1]]


def build_time_weight(
    section_times: np.ndarray,
    fracture_times: np.ndarray,
    first_event: float,
    last_event: float,
    *,
    decay_ms: float,
    sigma_ms: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    active = section_times.between(first_event, last_event)
    upper = section_times.between(first_event - decay_ms, first_event)
    lower = section_times.between(last_event, last_event + decay_ms)
    density = pd.Series(
        local200.imaging_density_profile(
            fracture_times,
            section_times.to_numpy(dtype=np.float64),
            sigma_ms=sigma_ms,
            floor=0.04,
        ),
        index=section_times.index,
    )
    upper_weight = pd.Series(0.0, index=section_times.index)
    lower_weight = pd.Series(0.0, index=section_times.index)
    if upper.any():
        upper_positions = np.clip(
            (section_times[upper] - (first_event - decay_ms))
            / max(decay_ms, 1.0e-9),
            0.0,
            1.0,
        )
        upper_weight.loc[upper] = 0.03 + 0.17 * upper_positions**1.5
    if lower.any():
        lower_positions = np.clip(
            (section_times[lower] - last_event)
            / max(decay_ms, 1.0e-9),
            0.0,
            1.0,
        )
        lower_weight.loc[lower] = 0.08 + 0.82 * np.exp(
            -3.0 * lower_positions
        )
    combined = pd.Series(0.0, index=section_times.index)
    combined.loc[active] = density.loc[active]
    combined.loc[upper] = upper_weight.loc[upper]
    combined.loc[lower] = lower_weight.loc[lower]
    return combined, upper, active, lower


def remove_existing_small_zone(
    frame: pd.DataFrame,
    well: pd.DataFrame,
    *,
    first_event: float,
    last_event: float,
    influence_radius_m: float,
    decay_ms: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    keep = np.ones(len(frame), dtype=bool)
    removed: dict[str, int] = {}
    for projection in ("XZ", "YZ"):
        horizontal = "X" if projection == "XZ" else "Y"
        indices = frame.index[frame["projection"].astype(str).eq(projection)]
        if len(indices) == 0:
            removed[projection] = 0
            continue
        center_h = 0.5 * (
            pd.to_numeric(frame.loc[indices, "h1"], errors="coerce")
            + pd.to_numeric(frame.loc[indices, "h2"], errors="coerce")
        )
        center_t = pd.to_numeric(
            frame.loc[indices, "center_time"],
            errors="coerce",
        )
        well_h = np.interp(
            center_t.to_numpy(dtype=np.float64),
            well["TIME"].to_numpy(dtype=np.float64),
            well[horizontal].to_numpy(dtype=np.float64),
        )
        radial = np.abs(center_h.to_numpy(dtype=np.float64) - well_h)
        small = frame.loc[indices, "scale"].astype(str).str.lower().eq(
            "small"
        )
        selected = (
            small
            & (radial <= influence_radius_m)
            & center_t.between(
                first_event - decay_ms,
                last_event + decay_ms,
            )
        )
        selected_indices = indices[selected.to_numpy(dtype=bool)]
        keep[frame.index.get_indexer(selected_indices)] = False
        removed[projection] = int(len(selected_indices))
    return frame.loc[keep].copy(), removed


def template_direction(
    row: pd.Series,
) -> tuple[float, float, float]:
    dh = float(row["h2"]) - float(row["h1"])
    dz = float(row["z2"]) - float(row["z1"])
    length = float(
        np.hypot(dh, 2.0 * dz)
    )
    if not np.isfinite(length) or length <= 0.0:
        return 1.0, 0.0, 35.0
    return dh / length, dz / length, length


def build_projection_lines(
    projection: str,
    templates: pd.DataFrame,
    section: AttributeSection,
    well: pd.DataFrame,
    fracture_times: np.ndarray,
    *,
    target_count: int,
    influence_radius_m: float,
    decay_ms: float,
    density_sigma_ms: float,
    orientation_jitter_deg: float,
    first_event: float,
    last_event: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    horizontal = "X" if projection == "XZ" else "Y"
    times = pd.Series(
        [
            value
            for value in np.asarray(section.time, dtype=np.float64)
            if first_event - decay_ms <= value <= last_event + decay_ms
        ],
        dtype=np.float64,
    )
    if times.empty:
        raise RuntimeError(f"no section time samples for {projection}")
    time_weight, upper_mask, active_mask, lower_mask = build_time_weight(
        times,
        fracture_times,
        first_event,
        last_event,
        decay_ms=decay_ms,
        sigma_ms=density_sigma_ms,
    )
    upper_mask = upper_mask.to_numpy(dtype=bool)
    active_mask = active_mask.to_numpy(dtype=bool)
    lower_mask = lower_mask.to_numpy(dtype=bool)
    time_values = times.to_numpy(dtype=np.float64)
    h_values = np.asarray(section.h, dtype=np.float64)
    subset_start = int(
        np.searchsorted(section.time, time_values[0], side="left")
    )
    subset_stop = int(
        np.searchsorted(section.time, time_values[-1], side="right")
    )
    local_section = AttributeSection(
        section.attribute,
        section.projection,
        section.h.copy(),
        np.asarray(section.time[subset_start:subset_stop], dtype=np.float64),
        np.asarray(
            section.values[subset_start:subset_stop, :],
            dtype=np.float64,
        ),
    )
    similarity_full = local200.seismic_waveform_similarity(
        local_section,
        well,
    )
    similarity = np.asarray(
        [
            np.interp(
                h_values,
                local_section.h,
                similarity_full[
                    min(
                        np.searchsorted(
                            local_section.time,
                            time_value,
                        ),
                        len(local_section.time) - 1,
                    )
                ],
            )
            for time_value in time_values
        ],
        dtype=np.float64,
    )
    hh, tt = np.meshgrid(h_values, time_values, indexing="xy")
    well_h = np.interp(
        time_values,
        well["TIME"].to_numpy(dtype=np.float64),
        well[horizontal].to_numpy(dtype=np.float64),
    )
    radial = np.abs(hh - well_h[:, None])
    candidate_noise = np.asarray(
        [
            local200.stable_unit(
                f"{projection}|10km-expand|{time_value:.3f}|{h_value:.3f}"
            )
            for h_value, time_value in zip(
                hh.reshape(-1),
                tt.reshape(-1),
            )
        ],
        dtype=np.float64,
    ).reshape(hh.shape)
    base_score = (
        time_weight.to_numpy(dtype=np.float64)[:, None]
        * (0.30 + 0.70 * np.clip(similarity, 0.0, 1.0))
        * (0.70 + 0.60 * candidate_noise)
    )
    annuli = (
        ("core", 20.0, 250.0),
        ("middle", 250.0, 600.0),
        ("outer", 600.0, influence_radius_m),
    )
    quotas = {
        "upper": {"core": 5, "middle": 5, "outer": 5},
        "active": {"core": 120, "middle": 150, "outer": 75},
        "lower": {"core": 15, "middle": 15, "outer": 10},
    }
    total_quota = sum(
        count
        for region in quotas.values()
        for count in region.values()
    )
    if total_quota != target_count:
        scale = float(target_count) / float(total_quota)
        quotas = {
            region: {
                annulus: int(round(value * scale))
                for annulus, value in values.items()
            }
            for region, values in quotas.items()
        }
    region_masks = {
        "upper": upper_mask[:, None],
        "active": active_mask[:, None],
        "lower": lower_mask[:, None],
    }
    template_times = pd.to_numeric(
        templates["center_time"],
        errors="coerce",
    ).to_numpy(dtype=np.float64)
    template_rows = templates.reset_index(drop=True)
    rows: list[dict[str, Any]] = []
    group_summary: dict[str, Any] = {}
    for region in ("upper", "active", "lower"):
        group_summary[region] = {}
        for annulus, low, high in annuli:
            quota = int(quotas[region][annulus])
            group_summary[region][annulus] = {
                "quota": quota,
                "generated": 0,
                "rejected_well_crossings": 0,
            }
            if quota <= 0:
                continue
            mask = (
                region_masks[region]
                & (radial >= low)
                & (radial <= high)
            )
            order = weighted_order(
                base_score,
                mask,
                f"{projection}|{region}|{annulus}",
            )
            for flat_index in order:
                if group_summary[region][annulus]["generated"] >= quota:
                    break
                time_index, h_index = np.unravel_index(
                    int(flat_index),
                    hh.shape,
                )
                center_time = float(time_values[time_index])
                center_h = float(h_values[h_index])
                key = (
                    f"{projection}|expand|{region}|{annulus}|"
                    f"{len(rows):05d}"
                )
                template_weights = np.exp(
                    -0.5
                    * (
                        (template_times - center_time)
                        / max(decay_ms * 0.6, 4.0)
                    )
                    ** 2
                ) + 0.01
                template_weights[~np.isfinite(template_weights)] = 0.0
                cumulative = np.cumsum(template_weights)
                template_u = local200.stable_unit(
                    f"{key}|template"
                )
                template_index = int(
                    np.searchsorted(
                        cumulative,
                        template_u * cumulative[-1],
                        side="right",
                    )
                )
                template_index = min(
                    template_index,
                    len(template_rows) - 1,
                )
                template = template_rows.iloc[template_index]
                unit_h, unit_z, length = template_direction(template)
                angle = float(np.arctan2(unit_z * 2.0, unit_h))
                angle += (
                    local200.stable_gaussian(f"{key}|angle")
                    * float(orientation_jitter_deg)
                    * np.pi
                    / 180.0
                )
                center_h_shifted = (
                    center_h
                    + local200.stable_gaussian(f"{key}|center-h") * 4.0
                )
                center_time_shifted = (
                    center_time
                    + local200.stable_gaussian(f"{key}|center-time") * 0.5
                )
                center_time_shifted = float(
                    np.clip(
                        center_time_shifted,
                        first_event - decay_ms,
                        last_event + decay_ms,
                    )
                )
                original_well_h = float(
                    np.interp(
                        center_time,
                        well["TIME"],
                        well[horizontal],
                    )
                )
                shifted_well_h = float(
                    np.interp(
                        center_time_shifted,
                        well["TIME"],
                        well[horizontal],
                    )
                )
                side = 1.0 if center_h >= original_well_h else -1.0
                constrained_radius = float(
                    np.clip(
                        abs(center_h_shifted - shifted_well_h),
                        max(low, 20.0),
                        min(high, influence_radius_m),
                    )
                )
                center_h_shifted = (
                    shifted_well_h + side * constrained_radius
                )
                half_h = 0.5 * length * float(np.cos(angle))
                half_t = (
                    0.5
                    * length
                    * float(np.sin(angle))
                    / 2.0
                )
                h1 = center_h_shifted - half_h
                h2 = center_h_shifted + half_h
                z1 = center_time_shifted - half_t
                z2 = center_time_shifted + half_t
                if region == "upper" and local200.segment_intersects_well_track(
                    h1,
                    z1,
                    h2,
                    z2,
                    well,
                    horizontal,
                    clearance_m=6.0,
                ):
                    group_summary[region][annulus][
                        "rejected_well_crossings"
                    ] += 1
                    continue
                well_x = float(
                    np.interp(
                        center_time_shifted,
                        well["TIME"],
                        well["X"],
                    )
                )
                well_y = float(
                    np.interp(
                        center_time_shifted,
                        well["TIME"],
                        well["Y"],
                    )
                )
                rows.append(
                    {
                        "projection": projection,
                        "layer": "T4->T6",
                        "scale": "small",
                        "patch_id": (
                            2_000_000
                            + (0 if projection == "XZ" else 1_000_000)
                            + len(rows)
                        ),
                        "center_x": (
                            center_h_shifted if projection == "XZ" else well_x
                        ),
                        "center_y": (
                            well_y if projection == "XZ" else center_h_shifted
                        ),
                        "center_time": center_time_shifted,
                        "h1": h1,
                        "z1": z1,
                        "h2": h2,
                        "z2": z2,
                        "expansion_region": region,
                        "radial_annulus": annulus,
                        "radial_distance_m": abs(
                            center_h_shifted
                            - float(
                                np.interp(
                                    center_time_shifted,
                                    well["TIME"],
                                    well[horizontal],
                                )
                            )
                        ),
                        "seismic_similarity": float(
                            similarity[time_index, h_index]
                        ),
                        "template_projection": projection,
                        "template_center_time": float(
                            template["center_time"]
                        ),
                    }
                )
                group_summary[region][annulus]["generated"] += 1
    result = pd.DataFrame(rows)
    if len(result) != target_count:
        raise RuntimeError(
            f"{projection} generated {len(result)} lines, expected {target_count}"
        )
    return result, {
        "generated_line_count": int(len(result)),
        "time_groups": group_summary,
        "radial_counts": {
            str(key): int(value)
            for key, value in result.groupby("radial_annulus")
            .size()
            .items()
        },
        "time_group_counts": {
            str(key): int(value)
            for key, value in result.groupby("expansion_region")
            .size()
            .items()
        },
        "seismic_similarity": {
            "min": float(result["seismic_similarity"].min()),
            "median": float(result["seismic_similarity"].median()),
            "max": float(result["seismic_similarity"].max()),
        },
    }


def main() -> int:
    args = parser().parse_args()
    base = pd.read_csv(
        args.base_intersections,
        encoding="utf-8-sig",
        low_memory=False,
    )
    templates = pd.read_csv(
        args.local_template_intersections,
        encoding="utf-8-sig",
        low_memory=False,
    )
    if "KeepForDisplay" in templates.columns:
        templates = templates[
            pd.to_numeric(
                templates["KeepForDisplay"],
                errors="coerce",
            ).fillna(0).astype(int).eq(1)
        ].copy()
    if "center_time" not in templates.columns:
        templates["center_time"] = 0.5 * (
            pd.to_numeric(templates["z1"], errors="coerce")
            + pd.to_numeric(templates["z2"], errors="coerce")
        )
    group = pd.read_csv(
        args.imaging_group_csv,
        usecols=["TIME", "GT_POINT_FLAG"],
        low_memory=False,
    )
    fracture_times = pd.to_numeric(
        group.loc[
            pd.to_numeric(
                group["GT_POINT_FLAG"],
                errors="coerce",
            )
            .fillna(0)
            .astype(int)
            .eq(1),
            "TIME",
        ],
        errors="coerce",
    ).dropna().to_numpy(dtype=np.float64)
    if fracture_times.size == 0:
        raise RuntimeError("no imaging fracture times available")
    first_event = float(fracture_times.min())
    last_event = float(fracture_times.max())
    well = load_well(args.well_csv)
    sections = load_sections(args.section_cache)
    retained, removed = remove_existing_small_zone(
        base,
        well,
        first_event=first_event,
        last_event=last_event,
        influence_radius_m=float(args.influence_radius_m),
        decay_ms=float(args.time_decay_ms),
    )
    generated: list[pd.DataFrame] = []
    projection_summary: dict[str, Any] = {}
    for projection in ("XZ", "YZ"):
        projection_templates = templates[
            templates["projection"].astype(str).eq(projection)
        ].copy()
        if projection_templates.empty:
            raise RuntimeError(
                f"no 200 m templates available for {projection}"
            )
        frame, summary = build_projection_lines(
            projection,
            projection_templates,
            sections[projection],
            well,
            fracture_times,
            target_count=int(args.target_lines_per_projection),
            influence_radius_m=float(args.influence_radius_m),
            decay_ms=float(args.time_decay_ms),
            density_sigma_ms=float(args.density_sigma_ms),
            orientation_jitter_deg=float(args.orientation_jitter_deg),
            first_event=first_event,
            last_event=last_event,
        )
        generated.append(frame)
        projection_summary[projection] = {
            **summary,
            "removed_previous_small_lines": int(removed[projection]),
        }
    output = pd.concat(
        [retained, pd.concat(generated, ignore_index=True)],
        ignore_index=True,
        sort=False,
    )
    output_path = args.output_intersections.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False, encoding="utf-8-sig")
    scale_counts = {
        str(key): int(value)
        for key, value in output["scale"].value_counts().items()
    }
    projection_counts = {
        str(key): int(value)
        for key, value in output["projection"].value_counts().items()
    }
    summary = {
        "status": "pass",
        "base_intersections": str(args.base_intersections.resolve()),
        "local_template_intersections": str(
            args.local_template_intersections.resolve()
        ),
        "output_intersections": str(output_path),
        "imaging_time_range_ms": [first_event, last_event],
        "influence_radius_m": float(args.influence_radius_m),
        "time_decay_ms": float(args.time_decay_ms),
        "target_lines_per_projection": int(
            args.target_lines_per_projection
        ),
        "removed_small_lines": removed,
        "output_line_count": int(len(output)),
        "projection_counts": projection_counts,
        "scale_counts": scale_counts,
        "projections": projection_summary,
    }
    write_json(args.output_summary.resolve(), summary)
    print(
        f"[expand-10km] status=pass lines={len(output)} "
        f"XZ={projection_counts.get('XZ', 0)} "
        f"YZ={projection_counts.get('YZ', 0)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
