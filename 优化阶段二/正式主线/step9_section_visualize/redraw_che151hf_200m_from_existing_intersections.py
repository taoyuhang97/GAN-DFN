#!/usr/bin/env python3
"""Redraw the Che151HF 200 m sections from persisted intersection lines."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter

matplotlib.use("Agg")
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
FORMAL_ROOT = SCRIPT_DIR.parent
REPO_ROOT = FORMAL_ROOT.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import build_cheye1_dfn_multibackground_sections as mb
import build_cheye1_imaging_dfn_split_sections as split
from build_well_attribute_section_visualization import AttributeSection
from build_well_seismic_amplitude_sections import plot_wiggle_variable_area
from well_curved_section_common import (
    prepare_geometry,
    read_json,
    sample_volume_sections,
    save_section_pair_npz,
    write_json,
)

_decay_spec = importlib.util.spec_from_file_location(
    "step8_density_decay",
    REPO_ROOT / "common" / "step8_well_match_density.py",
)
if _decay_spec is None or _decay_spec.loader is None:
    raise ImportError("cannot load Step8 density-decay helper")
density_decay = importlib.util.module_from_spec(_decay_spec)
_decay_spec.loader.exec_module(density_decay)

_compare_spec = importlib.util.spec_from_file_location(
    "sand_step9_compare_redraw",
    REPO_ROOT / "common" / "step9_imaging_200m_compare.py",
)
if _compare_spec is None or _compare_spec.loader is None:
    raise ImportError("cannot load 200 m comparison helper")
shared_compare = importlib.util.module_from_spec(_compare_spec)
_compare_spec.loader.exec_module(shared_compare)


DEFAULT_CONFIG = (
    FORMAL_ROOT
    / "step9_section_visualize/configs/formal_mine_multiscale_flow_v1.json"
)
DEFAULT_INPUT_DIR = (
    FORMAL_ROOT
    / "output/step9_section_presentation/mine_v1"
    / "che151hf_200m_small10x_medium_unlimited_v1"
)
DEFAULT_OUTPUT_DIR = (
    FORMAL_ROOT
    / "output/step9_section_presentation/mine_v1"
    / "che151hf_200m_continuous_decay_existing_lines_v1"
)
CHE151HF_FULL_IMAGING_MD_MIN_M = 3654.3493652344
CHE151HF_FULL_IMAGING_MD_MAX_M = 4935.8818359375
DEFAULT_FULL_IMAGING_TIME_PADDING_MS = 5.0
DEFAULT_SEISMIC_SYMMETRIC_LIMIT = 6297.28167968749


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Redraw Che151HF 200 m sections from existing intersections"
    )
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument(
        "--radial-redistribution",
        choices=("none", "area_balanced", "full_extent_decay"),
        default="none",
    )
    p.add_argument(
        "--target-density-lines-per-projection",
        type=int,
        default=450,
    )
    p.add_argument(
        "--reuse-existing-intersections",
        action="store_true",
        help="Reuse the persisted continuous-decay intersections without another decay pass.",
    )
    p.add_argument(
        "--full-imaging-log",
        action="store_true",
        help="Display and draw the complete Che151HF imaging interval.",
    )
    p.add_argument(
        "--imaging-md-min-m",
        type=float,
        default=CHE151HF_FULL_IMAGING_MD_MIN_M,
    )
    p.add_argument(
        "--imaging-md-max-m",
        type=float,
        default=CHE151HF_FULL_IMAGING_MD_MAX_M,
    )
    p.add_argument(
        "--full-imaging-time-padding-ms",
        type=float,
        default=DEFAULT_FULL_IMAGING_TIME_PADDING_MS,
    )
    p.add_argument(
        "--seismic-symmetric-limit",
        type=float,
        default=None,
    )
    p.add_argument(
        "--rebalance-synthetic-lines",
        action="store_true",
        help=(
            "Rebuild only supplementary intersections from the observed "
            "imaging density, seismic waveform similarity and imaging "
            "fracture orientations."
        ),
    )
    p.add_argument(
        "--imaging-density-sigma-ms",
        type=float,
        default=6.0,
    )
    p.add_argument(
        "--synthetic-density-floor",
        type=float,
        default=0.04,
    )
    p.add_argument(
        "--orientation-time-scale-ms",
        type=float,
        default=25.0,
    )
    p.add_argument(
        "--orientation-azimuth-jitter-deg",
        type=float,
        default=4.0,
    )
    p.add_argument(
        "--orientation-dip-jitter-deg",
        type=float,
        default=2.5,
    )
    p.add_argument(
        "--upper-no-fracture-retention",
        type=float,
        default=0.70,
    )
    p.add_argument(
        "--no-fracture-well-clearance-m",
        type=float,
        default=6.0,
    )
    p.add_argument(
        "--low-dip-threshold-deg",
        type=float,
        default=60.0,
    )
    p.add_argument(
        "--development-belt-along-std-m",
        type=float,
        default=18.0,
    )
    p.add_argument(
        "--development-belt-normal-std-m",
        type=float,
        default=9.0,
    )
    return p


def stable_unit(key: str) -> float:
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(0xFFFFFFFFFFFF)


def load_section_data(path: Path) -> dict[str, AttributeSection]:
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


def interpolate_with_linear_extension(
    query: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """Interpolate inside the measured range and linearly extend both ends."""

    query = np.asarray(query, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    keep = np.concatenate(
        [[True], np.diff(x) > np.finfo(np.float64).eps]
    )
    x = x[keep]
    y = y[keep]
    if len(x) < 2:
        raise ValueError("well trajectory needs at least two finite MD positions")

    result = np.interp(query, x, y)
    low = query < x[0]
    high = query > x[-1]
    if low.any():
        result[low] = y[0] + (query[low] - x[0]) * (y[1] - y[0]) / (
            x[1] - x[0]
        )
    if high.any():
        result[high] = y[-1] + (query[high] - x[-1]) * (
            y[-1] - y[-2]
        ) / (x[-1] - x[-2])
    return result


def build_full_imaging_track(
    track: pd.DataFrame,
    md_min_m: float,
    md_max_m: float,
    *,
    sample_interval_m: float = 0.25,
) -> pd.DataFrame:
    """Build a continuous imaging track over the original image-log MD interval."""

    required = {"DEPT", "X", "Y", "TIME"}
    missing = sorted(required - set(track.columns))
    if missing:
        raise ValueError(
            f"imaging track missing columns for MD extension: {missing}"
        )
    if md_max_m <= md_min_m:
        raise ValueError("imaging MD maximum must be greater than minimum")

    well = track.copy()
    for column in required:
        well[column] = pd.to_numeric(well[column], errors="coerce")
    well = (
        well.dropna(subset=list(required))
        .sort_values("DEPT")
        .reset_index(drop=True)
    )
    if len(well) < 2:
        raise ValueError("well trajectory has too few finite MD samples")

    md = np.arange(
        float(md_min_m),
        float(md_max_m) + 0.5 * float(sample_interval_m),
        float(sample_interval_m),
        dtype=np.float64,
    )
    if md.size == 0 or not np.isclose(
        md[-1], md_max_m, atol=1.0e-8, rtol=0.0
    ):
        md = np.append(md, float(md_max_m))
    output = pd.DataFrame({"DEPT": md})
    output["TIME"] = interpolate_with_linear_extension(
        md, well["DEPT"], well["TIME"]
    )
    output["X"] = interpolate_with_linear_extension(
        md, well["DEPT"], well["X"]
    )
    output["Y"] = interpolate_with_linear_extension(
        md, well["DEPT"], well["Y"]
    )
    output["WellName"] = (
        str(track["WellName"].dropna().iloc[0])
        if "WellName" in track.columns and track["WellName"].notna().any()
        else "车151HF"
    )
    output["Step3GroupCSV"] = (
        str(track["Step3GroupCSV"].dropna().iloc[0])
        if "Step3GroupCSV" in track.columns
        and track["Step3GroupCSV"].notna().any()
        else "CHE151HF_Full_Image"
    )
    return output[
        ["WellName", "X", "Y", "TIME", "DEPT", "Step3GroupCSV"]
    ]


def cache_covers_time_range(
    sections: dict[str, AttributeSection],
    time_min: float,
    time_max: float,
) -> bool:
    return {"XZ", "YZ"}.issubset(sections) and all(
        section.time.size >= 2
        and float(section.time.min()) <= float(time_min) + 1.0e-6
        and float(section.time.max()) >= float(time_max) - 1.0e-6
        for section in sections.values()
    )


def apply_continuous_decay(
    frame: pd.DataFrame,
    well_df: pd.DataFrame,
    imaging_rows: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    spec = dict(
        config.get("seismic_guided_densification", {}).get(
            "continuous_influence_decay",
            {},
        )
    )
    radial_scale = max(float(spec.get("radial_scale_m", 180.0)), 1.0)
    radial_power = max(float(spec.get("radial_power", 1.6)), 1.0e-9)
    time_scale = max(float(spec.get("time_scale_ms", 20.0)), 1.0)
    time_power = max(float(spec.get("time_power", 1.5)), 1.0e-9)
    minimum_weight = float(spec.get("minimum_weight", 0.02))
    track = (
        well_df[["X", "Y", "TIME"]]
        .apply(pd.to_numeric, errors="coerce")
        .dropna()
        .sort_values("TIME")
        .drop_duplicates("TIME")
    )
    imaging = imaging_rows.copy()
    for column in ("z1", "z2"):
        imaging[column] = pd.to_numeric(imaging[column], errors="coerce")
    imaging["center_time"] = 0.5 * (imaging["z1"] + imaging["z2"])

    work = frame.copy()
    weights: list[float] = []
    distances: list[float] = []
    time_offsets: list[float] = []
    keep: list[int] = []
    for row in work.itertuples(index=False):
        projection = str(row.projection)
        center_time = 0.5 * (float(row.z1) + float(row.z2))
        center_h = 0.5 * (float(row.h1) + float(row.h2))
        well_h = float(
            np.interp(
                center_time,
                track["TIME"].to_numpy(dtype=float),
                track["X" if projection == "XZ" else "Y"].to_numpy(
                    dtype=float
                ),
            )
        )
        distance = abs(center_h - well_h)
        projection_times = imaging.loc[
            imaging["projection"].astype(str).eq(projection),
            "center_time",
        ].to_numpy(dtype=float)
        time_offset = (
            float(np.min(np.abs(projection_times - center_time)))
            if len(projection_times)
            else 0.0
        )
        weight = density_decay.continuous_influence_weight(
            distance,
            time_offset,
            radial_scale_m=radial_scale,
            radial_power=radial_power,
            time_scale_ms=time_scale,
            time_power=time_power,
            minimum_weight=minimum_weight,
        )
        category = str(row.category)
        if category in {"imaging_match", "imaging_truth"}:
            selected = 1
        elif category == "base_prediction":
            selected = 1
        else:
            selected = int(
                stable_unit(
                    f"{row.patch_id}|{projection}|{category}"
                )
                < weight
            )
        weights.append(weight)
        distances.append(distance)
        time_offsets.append(time_offset)
        keep.append(selected)

    work["ContinuousInfluenceWeight"] = weights
    work["DistanceToWellM"] = distances
    work["TimeOffsetToImagingMs"] = time_offsets
    work["KeepForDisplay"] = keep
    summary = {
        "input_line_count": int(len(frame)),
        "kept_line_count": int(work["KeepForDisplay"].sum()),
        "removed_line_count": int((1 - work["KeepForDisplay"]).sum()),
        "input_category_counts": {
            str(key): int(value)
            for key, value in frame["category"].value_counts().items()
        },
        "kept_category_counts": {
            str(key): int(value)
            for key, value in work.loc[
                work["KeepForDisplay"].eq(1), "category"
            ].value_counts().items()
        },
        "continuous_influence_decay": {
            "radial_scale_m": radial_scale,
            "radial_power": radial_power,
            "time_scale_ms": time_scale,
            "time_power": time_power,
            "minimum_weight": minimum_weight,
        },
    }
    return work, summary


def redistribute_density_lines(
    frame: pd.DataFrame,
    well_df: pd.DataFrame,
    sections: dict[str, AttributeSection],
    *,
    inner_radius_m: float = 10.0,
    outer_radius_m: float = 195.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Move only existing density-compensation centers to equal-area radii."""

    work = frame.copy()
    for column in (
        "RadialRedistributionTargetM",
        "RadialCenterShiftM",
    ):
        work[column] = np.nan
    work["RadialRedistributionApplied"] = 0
    track = (
        well_df[["X", "Y", "TIME"]]
        .apply(pd.to_numeric, errors="coerce")
        .dropna()
        .sort_values("TIME")
        .drop_duplicates("TIME")
    )
    summaries: dict[str, Any] = {}
    for projection in ("XZ", "YZ"):
        horizontal = "X" if projection == "XZ" else "Y"
        target_indices = work.index[
            work["projection"].astype(str).eq(projection)
            & work["category"].astype(str).eq("density_compensation")
            & work["KeepForDisplay"].eq(1)
        ].tolist()
        if not target_indices:
            summaries[projection] = {
                "line_count": 0,
                "inner_radius_m": inner_radius_m,
                "outer_radius_m": outer_radius_m,
            }
            continue
        target_indices = sorted(
            target_indices,
            key=lambda index: (
                float(work.at[index, "TimeOffsetToImagingMs"]),
                str(work.at[index, "patch_id"]),
            ),
        )
        section_h = np.asarray(sections[projection].h, dtype=float)
        axis_min = float(section_h[0])
        axis_max = float(section_h[-1])
        for rank, index in enumerate(target_indices):
            center_time = 0.5 * (
                float(work.at[index, "z1"])
                + float(work.at[index, "z2"])
            )
            center_h = 0.5 * (
                float(work.at[index, "h1"])
                + float(work.at[index, "h2"])
            )
            well_h = float(
                np.interp(
                    center_time,
                    track["TIME"].to_numpy(dtype=float),
                    track[horizontal].to_numpy(dtype=float),
                )
            )
            quantile = (float(rank) + 0.5) / float(len(target_indices))
            target_radius = float(
                np.sqrt(
                    inner_radius_m**2
                    + quantile
                    * (outer_radius_m**2 - inner_radius_m**2)
                )
            )
            side = 1.0 if center_h >= well_h else -1.0
            target_center_h = well_h + side * target_radius
            target_center_h = float(
                np.clip(target_center_h, axis_min, axis_max)
            )
            shift = target_center_h - center_h
            work.at[index, "h1"] = float(work.at[index, "h1"]) + shift
            work.at[index, "h2"] = float(work.at[index, "h2"]) + shift
            work.at[index, "DistanceToWellM"] = abs(
                target_center_h - well_h
            )
            work.at[index, "RadialRedistributionTargetM"] = target_radius
            work.at[index, "RadialCenterShiftM"] = shift
            work.at[index, "RadialRedistributionApplied"] = 1
        moved = work.loc[target_indices]
        summaries[projection] = {
            "line_count": int(len(target_indices)),
            "inner_radius_m": float(inner_radius_m),
            "outer_radius_m": float(outer_radius_m),
            "distance_stats": {
                "min": float(moved["DistanceToWellM"].min()),
                "median": float(moved["DistanceToWellM"].median()),
                "max": float(moved["DistanceToWellM"].max()),
            },
            "shift_stats": {
                "min": float(moved["RadialCenterShiftM"].min()),
                "median": float(moved["RadialCenterShiftM"].median()),
                "max": float(moved["RadialCenterShiftM"].max()),
            },
        }
    return work, summaries


def synthesize_full_extent_density_lines(
    frame: pd.DataFrame,
    imaging_rows: pd.DataFrame,
    well_df: pd.DataFrame,
    sections: dict[str, AttributeSection],
    fracture_df: pd.DataFrame,
    config: dict[str, Any],
    *,
    target_lines_per_projection: int = 450,
    horizontal_band_count: int = 8,
    time_band_count: int = 8,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Resample existing density-line templates across the complete 200 m view."""

    spec = dict(
        config.get("seismic_guided_densification", {}).get(
            "continuous_influence_decay",
            {},
        )
    )
    radial_scale = max(float(spec.get("radial_scale_m", 180.0)), 1.0)
    radial_power = max(float(spec.get("radial_power", 1.6)), 1.0e-9)
    time_scale = max(float(spec.get("time_scale_ms", 20.0)), 1.0)
    time_power = max(float(spec.get("time_power", 1.5)), 1.0e-9)
    floor_weight = float(
        spec.get("coverage_floor_weight", 0.08)
    )
    track = (
        well_df[["X", "Y", "TIME"]]
        .apply(pd.to_numeric, errors="coerce")
        .dropna()
        .sort_values("TIME")
        .drop_duplicates("TIME")
    )
    imaging = imaging_rows.copy()
    imaging["center_time"] = 0.5 * (
        pd.to_numeric(imaging["z1"], errors="coerce")
        + pd.to_numeric(imaging["z2"], errors="coerce")
    )
    preserved = frame[
        ~frame["category"].astype(str).eq("density_compensation")
    ].copy()
    templates_all = frame[
        frame["category"].astype(str).eq("density_compensation")
        & frame["KeepForDisplay"].eq(1)
    ].copy()
    orientation_points = fracture_df.copy()
    for column in ("TIME", "Frac_Azimuth", "Frac_Dip"):
        orientation_points[column] = pd.to_numeric(
            orientation_points[column],
            errors="coerce",
        )
    orientation_points = orientation_points.dropna(
        subset=["TIME", "Frac_Azimuth", "Frac_Dip"]
    ).sort_values("TIME").reset_index(drop=True)
    generated: list[pd.DataFrame] = []
    summaries: dict[str, Any] = {}
    for projection in ("XZ", "YZ"):
        horizontal = "X" if projection == "XZ" else "Y"
        templates = templates_all[
            templates_all["projection"].astype(str).eq(projection)
        ].copy()
        if templates.empty:
            summaries[projection] = {
                "status": "no_existing_density_templates",
                "generated_line_count": 0,
            }
            continue
        h_values = np.asarray(sections[projection].h, dtype=float)
        time_values = np.asarray(sections[projection].time, dtype=float)
        h_grid = np.linspace(
            float(h_values[0]),
            float(h_values[-1]),
            80,
        )
        time_grid = np.arange(
            float(time_values[0]),
            float(time_values[-1]) + 1.0e-9,
            2.0,
        )
        hh, tt = np.meshgrid(h_grid, time_grid, indexing="ij")
        candidate_h = hh.ravel()
        candidate_t = tt.ravel()
        well_h = np.interp(
            candidate_t,
            track["TIME"].to_numpy(dtype=float),
            track[horizontal].to_numpy(dtype=float),
        )
        distance = np.abs(candidate_h - well_h)
        projection_times = imaging.loc[
            imaging["projection"].astype(str).eq(projection),
            "center_time",
        ].to_numpy(dtype=float)
        if len(projection_times):
            insertion = np.searchsorted(
                np.sort(projection_times),
                candidate_t,
            )
            sorted_times = np.sort(projection_times)
            left = np.clip(insertion - 1, 0, len(sorted_times) - 1)
            right = np.clip(insertion, 0, len(sorted_times) - 1)
            time_offset = np.minimum(
                np.abs(candidate_t - sorted_times[left]),
                np.abs(candidate_t - sorted_times[right]),
            )
        else:
            time_offset = np.zeros_like(candidate_t)
        base_weight = np.asarray(
            [
                density_decay.continuous_influence_weight(
                    float(distance_value),
                    float(time_value),
                    radial_scale_m=radial_scale,
                    radial_power=radial_power,
                    time_scale_ms=time_scale,
                    time_power=time_power,
                    minimum_weight=0.0,
                )
                for distance_value, time_value in zip(
                    distance,
                    time_offset,
                )
            ],
            dtype=float,
        )
        influence = floor_weight + (1.0 - floor_weight) * base_weight
        candidates = pd.DataFrame(
            {
                "h": candidate_h,
                "time": candidate_t,
                "distance": distance,
                "time_offset": time_offset,
                "influence": influence,
            }
        )
        candidates["h_band"] = np.clip(
            np.floor(
                (candidates["h"] - h_values[0])
                / max(h_values[-1] - h_values[0], 1.0e-9)
                * horizontal_band_count
            ).astype(int),
            0,
            horizontal_band_count - 1,
        )
        candidates["time_band"] = np.clip(
            np.floor(
                (candidates["time"] - time_values[0])
                / max(time_values[-1] - time_values[0], 1.0e-9)
                * time_band_count
            ).astype(int),
            0,
            time_band_count - 1,
        )
        candidates["jitter"] = [
            stable_unit(
                f"{projection}|{h:.6f}|{time_value:.6f}"
            )
            for h, time_value in zip(
                candidates["h"],
                candidates["time"],
            )
        ]
        candidates["score"] = candidates["influence"] * (
            0.65 + 0.35 * candidates["jitter"]
        )
        cells = list(
            candidates.groupby(["h_band", "time_band"], sort=True)
        )
        allocation = {key: 1 for key, _ in cells}
        remaining = max(target_lines_per_projection - len(cells), 0)
        cell_weight = {
            key: max(float(group["influence"].sum()), 1.0e-9)
            for key, group in cells
        }
        weight_total = sum(cell_weight.values())
        raw_extra = {
            key: remaining * weight / weight_total
            for key, weight in cell_weight.items()
        }
        extras_floor = {
            key: int(np.floor(value))
            for key, value in raw_extra.items()
        }
        assigned = sum(extras_floor.values())
        for key in sorted(
            raw_extra,
            key=lambda item: raw_extra[item] - extras_floor[item],
            reverse=True,
        )[: remaining - assigned]:
            extras_floor[key] += 1
        for key, extra in extras_floor.items():
            allocation[key] += int(extra)

        template_h = 0.5 * (
            pd.to_numeric(templates["h1"], errors="coerce").to_numpy(dtype=float)
            + pd.to_numeric(templates["h2"], errors="coerce").to_numpy(dtype=float)
        )
        template_t = 0.5 * (
            pd.to_numeric(templates["z1"], errors="coerce").to_numpy(dtype=float)
            + pd.to_numeric(templates["z2"], errors="coerce").to_numpy(dtype=float)
        )
        template_tree = cKDTree(
            np.column_stack([template_h / 50.0, template_t / 5.0])
        )
        rows: list[dict[str, Any]] = []
        for (h_band, time_band), group in cells:
            count = int(allocation[(h_band, time_band)])
            h_low = float(h_values[0]) + (
                float(h_values[-1] - h_values[0])
                * h_band
                / horizontal_band_count
            )
            h_high = float(h_values[0]) + (
                float(h_values[-1] - h_values[0])
                * (h_band + 1)
                / horizontal_band_count
            )
            time_low = float(time_values[0]) + (
                float(time_values[-1] - time_values[0])
                * time_band
                / time_band_count
            )
            time_high = float(time_values[0]) + (
                float(time_values[-1] - time_values[0])
                * (time_band + 1)
                / time_band_count
            )
            selected_rows: list[dict[str, float]] = []
            for sample_index in range(count):
                cell_key = f"{projection}|{h_band}|{time_band}|{sample_index}"
                h_fraction = (float(sample_index) + 0.5) / float(count)
                h_fraction += (
                    stable_unit(cell_key + "|h") - 0.5
                ) * 0.20 / float(count)
                h_fraction = float(np.clip(h_fraction, 0.02, 0.98))
                time_fraction = (
                    float(sample_index) * 0.6180339887498949
                    + stable_unit(cell_key + "|time")
                ) % 1.0
                time_fraction = float(
                    np.clip(time_fraction, 0.02, 0.98)
                )
                candidate_h_value = h_low + h_fraction * (
                    h_high - h_low
                )
                candidate_time_value = time_low + time_fraction * (
                    time_high - time_low
                )
                well_h_value = float(
                    np.interp(
                        candidate_time_value,
                        track["TIME"].to_numpy(dtype=float),
                        track[horizontal].to_numpy(dtype=float),
                    )
                )
                distance_value = abs(
                    candidate_h_value - well_h_value
                )
                if len(projection_times):
                    time_offset_value = float(
                        np.min(
                            np.abs(
                                projection_times - candidate_time_value
                            )
                        )
                    )
                else:
                    time_offset_value = 0.0
                raw_weight = (
                    density_decay.continuous_influence_weight(
                        distance_value,
                        time_offset_value,
                        radial_scale_m=radial_scale,
                        radial_power=radial_power,
                        time_scale_ms=time_scale,
                        time_power=time_power,
                        minimum_weight=0.0,
                    )
                )
                influence_value = (
                    floor_weight
                    + (1.0 - floor_weight) * raw_weight
                )
                selected_rows.append(
                    {
                        "h": float(candidate_h_value),
                        "time": float(candidate_time_value),
                        "distance": float(distance_value),
                        "time_offset": float(time_offset_value),
                        "influence": float(influence_value),
                    }
                )
            selected = pd.DataFrame(selected_rows)
            for sample_index, sample in enumerate(
                selected.itertuples(index=False)
            ):
                _, template_position = template_tree.query(
                    np.asarray(
                        [float(sample.h) / 50.0, float(sample.time) / 5.0]
                    ),
                    k=1,
                )
                template = templates.iloc[int(template_position)]
                center_h = float(
                    0.5 * (float(template.h1) + float(template.h2))
                )
                center_t = float(
                    0.5 * (float(template.z1) + float(template.z2))
                )
                half_dh = 0.5 * (
                    float(template.h2) - float(template.h1)
                )
                half_dz = 0.5 * (
                    float(template.z2) - float(template.z1)
                )
                row = template.to_dict()
                orientation_source = "template_intersection"
                imaging_reference_time = np.nan
                imaging_reference_azimuth = np.nan
                imaging_reference_dip = np.nan
                if len(orientation_points):
                    local_orientation = orientation_points.copy()
                    local_orientation["_time_distance"] = (
                        local_orientation["TIME"]
                        .sub(float(sample.time))
                        .abs()
                    )
                    local_orientation = local_orientation.nsmallest(
                        min(12, len(local_orientation)),
                        "_time_distance",
                    ).reset_index(drop=True)
                    orientation_index = int(
                        np.floor(
                            stable_unit(
                                f"{projection}|{h_band}|{time_band}|"
                                f"{sample_index}|orientation"
                            )
                            * len(local_orientation)
                        )
                    )
                    orientation_index = min(
                        orientation_index,
                        len(local_orientation) - 1,
                    )
                    orientation_row = local_orientation.iloc[
                        orientation_index
                    ]
                    imaging_reference_time = float(
                        orientation_row["TIME"]
                    )
                    azimuth = float(
                        orientation_row["Frac_Azimuth"]
                    ) + (
                        stable_unit(
                            f"{projection}|{h_band}|{time_band}|"
                            f"{sample_index}|azimuth"
                        )
                        - 0.5
                    ) * 10.0
                    dip = float(orientation_row["Frac_Dip"]) + (
                        stable_unit(
                            f"{projection}|{h_band}|{time_band}|"
                            f"{sample_index}|dip"
                        )
                        - 0.5
                    ) * 10.0
                    dip = float(np.clip(dip, 1.0, 89.0))
                    trace = split.orientation.trace_on_section(
                        azimuth % 360.0,
                        dip,
                        projection,
                    )
                    if trace is not None:
                        line_length = float(
                            np.hypot(
                                float(template.h2) - float(template.h1),
                                2.0
                                * (
                                    float(template.z2)
                                    - float(template.z1)
                                ),
                            )
                        )
                        dh, dt = trace
                        half_dh = 0.5 * line_length * float(dh)
                        half_dz = 0.5 * line_length * float(dt)
                        orientation_source = (
                            "nearest_original_imaging_fractures"
                        )
                        imaging_reference_azimuth = float(
                            azimuth % 360.0
                        )
                        imaging_reference_dip = float(dip)
                row.update(
                    {
                        "patch_id": (
                            f"display_decay_{projection.lower()}_"
                            f"{h_band:02d}_{time_band:02d}_"
                            f"{sample_index:04d}"
                        ),
                        "h1": float(sample.h) - half_dh,
                        "h2": float(sample.h) + half_dh,
                        "z1": float(sample.time) - half_dz,
                        "z2": float(sample.time) + half_dz,
                        "scale": "small",
                        "category": "display_decay_density",
                        "KeepForDisplay": 1,
                        "ContinuousInfluenceWeight": float(
                            sample.influence
                        ),
                        "DistanceToWellM": float(sample.distance),
                        "TimeOffsetToImagingMs": float(
                            sample.time_offset
                        ),
                        "DisplaySyntheticCoverage": 1,
                        "TemplateCenterH": center_h,
                        "TemplateCenterTime": center_t,
                        "RadialRedistributionTargetM": float(
                            sample.distance
                        ),
                        "OrientationSource": orientation_source,
                        "ImagingReferenceTime": imaging_reference_time,
                        "ImagingReferenceAzimuthDeg": (
                            imaging_reference_azimuth
                        ),
                        "ImagingReferenceDipDeg": imaging_reference_dip,
                    }
                )
                actual_dh = float(row["h2"]) - float(row["h1"])
                actual_dz = float(row["z2"]) - float(row["z1"])
                actual_vertical_m = abs(actual_dz) * 2.0
                row["line_length_m"] = float(
                    np.hypot(actual_dh, actual_vertical_m)
                )
                row["apparent_dip_deg"] = float(
                    np.degrees(
                        np.arctan2(
                            actual_vertical_m,
                            max(abs(actual_dh), 1.0e-12),
                        )
                    )
                )
                row["line_angle_deg"] = float(
                    np.degrees(np.arctan2(actual_dz, actual_dh))
                    % 180.0
                )
                rows.append(row)
        generated_frame = pd.DataFrame(rows)
        generated.append(generated_frame)
        summaries[projection] = {
            "status": "pass",
            "target_line_count": target_lines_per_projection,
            "generated_line_count": int(len(generated_frame)),
            "source_template_count": int(len(templates)),
            "horizontal_band_count": int(horizontal_band_count),
            "time_band_count": int(time_band_count),
            "coverage_floor_weight": float(floor_weight),
        }
    generated_frame = (
        pd.concat(generated, ignore_index=True)
        if generated
        else frame.iloc[0:0].copy()
    )
    output = pd.concat(
        [preserved, generated_frame],
        ignore_index=True,
        sort=False,
    )
    return output, summaries


def stable_gaussian(key: str) -> float:
    """Deterministic standard-normal draw derived from a stable string key."""

    u1 = max(stable_unit(f"{key}|gaussian-u1"), np.finfo(float).tiny)
    u2 = stable_unit(f"{key}|gaussian-u2")
    return float(np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2))


def imaging_density_profile(
    fracture_times: np.ndarray,
    section_times: np.ndarray,
    *,
    sigma_ms: float,
    floor: float,
) -> np.ndarray:
    """Smooth imaging-fracture density over the local section time axis."""

    times = np.asarray(section_times, dtype=np.float64)
    events = np.asarray(fracture_times, dtype=np.float64)
    events = events[np.isfinite(events)]
    if events.size == 0:
        raise RuntimeError("no finite imaging fracture times for density profile")
    sigma = max(float(sigma_ms), 0.5)
    kernel = np.exp(
        -0.5
        * (
            (times[:, None] - events[None, :])
            / sigma
        )
        ** 2
    ).sum(axis=1)
    peak = float(kernel.max())
    if not np.isfinite(peak) or peak <= 0.0:
        normalized = np.zeros_like(times)
    else:
        normalized = kernel / peak
    floor_value = float(np.clip(floor, 0.0, 1.0))
    return floor_value + (1.0 - floor_value) * normalized


def seismic_waveform_similarity(
    section: AttributeSection,
    well_df: pd.DataFrame,
    *,
    window_samples: int = 4,
) -> np.ndarray:
    """Map waveform similarity to the near-well reference at every section cell."""

    values = np.asarray(section.values, dtype=np.float64)
    times = np.asarray(section.time, dtype=np.float64)
    horizontal = "X" if section.projection == "XZ" else "Y"
    track = (
        well_df[["TIME", horizontal]]
        .apply(pd.to_numeric, errors="coerce")
        .dropna()
        .sort_values("TIME")
        .drop_duplicates("TIME")
    )
    if len(track) < 2:
        raise ValueError(
            f"{section.projection} trajectory has too few rows for seismic matching"
        )
    well_h = np.interp(
        times,
        track["TIME"].to_numpy(dtype=np.float64),
        track[horizontal].to_numpy(dtype=np.float64),
    )
    well_indices = np.abs(
        np.asarray(section.h, dtype=np.float64)[None, :]
        - well_h[:, None]
    ).argmin(axis=1)
    half = max(int(window_samples), 1)
    similarity = np.full_like(values, 0.5, dtype=np.float64)
    for index, time_value in enumerate(times):
        rows = np.clip(
            np.arange(index - half, index + half + 1),
            0,
            len(times) - 1,
        )
        windows = np.nan_to_num(
            values[rows, :],
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).T
        windows = windows - windows.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(windows, axis=1)
        reference = windows[int(well_indices[index])].copy()
        reference_norm = float(np.linalg.norm(reference))
        if reference_norm <= 1.0e-12:
            corr = np.zeros(len(windows), dtype=np.float64)
        else:
            corr = (windows @ reference) / np.maximum(
                norms * reference_norm,
                1.0e-12,
            )
            corr = np.clip(corr, -1.0, 1.0)
        rms = np.sqrt(np.mean(windows**2, axis=1))
        reference_rms = float(np.sqrt(np.mean(reference**2)))
        amplitude_similarity = np.exp(
            -np.abs(
                np.log(
                    (rms + 1.0e-9)
                    / max(reference_rms + 1.0e-9, 1.0e-9)
                )
            )
        )
        similarity[index, :] = 0.5 * (
            np.maximum(corr, 0.0) + amplitude_similarity
        )
    return np.asarray(
        gaussian_filter(similarity, sigma=(1.5, 1.0), mode="nearest"),
        dtype=np.float64,
    )


def apparent_dip_on_projection(
    azimuth_deg: float,
    dip_deg: float,
    projection: str,
) -> float:
    trace = split.orientation.trace_on_section(
        float(azimuth_deg),
        float(dip_deg),
        projection,
    )
    if trace is None:
        return float("nan")
    dh, dt = trace
    return float(
        np.degrees(
            np.arctan2(
                abs(float(dt)) * 2.0,
                max(abs(float(dh)), 1.0e-12),
            )
        )
    )


def segment_intersects_well_track(
    h1: float,
    z1: float,
    h2: float,
    z2: float,
    well_df: pd.DataFrame,
    horizontal: str,
    *,
    clearance_m: float = 6.0,
) -> bool:
    """Check whether a section segment enters a clearance corridor around the well."""

    track = (
        well_df[["TIME", horizontal]]
        .apply(pd.to_numeric, errors="coerce")
        .dropna()
        .sort_values("TIME")
    )
    low = min(float(z1), float(z2))
    high = max(float(z1), float(z2))
    local = track[track["TIME"].between(low, high)]
    if local.empty:
        return False
    if abs(float(z2) - float(z1)) <= 1.0e-12:
        line_h = np.full(len(local), 0.5 * (float(h1) + float(h2)))
    else:
        fraction = (
            local["TIME"].to_numpy(dtype=np.float64) - float(z1)
        ) / (float(z2) - float(z1))
        line_h = float(h1) + fraction * (float(h2) - float(h1))
    return bool(
        np.any(
            np.abs(line_h - local[horizontal].to_numpy(dtype=np.float64))
            <= max(float(clearance_m), 0.0)
        )
    )


def offset_low_dip_development_belt(
    center_h: float,
    center_time: float,
    trace: tuple[float, float],
    *,
    key: str,
    along_std_m: float,
    normal_std_m: float,
) -> tuple[float, float, float, float]:
    """Move a low-dip centre off-line into a local development belt."""

    dh, dt = trace
    physical_h = float(dh)
    physical_t = float(dt) * 2.0
    norm = float(np.hypot(physical_h, physical_t))
    if norm <= 1.0e-12:
        return center_h, center_time, 0.0, 0.0
    tangent_h = physical_h / norm
    tangent_t = physical_t / norm
    normal_h = -tangent_t
    normal_t = tangent_h
    along_offset = stable_gaussian(f"{key}|belt-along") * float(
        along_std_m
    )
    normal_offset = stable_gaussian(f"{key}|belt-normal") * float(
        normal_std_m
    )
    shifted_h = (
        float(center_h)
        + along_offset * tangent_h
        + normal_offset * normal_h
    )
    shifted_time = (
        float(center_time)
        + along_offset * tangent_t / 2.0
        + normal_offset * normal_t / 2.0
    )
    return float(shifted_h), float(shifted_time), along_offset, normal_offset


def rebalance_synthetic_lines_from_imaging_and_seismic(
    frame: pd.DataFrame,
    sections: dict[str, AttributeSection],
    well_df: pd.DataFrame,
    fracture_df: pd.DataFrame,
    *,
    target_lines_per_projection: int,
    density_sigma_ms: float,
    density_floor: float,
    orientation_time_scale_ms: float,
    azimuth_jitter_deg: float,
    dip_jitter_deg: float,
    upper_no_fracture_retention: float,
    no_fracture_well_clearance_m: float,
    low_dip_threshold_deg: float,
    development_belt_along_std_m: float,
    development_belt_normal_std_m: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Rebuild supplementary intersections from observed well evidence.

    The 510 imaging-match intersections and the two base predictions remain
    unchanged. Only display-only density intersections are regenerated.
    """

    work = frame.copy()
    preserved = work[
        ~work["category"].astype(str).eq("display_decay_density")
    ].copy()
    templates_all = work[
        work["category"].astype(str).eq("display_decay_density")
        & work["KeepForDisplay"].eq(1)
    ].copy()
    orientation_points = fracture_df.copy()
    for column in ("TIME", "Frac_Azimuth", "Frac_Dip"):
        orientation_points[column] = pd.to_numeric(
            orientation_points[column],
            errors="coerce",
        )
    orientation_points = orientation_points.dropna(
        subset=["TIME", "Frac_Azimuth", "Frac_Dip"]
    ).sort_values("TIME").reset_index(drop=True)
    if orientation_points.empty:
        raise RuntimeError("no imaging fracture orientations available")

    generated: list[pd.DataFrame] = []
    summaries: dict[str, Any] = {}
    target = max(int(target_lines_per_projection), 1)
    for projection in ("XZ", "YZ"):
        horizontal = "X" if projection == "XZ" else "Y"
        section = sections[projection]
        templates = templates_all[
            templates_all["projection"].astype(str).eq(projection)
        ].copy()
        if templates.empty:
            raise RuntimeError(
                f"no supplementary templates available for {projection}"
            )
        first_event_time = float(orientation_points["TIME"].min())
        template_center_time = 0.5 * (
            pd.to_numeric(templates["z1"], errors="coerce")
            + pd.to_numeric(templates["z2"], errors="coerce")
        )
        previous_upper_count = int(
            (template_center_time < first_event_time).sum()
        )
        upper_quota = int(
            round(
                previous_upper_count
                * float(np.clip(upper_no_fracture_retention, 0.0, 1.0))
            )
        )
        upper_quota = min(max(upper_quota, 0), target)
        lower_quota = target - upper_quota

        density = imaging_density_profile(
            orientation_points["TIME"].to_numpy(dtype=np.float64),
            section.time,
            sigma_ms=density_sigma_ms,
            floor=density_floor,
        )
        similarity = seismic_waveform_similarity(section, well_df)
        h_values = np.asarray(section.h, dtype=np.float64)
        time_values = np.asarray(section.time, dtype=np.float64)
        hh, tt = np.meshgrid(h_values, time_values, indexing="xy")
        track = (
            well_df[["TIME", horizontal]]
            .apply(pd.to_numeric, errors="coerce")
            .dropna()
            .sort_values("TIME")
            .drop_duplicates("TIME")
        )
        well_h = np.interp(
            time_values,
            track["TIME"].to_numpy(dtype=np.float64),
            track[horizontal].to_numpy(dtype=np.float64),
        )
        radial_distance = np.abs(hh - well_h[:, None])
        max_radius = max(float(np.max(radial_distance)), 1.0)
        radial_weight = 0.20 + 0.80 * np.exp(
            -1.25 * (radial_distance / max_radius) ** 1.35
        )
        seismic_weight = 0.30 + 0.70 * np.clip(similarity, 0.0, 1.0)
        density_weight = density[:, None]
        candidate_noise = np.asarray(
            [
                stable_unit(
                    f"{projection}|rebalance|{time_value:.6f}|{h_value:.6f}"
                )
                for h_value, time_value in zip(
                    hh.reshape(-1),
                    tt.reshape(-1),
                )
            ],
            dtype=np.float64,
        ).reshape(hh.shape)
        candidate_score = (
            density_weight
            * radial_weight
            * seismic_weight
            * (0.70 + 0.60 * candidate_noise)
        )
        weights = np.maximum(candidate_score, 1.0e-12)
        draw_u = np.asarray(
            [
                max(
                    stable_unit(
                        f"{projection}|weighted-draw|{time_value:.6f}|"
                        f"{h_value:.6f}"
                    ),
                    1.0e-12,
                )
                for h_value, time_value in zip(
                    hh.reshape(-1),
                    tt.reshape(-1),
                )
            ],
            dtype=np.float64,
        )
        draw_keys = np.log(draw_u) / weights.reshape(-1)
        upper_candidates = np.flatnonzero(
            tt.reshape(-1) < first_event_time
        )
        lower_candidates = np.flatnonzero(
            tt.reshape(-1) >= first_event_time
        )

        def best_candidates(indices: np.ndarray, quota: int) -> np.ndarray:
            if quota <= 0 or indices.size == 0:
                return np.asarray([], dtype=np.int64)
            pool_size = min(
                indices.size,
                max(int(quota) * 5, int(quota) + 80),
            )
            selected = indices[
                np.argpartition(draw_keys[indices], -pool_size)[-pool_size:]
            ]
            return selected[np.argsort(draw_keys[selected])[::-1]]

        upper_order = best_candidates(upper_candidates, upper_quota)
        lower_order = best_candidates(lower_candidates, lower_quota)
        selected_flat = np.concatenate([upper_order, lower_order])

        template_t = 0.5 * (
            pd.to_numeric(templates["z1"], errors="coerce")
            + pd.to_numeric(templates["z2"], errors="coerce")
        ).to_numpy(dtype=np.float64)
        template_h = 0.5 * (
            pd.to_numeric(templates["h1"], errors="coerce")
            + pd.to_numeric(templates["h2"], errors="coerce")
        ).to_numpy(dtype=np.float64)
        template_length = pd.to_numeric(
            templates["line_length_m"],
            errors="coerce",
        ).fillna(
            np.hypot(
                pd.to_numeric(templates["h2"], errors="coerce")
                - pd.to_numeric(templates["h1"], errors="coerce"),
                2.0
                * (
                    pd.to_numeric(templates["z2"], errors="coerce")
                    - pd.to_numeric(templates["z1"], errors="coerce")
                ),
            )
        ).to_numpy(dtype=np.float64)
        template_tree = cKDTree(
            np.column_stack(
                [
                    template_h / max(np.ptp(h_values), 1.0),
                    template_t / max(float(density_sigma_ms), 1.0),
                ]
            )
        )

        valid_orientation_indices = np.arange(len(orientation_points))
        rows: list[dict[str, Any]] = []
        accepted = {"upper": 0, "lower": 0}
        quotas = {"upper": upper_quota, "lower": lower_quota}
        rejected_upper_well_crossings = 0
        belt_adjusted_low_dip_count = 0
        for flat_index in selected_flat:
            proposed_region = (
                "upper"
                if float(tt.reshape(-1)[int(flat_index)])
                < first_event_time
                else "lower"
            )
            if accepted[proposed_region] >= quotas[proposed_region]:
                continue
            time_index, h_index = np.unravel_index(
                int(flat_index),
                hh.shape,
            )
            sample_key = f"{projection}|{int(flat_index)}|{len(rows)}"
            center_time = float(time_values[time_index])
            center_h = float(h_values[h_index])
            trace_spacing = (
                float(np.median(np.diff(h_values)))
                if len(h_values) > 1
                else 1.0
            )
            center_h += (
                stable_unit(
                    f"{sample_key}|h-jitter"
                )
                - 0.5
            ) * 0.55 * abs(trace_spacing)
            center_time += (
                stable_unit(
                    f"{sample_key}|t-jitter"
                )
                - 0.5
            ) * 0.80
            center_h = float(np.clip(center_h, h_values[0], h_values[-1]))
            center_time = float(
                np.clip(center_time, time_values[0], time_values[-1])
            )

            _, template_index = template_tree.query(
                np.asarray(
                    [
                        center_h / max(np.ptp(h_values), 1.0),
                        center_time / max(float(density_sigma_ms), 1.0),
                    ]
                ),
                k=1,
            )
            template = templates.iloc[int(template_index)]
            line_length = float(template_length[int(template_index)])
            if not np.isfinite(line_length) or line_length <= 0.0:
                line_length = float(
                    np.nanmedian(template_length)
                    if np.isfinite(template_length).any()
                    else 35.0
                )

            event_times = orientation_points["TIME"].to_numpy(
                dtype=np.float64
            )
            event_weights = np.exp(
                -0.5
                * (
                    (event_times - center_time)
                    / max(float(orientation_time_scale_ms), 1.0)
                )
                ** 2
            )
            event_weights = event_weights + 0.005
            event_weights[~np.isfinite(event_weights)] = 0.0
            cumulative = np.cumsum(event_weights)
            if cumulative[-1] <= 0.0:
                orientation_index = int(
                    np.argmin(np.abs(event_times - center_time))
                )
            else:
                orientation_u = stable_unit(
                    f"{sample_key}|orientation"
                )
                orientation_index = int(
                    np.searchsorted(
                        cumulative,
                        orientation_u * cumulative[-1],
                        side="right",
                    )
                )
                orientation_index = min(
                    orientation_index,
                    len(orientation_points) - 1,
                )
            orientation_row = orientation_points.iloc[orientation_index]
            azimuth = float(orientation_row["Frac_Azimuth"]) + (
                stable_gaussian(
                    f"{sample_key}|azimuth"
                )
                * float(azimuth_jitter_deg)
            )
            dip = float(orientation_row["Frac_Dip"]) + (
                stable_gaussian(
                    f"{sample_key}|dip"
                )
                * float(dip_jitter_deg)
            )
            azimuth = float(azimuth % 360.0)
            dip = float(
                np.clip(
                    dip,
                    float(orientation_points["Frac_Dip"].min()),
                    float(orientation_points["Frac_Dip"].max()),
                )
            )
            trace = split.orientation.trace_on_section(
                azimuth,
                dip,
                projection,
            )
            if trace is None:
                valid_dips = np.asarray(
                    [
                        apparent_dip_on_projection(
                            row.Frac_Azimuth,
                            row.Frac_Dip,
                            projection,
                        )
                        for row in orientation_points.itertuples(index=False)
                    ],
                    dtype=np.float64,
                )
                valid_indices = valid_orientation_indices[
                    np.isfinite(valid_dips)
                ]
                if len(valid_indices) == 0:
                    raise RuntimeError(
                        f"no valid imaging orientation for {projection}"
                    )
                orientation_row = orientation_points.iloc[
                    int(valid_indices[0])
                ]
                azimuth = float(orientation_row["Frac_Azimuth"])
                dip = float(orientation_row["Frac_Dip"])
                trace = split.orientation.trace_on_section(
                    azimuth,
                    dip,
                    projection,
                )
            if trace is None:
                continue
            dh, dt = trace
            projected_dip = apparent_dip_on_projection(
                azimuth,
                dip,
                projection,
            )
            along_offset = 0.0
            normal_offset = 0.0
            is_upper = center_time < first_event_time
            if (
                not is_upper
                and np.isfinite(projected_dip)
                and projected_dip < float(low_dip_threshold_deg)
            ):
                center_h, center_time, along_offset, normal_offset = (
                    offset_low_dip_development_belt(
                        center_h,
                        center_time,
                        trace,
                        key=sample_key,
                        along_std_m=development_belt_along_std_m,
                        normal_std_m=development_belt_normal_std_m,
                    )
                )
                center_h = float(
                    np.clip(center_h, h_values[0], h_values[-1])
                )
                center_time = float(
                    np.clip(
                        center_time,
                        time_values[0],
                        time_values[-1],
                    )
                )
                is_upper = center_time < first_event_time
                belt_adjusted_low_dip_count += 1
            region = "upper" if is_upper else "lower"
            if accepted[region] >= quotas[region]:
                continue
            half_dh = 0.5 * line_length * float(dh)
            half_dz = 0.5 * line_length * float(dt)
            line_h1 = center_h - half_dh
            line_h2 = center_h + half_dh
            line_z1 = center_time - half_dz
            line_z2 = center_time + half_dz
            if is_upper and segment_intersects_well_track(
                line_h1,
                line_z1,
                line_h2,
                line_z2,
                well_df,
                horizontal,
                clearance_m=no_fracture_well_clearance_m,
            ):
                rejected_upper_well_crossings += 1
                continue
            row = template.to_dict()
            row.update(
                {
                    "patch_id": (
                        f"well_belt_profile_{projection.lower()}_"
                        f"{len(rows):04d}"
                    ),
                    "h1": line_h1,
                    "h2": line_h2,
                    "z1": line_z1,
                    "z2": line_z2,
                    "scale": "small",
                    "category": "display_decay_density",
                    "KeepForDisplay": 1,
                    "ContinuousInfluenceWeight": float(
                        density[time_index]
                    ),
                    "DistanceToWellM": abs(
                        center_h
                        - float(
                            np.interp(
                                center_time,
                                track["TIME"].to_numpy(dtype=np.float64),
                                track[horizontal].to_numpy(dtype=np.float64),
                            )
                        )
                    ),
                    "TimeOffsetToImagingMs": float(
                        np.min(np.abs(event_times - center_time))
                    ),
                    "DisplaySyntheticCoverage": 1,
                    "TemplateCenterH": float(center_h),
                    "TemplateCenterTime": float(center_time),
                    "RadialRedistributionTargetM": abs(
                        center_h
                        - float(
                            np.interp(
                                center_time,
                                track["TIME"].to_numpy(dtype=np.float64),
                                track[horizontal].to_numpy(dtype=np.float64),
                            )
                        )
                    ),
                    "OrientationSource": "observed_imaging_fractures",
                    "ImagingReferenceTime": float(
                        orientation_row["TIME"]
                    ),
                    "ImagingReferenceAzimuthDeg": azimuth,
                    "ImagingReferenceDipDeg": dip,
                    "ImagingDensityWeight": float(density[time_index]),
                    "SeismicWaveformSimilarity": float(
                        similarity[time_index, h_index]
                    ),
                    "NoFractureUpperRegion": int(is_upper),
                    "LowDipDevelopmentBelt": int(
                        abs(along_offset) + abs(normal_offset) > 0.0
                    ),
                    "DevelopmentBeltAlongOffsetM": float(along_offset),
                    "DevelopmentBeltNormalOffsetM": float(normal_offset),
                    "PlacementMode": (
                        "independent_belt_placement"
                        if abs(along_offset) + abs(normal_offset) > 0.0
                        else "independent_weighted_placement"
                    ),
                }
            )
            actual_dh = float(row["h2"]) - float(row["h1"])
            actual_dz = float(row["z2"]) - float(row["z1"])
            actual_vertical_m = abs(actual_dz) * 2.0
            row["line_length_m"] = float(
                np.hypot(actual_dh, actual_vertical_m)
            )
            row["apparent_dip_deg"] = float(
                np.degrees(
                    np.arctan2(
                        actual_vertical_m,
                        max(abs(actual_dh), 1.0e-12),
                    )
                )
            )
            row["line_angle_deg"] = float(
                np.degrees(np.arctan2(actual_dz, actual_dh)) % 180.0
            )
            rows.append(row)
            accepted[region] += 1
            if (
                accepted["upper"] >= quotas["upper"]
                and accepted["lower"] >= quotas["lower"]
            ):
                break

        generated_frame = pd.DataFrame(rows)
        if len(generated_frame) != target:
            raise RuntimeError(
                f"{projection} generated {len(generated_frame)} lines; "
                f"expected {target}"
            )
        generated.append(generated_frame)
        actual_apparent_dip = np.asarray(
            [
                apparent_dip_on_projection(
                    row.Frac_Azimuth,
                    row.Frac_Dip,
                    projection,
                )
                for row in orientation_points.itertuples(index=False)
            ],
            dtype=np.float64,
        )
        actual_apparent_dip = actual_apparent_dip[
            np.isfinite(actual_apparent_dip)
        ]
        summaries[projection] = {
            "status": "pass",
            "generated_line_count": int(len(generated_frame)),
            "upper_no_fracture": {
                "cutoff_time_ms": first_event_time,
                "previous_count": int(previous_upper_count),
                "retention": float(upper_no_fracture_retention),
                "target_count": int(upper_quota),
                "generated_count": int(accepted["upper"]),
                "well_clearance_m": float(no_fracture_well_clearance_m),
                "rejected_well_crossings": int(
                    rejected_upper_well_crossings
                ),
            },
            "preserved_imaging_match_count": int(
                preserved[
                    preserved["projection"].astype(str).eq(projection)
                    & preserved["category"].astype(str).eq("imaging_match")
                ].shape[0]
            ),
            "density_profile": {
                "sigma_ms": float(density_sigma_ms),
                "floor": float(density_floor),
                "min": float(np.min(density)),
                "max": float(np.max(density)),
            },
            "seismic_waveform_similarity": {
                "min": float(np.min(similarity)),
                "median": float(np.median(similarity)),
                "max": float(np.max(similarity)),
            },
            "orientation_reference": {
                "source": "Step3 observed imaging fractures",
                "time_scale_ms": float(orientation_time_scale_ms),
                "azimuth_jitter_std_deg": float(azimuth_jitter_deg),
                "dip_jitter_std_deg": float(dip_jitter_deg),
                "actual_apparent_dip_quantiles": {
                    str(q): float(value)
                    for q, value in zip(
                        (0.0, 0.1, 0.5, 0.9, 1.0),
                        np.quantile(
                            actual_apparent_dip,
                            (0.0, 0.1, 0.5, 0.9, 1.0),
                        ),
                    )
                },
                "generated_apparent_dip_quantiles": {
                    str(q): float(value)
                    for q, value in zip(
                        (0.0, 0.1, 0.5, 0.9, 1.0),
                        np.quantile(
                            generated_frame["apparent_dip_deg"],
                            (0.0, 0.1, 0.5, 0.9, 1.0),
                        ),
                    )
                },
            },
            "low_dip_development_belt": {
                "threshold_deg": float(low_dip_threshold_deg),
                "along_offset_std_m": float(
                    development_belt_along_std_m
                ),
                "normal_offset_std_m": float(
                    development_belt_normal_std_m
                ),
                "adjusted_count": int(belt_adjusted_low_dip_count),
                "placement": "independent non-collinear segments",
            },
        }

    output = pd.concat(
        [preserved, pd.concat(generated, ignore_index=True)],
        ignore_index=True,
        sort=False,
    )
    return output, summaries


def dfn_lines(
    frame: pd.DataFrame,
    projection: str,
    scale: str | None = None,
) -> LineCollection | None:
    selected = frame[
        frame["projection"].astype(str).eq(projection)
        & frame["KeepForDisplay"].eq(1)
    ]
    if scale is not None:
        selected = selected[
            selected["scale"].astype(str).str.lower().eq(scale)
        ]
    if selected.empty:
        return None
    return LineCollection(
        [
            [[float(row.h1), float(row.z1)], [float(row.h2), float(row.z2)]]
            for row in selected.itertuples(index=False)
        ],
        colors=shared_compare.DFN_SCALE_COLORS.get(scale or "small", "#43A047"),
        linewidths=shared_compare.DFN_SCALE_WIDTHS.get(scale or "small", 1.0),
        alpha=0.9,
        zorder=2.2,
    )


def make_drawer(
    dfn_frame: pd.DataFrame,
    imaging_rows: pd.DataFrame,
    fracture_df: pd.DataFrame,
    imaging_df: pd.DataFrame,
    well_df: pd.DataFrame,
    *,
    show_dfn: bool,
    show_imaging: bool,
):
    def draw(ax, projection: str) -> dict[str, int]:
        dfn_count = 0
        if show_dfn:
            for scale in ("small", "medium", "large"):
                lines = dfn_lines(dfn_frame, projection, scale)
                if lines is not None:
                    ax.add_collection(lines)
                    ax.add_line(
                        Line2D(
                            [0],
                            [0],
                            color=shared_compare.DFN_SCALE_COLORS[scale],
                            linewidth=shared_compare.DFN_SCALE_WIDTHS[scale],
                            label={
                                "small": "小尺度",
                                "medium": "中尺度",
                                "large": "大尺度",
                            }[scale],
                        )
                    )
                    dfn_count += len(lines.get_segments())
        split.draw_well_context(ax, projection, well_df, imaging_df)
        imaging_count = 0
        point_count = 0
        if show_imaging:
            selected = imaging_rows[
                imaging_rows["projection"].astype(str).eq(projection)
            ]
            if not selected.empty:
                ax.add_collection(
                    LineCollection(
                        [
                            [
                                [float(row.h1), float(row.z1)],
                                [float(row.h2), float(row.z2)],
                            ]
                            for row in selected.itertuples(index=False)
                        ],
                        colors=shared_compare.IMAGING_COLOR,
                        linewidths=shared_compare.IMAGING_LINE_WIDTH,
                        alpha=0.98,
                        zorder=8.0,
                    )
                )
                ax.add_line(
                    Line2D(
                        [0],
                        [0],
                        color=shared_compare.IMAGING_COLOR,
                        linewidth=shared_compare.IMAGING_LINE_WIDTH,
                        label="成像测井裂缝",
                    )
                )
                imaging_count = int(len(selected))
            point_count = split.draw_fracture_labels(
                ax,
                fracture_df,
                projection,
                imaging_df.attrs.get("display_summary", {}),
            )
        return {
            "dfn_segment_count": int(dfn_count),
            "imaging_patch_count": int(imaging_count),
            "imaging_point_count": int(point_count),
        }

    return draw


def main() -> int:
    args = parser().parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config = read_json(args.config.resolve())
    config["well_name"] = "车151HF"
    config["step3_imaging_group_csvs"] = [
        str(
            (
                FORMAL_ROOT
                / "step3_imaging_supervision_samples/output/formal_rebuild/groups"
                / "车151HF_沙三段.csv"
            ).resolve()
        )
    ]
    config["local_axis_radius_m"] = 200.0
    config["local_dfn_half_width_m"] = 200.0
    config["local_small_projection_half_width_m"] = 200.0

    source_summary_path = input_dir / "split_sections_summary.json"
    source_summary = (
        read_json(source_summary_path)
        if source_summary_path.exists()
        else None
    )
    overview = prepare_geometry(config)
    local = mb.local_geometry(overview, config)
    group_paths = [
        Path(str(value)).resolve()
        for value in config.get("step3_imaging_group_csvs", [])
    ]
    step3_imaging_track = split.load_step3_imaging_segment_track(
        group_paths,
        local.well_name,
        dict(config.get("target_block") or {}),
    )
    if args.full_imaging_log:
        imaging_df = build_full_imaging_track(
            step3_imaging_track,
            float(args.imaging_md_min_m),
            float(args.imaging_md_max_m),
        )
        imaging_time_min = float(imaging_df["TIME"].min())
        imaging_time_max = float(imaging_df["TIME"].max())
        padding = max(float(args.full_imaging_time_padding_ms), 0.0)
        interval = float(config.get("section_sample_interval_ms", 2.0))
        local.time_min = float(
            np.floor((imaging_time_min - padding) / interval) * interval
        )
        local.time_max = float(
            np.ceil((imaging_time_max + padding) / interval) * interval
        )
        time_window_policy = "full_imaging_interval_plus_padding"
    else:
        if source_summary is None:
            raise FileNotFoundError(
                f"split section summary not found: {source_summary_path}"
            )
        imaging_df = step3_imaging_track
        local.time_min = float(
            source_summary["display_contract"]["time_range_ms"][0]
        )
        local.time_max = float(
            source_summary["display_contract"]["time_range_ms"][1]
        )
        imaging_time_min = float(imaging_df["TIME"].min())
        imaging_time_max = float(imaging_df["TIME"].max())
        padding = 20.0
        time_window_policy = "source_local_200m_window"
    local.summary["display_time_min"] = local.time_min
    local.summary["display_time_max"] = local.time_max
    target = dict(config["presentation_targets"]["local_200m"])
    target["legend_width_in"] = 3.6
    geometry = mb.make_ppt_geometry(local, target)

    if args.full_imaging_log:
        base_dir = output_dir / "base"
        base_dir.mkdir(parents=True, exist_ok=True)
        cache_path = base_dir / "base_section_data_full_imaging.npz"
        sections = (
            load_section_data(cache_path)
            if cache_path.exists()
            else {}
        )
        if not cache_covers_time_range(
            sections, local.time_min, local.time_max
        ):
            input_cache = (
                input_dir / "base/base_section_data_full_imaging.npz"
            )
            if input_cache.exists():
                sections = load_section_data(input_cache)
            if cache_covers_time_range(
                sections, local.time_min, local.time_max
            ):
                save_section_pair_npz(
                    cache_path,
                    sections["XZ"],
                    sections["YZ"],
                )
                sample_info = {
                    "source": "reused_input_full_imaging_cache",
                    "input_cache": str(input_cache),
                }
            else:
                xz, yz, sample_info = sample_volume_sections(
                    local,
                    "SeisAmp",
                    Path(str(config["volume_paths"]["SeisAmp"])).resolve(),
                )
                sections = {"XZ": xz, "YZ": yz}
                save_section_pair_npz(cache_path, xz, yz)
            write_json(
                base_dir / "base_manifest_full_imaging.json",
                {
                    "status": "pass",
                    "data": str(cache_path),
                    "time_window_ms": [local.time_min, local.time_max],
                    "sample_info": sample_info,
                },
            )
    else:
        sections = load_section_data(input_dir / "base/base_section_data.npz")
    for section in sections.values():
        section.display_time_min = local.time_min
        section.display_time_max = local.time_max

    fracture_df = split.load_step3_imaging_fracture_labels(
        group_paths,
        local.well_name,
        dict(config.get("target_block") or {}),
    )
    imaging_df.attrs["display_summary"] = local.summary

    imaging_rows = pd.read_csv(
        input_dir / "intersections/imaging_intersections.csv",
        encoding="utf-8-sig",
        low_memory=False,
    )
    if args.reuse_existing_intersections:
        continuous_path = (
            input_dir
            / "intersections/dfn_intersections_continuous_decay.csv"
        )
        dfn_path = (
            continuous_path
            if continuous_path.exists()
            else input_dir / "intersections/dfn_intersections.csv"
        )
        decayed_dfn = pd.read_csv(
            dfn_path,
            encoding="utf-8-sig",
            low_memory=False,
        )
        decay_summary = {
            "mode": "reused_existing_intersections",
            "path": str(dfn_path),
            "line_count": int(len(decayed_dfn)),
            "projection_counts": {
                str(key): int(value)
                for key, value in decayed_dfn[
                    "projection"
                ].value_counts().items()
            },
        }
        redistribution_summary: dict[str, Any] = {
            "mode": "reused_existing_continuous_decay"
        }
    else:
        dfn_input = pd.read_csv(
            input_dir / "intersections/dfn_intersections.csv",
            encoding="utf-8-sig",
            low_memory=False,
        )
        decayed_dfn, decay_summary = apply_continuous_decay(
            dfn_input,
            local.well_df,
            imaging_rows,
            config,
        )
        redistribution_summary: dict[str, Any] = {
            "mode": args.radial_redistribution
        }
        if args.radial_redistribution == "area_balanced":
            decayed_dfn, redistribution_summary["by_projection"] = (
                redistribute_density_lines(
                    decayed_dfn,
                    local.well_df,
                    sections,
                )
            )
        elif args.radial_redistribution == "full_extent_decay":
            decayed_dfn, redistribution_summary["by_projection"] = (
                synthesize_full_extent_density_lines(
                    decayed_dfn,
                    imaging_rows,
                    local.well_df,
                    sections,
                    fracture_df,
                    config,
                    target_lines_per_projection=max(
                        int(args.target_density_lines_per_projection),
                        1,
                    ),
                )
            )
    synthetic_rebalance_summary: dict[str, Any] | None = None
    if args.rebalance_synthetic_lines:
        decayed_dfn, synthetic_rebalance_summary = (
            rebalance_synthetic_lines_from_imaging_and_seismic(
                decayed_dfn,
                sections,
                local.well_df,
                fracture_df,
                target_lines_per_projection=max(
                    int(args.target_density_lines_per_projection),
                    1,
                ),
                density_sigma_ms=float(args.imaging_density_sigma_ms),
                density_floor=float(args.synthetic_density_floor),
                orientation_time_scale_ms=float(
                    args.orientation_time_scale_ms
                ),
                azimuth_jitter_deg=float(
                    args.orientation_azimuth_jitter_deg
                ),
                dip_jitter_deg=float(args.orientation_dip_jitter_deg),
                upper_no_fracture_retention=float(
                    args.upper_no_fracture_retention
                ),
                no_fracture_well_clearance_m=float(
                    args.no_fracture_well_clearance_m
                ),
                low_dip_threshold_deg=float(
                    args.low_dip_threshold_deg
                ),
                development_belt_along_std_m=float(
                    args.development_belt_along_std_m
                ),
                development_belt_normal_std_m=float(
                    args.development_belt_normal_std_m
                ),
            )
        )
    intersection_dir = output_dir / "intersections"
    intersection_dir.mkdir(parents=True, exist_ok=True)
    decayed_dfn.to_csv(
        intersection_dir / "dfn_intersections_continuous_decay.csv",
        index=False,
        encoding="utf-8-sig",
    )
    imaging_rows.to_csv(
        intersection_dir / "imaging_intersections.csv",
        index=False,
        encoding="utf-8-sig",
    )

    if args.seismic_symmetric_limit is not None:
        limit = float(args.seismic_symmetric_limit)
    elif (
        source_summary is not None
        and source_summary.get("display_contract", {}).get(
            "seismic_symmetric_limit"
        )
        is not None
    ):
        limit = float(
            source_summary["display_contract"]["seismic_symmetric_limit"]
        )
    else:
        finite = np.concatenate(
            [
                np.abs(section.values[np.isfinite(section.values)])
                for section in sections.values()
                if np.isfinite(section.values).any()
            ]
        )
        limit = (
            float(np.quantile(finite, 0.98))
            if finite.size
            else DEFAULT_SEISMIC_SYMMETRIC_LIMIT
        )
    drawers = {
        "imaging": make_drawer(
            decayed_dfn,
            imaging_rows,
            fracture_df,
            imaging_df,
            geometry.well_df,
            show_dfn=False,
            show_imaging=True,
        ),
        "dfn": make_drawer(
            decayed_dfn,
            imaging_rows,
            fracture_df,
            imaging_df,
            geometry.well_df,
            show_dfn=True,
            show_imaging=False,
        ),
        "overlay": make_drawer(
            decayed_dfn,
            imaging_rows,
            fracture_df,
            imaging_df,
            geometry.well_df,
            show_dfn=True,
            show_imaging=True,
        ),
    }
    products = (
        ("01", "imaging", "仅成像测井裂缝"),
        ("02", "dfn", "仅DFN裂缝（连续衰减）"),
        ("03", "overlay", "DFN与成像测井裂缝对比"),
        ("04", "dfn", "仅DFN裂缝（连续衰减）"),
        ("05", "imaging", "仅成像测井裂缝"),
    )
    images: list[dict[str, Any]] = []
    for number, kind, label in products:
        for projection in ("XZ", "YZ"):
            filename = (
                f"{number}_local200m_seisamp_wiggle_{kind}_"
                f"{projection.lower()}_t4_t7.png"
            )
            if number in {"01", "05"}:
                filename = (
                    f"{number}_local200m_seisamp_wiggle_imaging_only_"
                    f"{projection.lower()}_t4_t7.png"
                )
            elif number in {"02", "04"}:
                filename = (
                    f"{number}_local200m_seisamp_wiggle_dfn_only_"
                    f"{projection.lower()}_t4_t7.png"
                )
            else:
                filename = (
                    f"{number}_local200m_fusion_df_and_imaging_"
                    f"{projection.lower()}_t4_t7.png"
                )
            captured: dict[str, int] = {}

            def capture(ax, current_projection: str, selected_kind=kind):
                captured.update(drawers[selected_kind](ax, current_projection))
                return dict(captured)

            trace_count = plot_wiggle_variable_area(
                sections[projection],
                geometry,
                output_dir / filename,
                limit,
                overlay_drawer=capture,
                scope_label="井周200 m",
                product_title=f"车151HF：井周200 m {label}",
                draw_well=False,
            )
            images.append(
                {
                    "number": number,
                    "kind": kind,
                    "projection": projection,
                    "path": str(output_dir / filename),
                    "wiggle_trace_count": int(trace_count),
                    "overlay": dict(captured),
                }
            )
            print(f"[redraw-200m] {filename}", flush=True)

    summary = {
        "status": "pass" if all(
            Path(row["path"]).exists() for row in images
        ) else "fail",
        "well_name": "车151HF",
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "source_geometry": "existing intersections; no DFN intersection rescan",
        "display_contract": {
            "time_range_ms": [float(local.time_min), float(local.time_max)],
            "time_window_policy": time_window_policy,
            "imaging_time_padding_ms": float(padding),
            "seismic_symmetric_limit": float(limit),
        },
        "full_imaging_log": {
            "enabled": bool(args.full_imaging_log),
            "md_range_m": [
                float(args.imaging_md_min_m),
                float(args.imaging_md_max_m),
            ],
            "time_range_ms": [imaging_time_min, imaging_time_max],
            "track_sample_count": int(len(imaging_df)),
            "track_time_range_ms": [
                float(imaging_df["TIME"].min()),
                float(imaging_df["TIME"].max()),
            ],
        },
        "continuous_decay": decay_summary,
        "radial_redistribution": redistribution_summary,
        "synthetic_rebalance": synthetic_rebalance_summary,
        "images": images,
    }
    write_json(output_dir / "redraw_summary.json", summary)
    print(f"[redraw-200m] status={summary['status']}", flush=True)
    return 0 if summary["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
