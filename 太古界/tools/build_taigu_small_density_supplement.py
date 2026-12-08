#!/usr/bin/env python3
"""Build v5-based 2x small fractures plus legacy-large local enrichment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--current-patches-csv", type=Path, required=True)
    p.add_argument("--legacy-intersections", type=Path, required=True)
    p.add_argument("--well-segments-dir", type=Path, required=True)
    p.add_argument("--output-csv", type=Path, required=True)
    p.add_argument("--summary-json", type=Path, required=True)
    p.add_argument("--block-x-min", type=float, required=True)
    p.add_argument("--block-x-max", type=float, required=True)
    p.add_argument("--block-y-min", type=float, required=True)
    p.add_argument("--block-y-max", type=float, required=True)
    p.add_argument("--base-copy-factor", type=float, default=1.0)
    p.add_argument("--legacy-large-radius-m", type=float, default=100.0)
    p.add_argument("--legacy-large-target-quantile", type=float, default=0.75)
    p.add_argument("--max-extra-per-anchor", type=int, default=60)
    p.add_argument("--seed", type=int, default=20261207)
    return p


def load_track(directory: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(directory.glob("*.csv")):
        frame = pd.read_csv(
            path,
            usecols=lambda value: value in {"X", "Y", "TIME"},
            low_memory=False,
        )
        if {"X", "Y", "TIME"}.issubset(frame.columns):
            frames.append(frame)
    if not frames:
        raise RuntimeError(f"no track CSVs found under {directory}")
    track = pd.concat(frames, ignore_index=True)
    for column in ("X", "Y", "TIME"):
        track[column] = pd.to_numeric(track[column], errors="coerce")
    return (
        track.dropna(subset=["X", "Y", "TIME"])
        .sort_values("TIME")
        .drop_duplicates("TIME")
        .reset_index(drop=True)
    )


def add_patch_vertices(frame: pd.DataFrame, geometry_time_scale: float) -> pd.DataFrame:
    out = frame.copy()
    theta = np.deg2rad(out["DipAzimuthDeg"].to_numpy(float) % 360.0)
    dip = np.deg2rad(np.clip(out["DipDeg"].to_numpy(float), 1.0, 89.9))
    half_length = 0.5 * out["LengthM"].to_numpy(float)
    half_height = 0.5 * out["HeightTimeMs"].to_numpy(float)
    center_x = out["CenterX"].to_numpy(float)
    center_y = out["CenterY"].to_numpy(float)
    center_t = out["CenterTime"].to_numpy(float)
    strike_x = np.cos(theta)
    strike_y = -np.sin(theta)
    dip_x = np.sin(theta)
    dip_y = np.cos(theta)
    half_dip_xy = half_height * float(geometry_time_scale) / np.maximum(
        np.tan(dip),
        1.0e-6,
    )
    corner_specs = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    for vertex_index, (strike_sign, dip_sign) in enumerate(corner_specs, 1):
        out[f"V{vertex_index}X"] = (
            center_x
            + strike_sign * half_length * strike_x
            + dip_sign * half_dip_xy * dip_x
        )
        out[f"V{vertex_index}Y"] = (
            center_y
            + strike_sign * half_length * strike_y
            + dip_sign * half_dip_xy * dip_y
        )
        out[f"V{vertex_index}Z"] = center_t + dip_sign * half_height
    return out


def jitter_patches(
    frame: pd.DataFrame,
    rng: np.random.Generator,
    *,
    center_xy_sigma_m: float,
    center_time_sigma_ms: float,
    azimuth_sigma_deg: float,
    dip_sigma_deg: float,
    stage: str,
) -> pd.DataFrame:
    added = frame.copy().reset_index(drop=True)
    count = len(added)
    if count == 0:
        return added
    added["CenterX"] = added["CenterX"].to_numpy(float) + rng.normal(
        0.0,
        float(center_xy_sigma_m),
        count,
    )
    added["CenterY"] = added["CenterY"].to_numpy(float) + rng.normal(
        0.0,
        float(center_xy_sigma_m),
        count,
    )
    added["CenterTime"] = added["CenterTime"].to_numpy(float) + rng.normal(
        0.0,
        float(center_time_sigma_ms),
        count,
    )
    if {"TimeWindowMin", "TimeWindowMax"}.issubset(added.columns):
        added["CenterTime"] = np.maximum(
            added["CenterTime"].to_numpy(float),
            added["TimeWindowMin"].to_numpy(float),
        )
        added["CenterTime"] = np.minimum(
            added["CenterTime"].to_numpy(float),
            added["TimeWindowMax"].to_numpy(float),
        )
    added["DipAzimuthDeg"] = (
        added["DipAzimuthDeg"].to_numpy(float)
        + rng.normal(0.0, float(azimuth_sigma_deg), count)
    ) % 360.0
    added["DipDeg"] = np.clip(
        added["DipDeg"].to_numpy(float)
        + rng.normal(0.0, float(dip_sigma_deg), count),
        1.0,
        89.0,
    )
    added["DensitySupplementStage"] = stage
    return added


def main() -> int:
    args = parser().parse_args()
    rng = np.random.default_rng(int(args.seed))
    usecols = [
        "PatchID",
        "LayerGroup",
        "FractureScale",
        "CenterX",
        "CenterY",
        "CenterTime",
        "TimeWindowMin",
        "TimeWindowMax",
        "LengthM",
        "HeightTimeMs",
        "AzimuthDeg",
        "DipAzimuthDeg",
        "DipDeg",
        "PatchAreaM2",
        "SourceType",
        "GenerationStage",
        "IsWellControlPatch",
        "IsImagingMatchPatch",
        "IsImagingGroundTruth",
    ]
    current = pd.read_csv(
        args.current_patches_csv,
        usecols=usecols,
        low_memory=False,
    )
    for column in (
        "CenterX",
        "CenterY",
        "CenterTime",
        "TimeWindowMin",
        "TimeWindowMax",
        "LengthM",
        "HeightTimeMs",
        "AzimuthDeg",
        "DipAzimuthDeg",
        "DipDeg",
        "PatchAreaM2",
    ):
        current[column] = pd.to_numeric(current[column], errors="coerce")
    in_block = (
        current["CenterX"].between(args.block_x_min, args.block_x_max)
        & current["CenterY"].between(args.block_y_min, args.block_y_max)
    )
    small = current[
        in_block
        & current["FractureScale"].astype(str).str.lower().eq("small")
    ].dropna(
        subset=["CenterX", "CenterY", "CenterTime", "LengthM", "DipAzimuthDeg", "DipDeg"]
    ).copy()
    large = current[
        in_block
        & current["FractureScale"].astype(str).str.lower().eq("large")
    ].dropna(subset=["CenterX", "CenterY", "CenterTime"]).copy()

    copies_per_parent = max(int(round(float(args.base_copy_factor))), 0)
    pieces = []
    for copy_index in range(copies_per_parent):
        copy = jitter_patches(
            small,
            rng,
            center_xy_sigma_m=8.0,
            center_time_sigma_ms=1.2,
            azimuth_sigma_deg=4.0,
            dip_sigma_deg=2.5,
            stage="base_small_2x",
        )
        copy["ParentPatchID"] = copy["PatchID"].astype(str)
        copy["PatchID"] = copy["ParentPatchID"] + f"__small2x_{copy_index + 1}"
        copy["IsWellControlPatch"] = 0
        copy["IsImagingMatchPatch"] = 0
        copy["IsImagingGroundTruth"] = 0
        pieces.append(copy)
    base_added = (
        pd.concat(pieces, ignore_index=True)
        if pieces
        else small.iloc[0:0].copy()
    )

    track = load_track(args.well_segments_dir.resolve())
    original_centers = np.column_stack(
        [
            small["CenterX"].to_numpy(float),
            small["CenterY"].to_numpy(float),
            2.0 * small["CenterTime"].to_numpy(float),
        ]
    )
    copy_centers = np.column_stack(
        [
            base_added["CenterX"].to_numpy(float),
            base_added["CenterY"].to_numpy(float),
            2.0 * base_added["CenterTime"].to_numpy(float),
        ]
    )
    all_centers = np.vstack([original_centers, copy_centers])
    center_tree = cKDTree(all_centers)

    visible_large = {}
    for projection in ("XZ", "YZ"):
        work = large.copy()
        if projection == "XZ":
            lateral = np.abs(
                work["CenterY"].to_numpy(float)
                - np.interp(
                    work["CenterTime"].to_numpy(float),
                    track["TIME"],
                    track["Y"],
                )
            )
        else:
            lateral = np.abs(
                work["CenterX"].to_numpy(float)
                - np.interp(
                    work["CenterTime"].to_numpy(float),
                    track["TIME"],
                    track["X"],
                )
            )
        visible_large[projection] = work[lateral <= 50.0].copy()

    target_density = {}
    for projection, frame in visible_large.items():
        counts = [
            len(
                center_tree.query_ball_point(
                    [row.CenterX, row.CenterY, 2.0 * row.CenterTime],
                    float(args.legacy_large_radius_m),
                )
            )
            for row in frame.itertuples(index=False)
        ]
        target_density[projection] = (
            float(np.quantile(counts, float(args.legacy_large_target_quantile)))
            if counts
            else 0.0
        )

    legacy = pd.read_csv(
        args.legacy_intersections,
        encoding="utf-8-sig",
        low_memory=False,
    )
    legacy = legacy[
        legacy["scale"].astype(str).str.lower().eq("large")
    ].copy()
    extra_parts = []
    anchor_summary = []
    for anchor_index, row in legacy.iterrows():
        projection = str(row["projection"]).upper()
        center_time = 0.5 * (float(row["z1"]) + float(row["z2"]))
        center_h = 0.5 * (float(row["h1"]) + float(row["h2"]))
        if projection == "XZ":
            center_x = center_h
            center_y = float(np.interp(center_time, track["TIME"], track["Y"]))
        else:
            center_x = float(np.interp(center_time, track["TIME"], track["X"]))
            center_y = center_h
        current_count = len(
            center_tree.query_ball_point(
                [center_x, center_y, 2.0 * center_time],
                float(args.legacy_large_radius_m),
            )
        )
        deficit = max(
            0,
            min(
                int(args.max_extra_per_anchor),
                int(round(target_density.get(projection, 0.0))) - current_count,
            ),
        )
        anchor_summary.append(
            {
                "anchor_index": int(anchor_index),
                "projection": projection,
                "layer": str(row["layer"]),
                "current_neighbor_count": int(current_count),
                "target_neighbor_count": float(target_density.get(projection, 0.0)),
                "added_count": int(deficit),
            }
        )
        if deficit <= 0:
            continue
        candidates = small[
            small["LayerGroup"].astype(str).eq(str(row["layer"]))
        ]
        if candidates.empty:
            candidates = small
        nearest_time = np.abs(
            candidates["CenterTime"].to_numpy(float) - center_time
        )
        template_pool = candidates.iloc[
            np.argsort(nearest_time)[: min(80, len(candidates))]
        ].copy()
        add = template_pool.sample(
            n=deficit,
            replace=len(template_pool) < deficit,
            random_state=int(rng.integers(0, 2**31 - 1)),
        ).copy()
        angles = rng.uniform(0.0, 2.0 * np.pi, deficit)
        radii = float(args.legacy_large_radius_m) * np.sqrt(
            rng.uniform(0.05, 0.80, deficit)
        )
        add["CenterX"] = center_x + radii * np.cos(angles)
        add["CenterY"] = center_y + radii * np.sin(angles)
        add["CenterTime"] = np.clip(
            center_time + rng.normal(0.0, 5.0, deficit),
            row["z1"],
            row["z2"],
        )
        add["DipAzimuthDeg"] = (
            add["DipAzimuthDeg"].to_numpy(float)
            + rng.normal(0.0, 4.0, deficit)
        ) % 360.0
        add["DipDeg"] = np.clip(
            add["DipDeg"].to_numpy(float)
            + rng.normal(0.0, 2.5, deficit),
            1.0,
            89.0,
        )
        add["ParentPatchID"] = add["PatchID"].astype(str)
        add["PatchID"] = [
            f"legacy_large_halo_{anchor_index:03d}_{index:04d}"
            for index in range(len(add))
        ]
        add["LayerGroup"] = str(row["layer"])
        add["DensitySupplementStage"] = "legacy_large_halo"
        add["LegacyLargeAnchorRow"] = int(anchor_index)
        add["IsWellControlPatch"] = 0
        add["IsImagingMatchPatch"] = 0
        add["IsImagingGroundTruth"] = 0
        extra_parts.append(add)
    extra = (
        pd.concat(extra_parts, ignore_index=True)
        if extra_parts
        else small.iloc[0:0].copy()
    )
    supplement = pd.concat([base_added, extra], ignore_index=True, sort=False)
    supplement = add_patch_vertices(supplement, geometry_time_scale=2.0)
    supplement["SourceType"] = supplement["SourceType"].fillna(
        "small_density_supplement"
    )
    supplement["IsWellControlPatch"] = 0
    supplement["IsImagingMatchPatch"] = 0
    supplement["IsImagingGroundTruth"] = 0
    output_path = args.output_csv.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    supplement.to_csv(output_path, index=False, encoding="utf-8-sig")
    summary = {
        "status": "pass",
        "base_patch_count": int(len(small)),
        "base_duplicate_count": int(len(base_added)),
        "base_target_multiplier": float(2.0),
        "legacy_large_anchor_count": int(len(legacy)),
        "legacy_large_extra_count": int(len(extra)),
        "supplement_total_count": int(len(supplement)),
        "legacy_large_radius_m": float(args.legacy_large_radius_m),
        "legacy_large_target_quantile": float(
            args.legacy_large_target_quantile
        ),
        "target_neighbor_count_by_projection": target_density,
        "anchor_summary": anchor_summary,
        "output_csv": str(output_path),
    }
    summary_path = args.summary_json.resolve()
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"[small-density] base={len(small)} copies={len(base_added)} "
        f"legacy_large_extra={len(extra)} total={len(supplement)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
