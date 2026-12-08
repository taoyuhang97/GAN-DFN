from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyvista as pv
from scipy.spatial import cKDTree


CURRENT_DIR = Path(__file__).resolve().parent
FORMAL_ROOT = CURRENT_DIR.parent
REPO_ROOT = CURRENT_DIR.parents[1]
DEFAULT_CONFIG = CURRENT_DIR / "configs/taigu_step7d_fused_v1.json"
CSV_ENCODINGS = ("utf-8-sig", "utf-8", "gb18030", "gbk")
if str(FORMAL_ROOT) not in sys.path:
    sys.path.insert(0, str(FORMAL_ROOT))
from common.orientation_frame import convention as orientation  # noqa: E402
_vtk_path = REPO_ROOT / "优化阶段二" / "正式主线" / "common" / "unified_dfn_vtk.py"
_spec = importlib.util.spec_from_file_location("taigu_step7d_unified_vtk", _vtk_path)
if _spec is None or _spec.loader is None:
    raise ImportError(f"cannot load unified VTK helper: {_vtk_path}")
_vtk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_vtk)
ORIGINAL_FAULT_GEOMETRY_GROUP_CODE = _vtk.ORIGINAL_FAULT_GEOMETRY_GROUP_CODE
extract_geometry_group = _vtk.extract_geometry_group
geometry_fingerprint = _vtk.geometry_fingerprint
unified_vtk_summary = _vtk.unified_vtk_summary
write_unified_dfn_vtk = _vtk.write_unified_dfn_vtk


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fuse Step7A/B/C multiscale DFN outputs.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Path to JSON config.")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_csv_flexible(path: Path) -> pd.DataFrame:
    last_error: Exception | None = None
    for enc in CSV_ENCODINGS:
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"failed to read csv: {path}") from last_error


def finite_stats(values: Any) -> dict[str, float | int | None]:
    arr = pd.to_numeric(pd.Series(values), errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if arr.empty:
        return {"count": 0, "min": None, "max": None, "mean": None, "median": None, "std": None}
    return {
        "count": int(arr.count()),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "median": float(arr.median()),
        "std": float(arr.std(ddof=0)),
    }


def output_paths(output_dir: Path) -> dict[str, Path]:
    return {
        "dfn_csv": output_dir / "fused_multiscale_dfn_patches.csv",
        "raw_vtk": output_dir / "fused_multiscale_dfn_raw_time.vtk",
        "summary_json": output_dir / "fused_multiscale_summary.json",
        "audit_csv": output_dir / "fused_multiscale_audit.csv",
        "input_boundary_audit_csv": output_dir / "input_boundary_audit.csv",
    }


def normalize_input(df: pd.DataFrame, scale: str, source_file: Path) -> pd.DataFrame:
    out = df.copy()
    aliases = {"X": "CenterX", "Y": "CenterY", "TIME": "CenterTime", "PatchLengthM": "LengthM", "PatchHeightMs": "HeightTimeMs"}
    for source, target in aliases.items():
        if target not in out.columns and source in out.columns:
            out[target] = out[source]
    required = ["PatchID", "CenterX", "CenterY", "CenterTime", "LengthM", "HeightTimeMs", "AzimuthDeg", "DipDeg"]
    missing = [col for col in required if col not in out.columns]
    if missing:
        raise ValueError(f"{source_file} missing columns: {missing}")
    # 2026-09-22 统一口径：优先透传上游的 DipAzimuthDeg（真倾向方位 0–360）；
    # 若上游仍是旧口径（只有 AzimuthDeg=走向），换算补齐。
    if "DipAzimuthDeg" not in out.columns:
        out["DipAzimuthDeg"] = [
            orientation.dip_azimuth_from_strike(
                orientation.strike_from_xy_line_angle(float(value))
            )
            if pd.notna(value)
            else np.nan
            for value in pd.to_numeric(out["AzimuthDeg"], errors="coerce")
        ]
    else:
        out["DipAzimuthDeg"] = pd.to_numeric(out["DipAzimuthDeg"], errors="coerce")
    # 统一以 DipAzimuthDeg 为准重算派生走向
    out["AzimuthDeg"] = [
        orientation.strike_from_dip_azimuth(float(value)) if pd.notna(value) else np.nan
        for value in out["DipAzimuthDeg"]
    ]
    out["FractureScale"] = scale
    out["FractureScaleCode"] = {"small": 1, "medium": 2, "large": 3}[scale]
    if "SourceType" not in out.columns:
        out["SourceType"] = f"{scale}_unknown"
    if "ConstraintLevel" not in out.columns:
        out["ConstraintLevel"] = "soft" if scale == "small" else "seismic_prior"
    if "Confidence" not in out.columns:
        out["Confidence"] = 0.55 if scale == "small" else 0.75 if scale == "medium" else 0.90
    if "StructuralRelation" not in out.columns:
        out["StructuralRelation"] = (
            "small_background_density"
            if scale == "small"
            else "medium_structural_corridor"
            if scale == "medium"
            else "major_structure_hard_constraint"
        )
    for col in ["CenterX", "CenterY", "CenterTime", "LengthM", "HeightTimeMs", "DipAzimuthDeg", "AzimuthDeg", "DipDeg", "PatchAreaM2", "SourceDensity", "Confidence"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    if "PatchAreaM2" not in out.columns:
        out["PatchAreaM2"] = out["LengthM"] * out["HeightTimeMs"]
    out["Step7SourceFile"] = str(source_file)
    return out


def annotate_small_near_major(
    small: pd.DataFrame,
    major: pd.DataFrame,
    config: dict[str, Any],
    original_fault_centers: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    out = small.copy()
    out["NearestMajorPatchID"] = ""
    out["NearestMajorScale"] = ""
    out["NearestMajorDistanceM"] = np.nan
    out["StructuralRelation"] = "small_background"
    out["MajorInfluenceRadiusM"] = float(config.get("small_downsample_near_major_radius_m", 80.0))
    original_xy = (
        np.asarray(original_fault_centers, dtype=float)[:, :2]
        if original_fault_centers is not None and len(original_fault_centers)
        else np.empty((0, 2), dtype=float)
    )
    if small.empty or (major.empty and not len(original_xy)):
        return out.reset_index(drop=True), {
            "reason": "empty_small_or_major",
            "input_small_count": int(len(small)),
            "output_small_count": int(len(out)),
            "near_major_count": 0,
            "derivative_small_count": 0,
            "background_small_count": int(len(out)),
        }

    radius = float(config.get("small_downsample_near_major_radius_m", 80.0))
    major_xy = major[["CenterX", "CenterY"]].to_numpy(dtype=float)
    reference_xy = np.vstack([major_xy, original_xy])
    tree = cKDTree(reference_xy)
    small_xy = small[["CenterX", "CenterY"]].to_numpy(dtype=float)
    dist, idx = tree.query(small_xy, k=1)
    nearest_ids: list[str] = []
    nearest_scales: list[str] = []
    for reference_index in idx.astype(int):
        if reference_index < len(major):
            nearest_row = major.iloc[reference_index]
            nearest_ids.append(str(nearest_row["PatchID"]))
            nearest_scales.append(str(nearest_row["FractureScale"]))
        else:
            nearest_ids.append(f"original_fault_triangle_{reference_index - len(major) + 1:06d}")
            nearest_scales.append("original_fault")
    out["NearestMajorPatchID"] = nearest_ids
    out["NearestMajorScale"] = nearest_scales
    out["NearestMajorDistanceM"] = dist.astype(float)
    near = dist <= radius
    out.loc[near, "StructuralRelation"] = "small_derivative_near_major"
    return out.reset_index(drop=True), {
        "radius_m": radius,
        "near_major_count": int(near.sum()),
        "derivative_small_count": int(near.sum()),
        "background_small_count": int((~near).sum()),
        "input_small_count": int(len(small)),
        "output_small_count": int(len(out)),
        "major_scale_counts": {str(k): int(v) for k, v in major["FractureScale"].value_counts(dropna=False).items()},
        "original_fault_reference_triangle_count": int(len(original_xy)),
        "nearest_original_fault_count": int(np.sum(np.asarray(nearest_scales, dtype=object) == "original_fault")),
        "near_original_fault_count": int(
            np.sum(near & (np.asarray(nearest_scales, dtype=object) == "original_fault"))
        ),
    }


def add_render_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    density = pd.to_numeric(out.get("SourceDensity", pd.Series(np.zeros(len(out)))), errors="coerce").fillna(0.0)
    geological = ~out["FractureScale"].astype(str).eq("large")
    valid = density[geological & density.notna()]
    clip_max = float(valid.quantile(0.99)) if not valid.empty else float(density.quantile(0.99) if len(density) else 1.0)
    clip_max = max(clip_max, 1.0e-6)
    out["SourceDensityRender"] = density.clip(0.0, clip_max)
    out["SourceDensityRenderNorm"] = (out["SourceDensityRender"] / clip_max).clip(0.0, 1.0)
    out["SourceDensityRenderClipMax"] = clip_max
    return out


def taigu_input_qc(frames: dict[str, pd.DataFrame], config: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "上部复合层",
        "太古界风化壳",
        "上部补充层",
        "基底以下补充层",
    }
    target = config.get("target_block") or {"x_min": 660500.0, "x_max": 665500.0, "y_min": 4238400.0, "y_max": 4243400.0}
    allow_large_boundary = bool(
        config.get("allow_large_boundary_patches", True)
    )
    boundary_tolerance_m = float(
        config.get("boundary_center_tolerance_m", 100.0)
    )
    require_geometry_intersection = bool(
        config.get("require_boundary_geometry_intersects_target", True)
    )
    max_boundary_fraction = float(
        config.get("max_boundary_retained_fraction", 0.01)
    )
    result: dict[str, Any] = {
        "layers": {},
        "ranges": {},
        "unknown_layer_rows": 0,
        "outside_xy_rows": 0,
        "approved_boundary_rows": 0,
        "rejected_outside_xy_rows": 0,
        "boundary_policy": {
            "allow_large_boundary_patches": allow_large_boundary,
            "boundary_center_tolerance_m": boundary_tolerance_m,
            "require_boundary_geometry_intersects_target": require_geometry_intersection,
            "max_boundary_retained_fraction": max_boundary_fraction,
        },
    }
    boundary_audit_rows: list[dict[str, Any]] = []
    for name, frame in frames.items():
        layers = set(frame.get("LayerGroup", pd.Series(dtype=str)).dropna().astype(str))
        result["layers"][name] = sorted(layers)
        result["unknown_layer_rows"] += int((~frame.get("LayerGroup", pd.Series(dtype=str)).astype(str).isin(allowed)).sum())
        result["ranges"][name] = {
            "x": [float(frame["CenterX"].min()), float(frame["CenterX"].max())],
            "y": [float(frame["CenterY"].min()), float(frame["CenterY"].max())],
            "time": [float(frame["CenterTime"].min()), float(frame["CenterTime"].max())],
        }
        center_outside = (
            ~frame["CenterX"].between(
                float(target["x_min"]), float(target["x_max"])
            )
            | ~frame["CenterY"].between(
                float(target["y_min"]), float(target["y_max"])
            )
        )
        outside_indices = frame.index[center_outside]
        result["outside_xy_rows"] += int(len(outside_indices))
        approved_indices: list[Any] = []
        for index in outside_indices:
            row = frame.loc[index]
            center_x = float(row["CenterX"])
            center_y = float(row["CenterY"])
            dx = max(
                float(target["x_min"]) - center_x,
                center_x - float(target["x_max"]),
                0.0,
            )
            dy = max(
                float(target["y_min"]) - center_y,
                center_y - float(target["y_max"]),
                0.0,
            )
            center_distance = float(np.hypot(dx, dy))
            vertices = np.asarray(
                patch_vertices(
                    row,
                    geometry_time_scale=float(
                        config.get("geometry_time_scale_m_per_ms", 1.0)
                    ),
                ),
                dtype=float,
            )
            vertex_min_x, vertex_min_y = vertices[:, 0].min(), vertices[:, 1].min()
            vertex_max_x, vertex_max_y = vertices[:, 0].max(), vertices[:, 1].max()
            geometry_intersects = bool(
                vertex_min_x <= float(target["x_max"])
                and vertex_max_x >= float(target["x_min"])
                and vertex_min_y <= float(target["y_max"])
                and vertex_max_y >= float(target["y_min"])
            )
            approved = bool(
                name == "large"
                and allow_large_boundary
                and center_distance <= boundary_tolerance_m
                and (geometry_intersects or not require_geometry_intersection)
            )
            boundary_audit_rows.append(
                {
                    "InputGroup": name,
                    "PatchID": str(row.get("PatchID", "")),
                    "FractureScale": str(row.get("FractureScale", name)),
                    "CenterX": center_x,
                    "CenterY": center_y,
                    "CenterDistanceOutsideTargetM": center_distance,
                    "VertexMinX": float(vertex_min_x),
                    "VertexMaxX": float(vertex_max_x),
                    "VertexMinY": float(vertex_min_y),
                    "VertexMaxY": float(vertex_max_y),
                    "GeometryIntersectsTarget": int(geometry_intersects),
                    "Approved": int(approved),
                    "BoundaryDecision": (
                        "retained_large_boundary_patch"
                        if approved
                        else "rejected_outside_target_block"
                    ),
                }
            )
            if approved:
                approved_indices.append(index)
        approved_count = int(len(approved_indices))
        result["approved_boundary_rows"] += approved_count
        result["rejected_outside_xy_rows"] += int(
            len(outside_indices) - approved_count
        )
    result["boundary_audit_rows"] = boundary_audit_rows
    result["allowed_layers"] = sorted(allowed)
    result["target_block"] = target
    large_count = max(int(len(frames.get("large", pd.DataFrame()))), 1)
    result["approved_boundary_fraction_of_large"] = (
        float(result["approved_boundary_rows"]) / float(large_count)
    )
    result["status"] = (
        "pass"
        if result["unknown_layer_rows"] == 0
        and result["rejected_outside_xy_rows"] == 0
        and result["approved_boundary_fraction_of_large"]
        <= max_boundary_fraction
        else "fail"
    )
    return result


def patch_vertices(row: pd.Series, geometry_time_scale: float = 1.0) -> list[tuple[float, float, float]]:
    vertex_cols = [f"V{vertex_idx}{axis}" for vertex_idx in range(1, 5) for axis in ("X", "Y", "Z")]
    if all(col in row.index and pd.notna(row.get(col)) for col in vertex_cols):
        return [
            (float(row[f"V{vertex_idx}X"]), float(row[f"V{vertex_idx}Y"]), float(row[f"V{vertex_idx}Z"]))
            for vertex_idx in range(1, 5)
        ]
    if "DipAzimuthDeg" in row.index and pd.notna(row.get("DipAzimuthDeg")):
        azimuth = np.deg2rad(float(row["DipAzimuthDeg"]) % 360.0)
    else:
        azimuth = np.deg2rad(
            orientation.dip_azimuth_from_strike(
                orientation.strike_from_xy_line_angle(float(row["AzimuthDeg"]))
            )
        )
    dip = np.deg2rad(float(np.clip(row["DipDeg"], 1.0, 89.9)))
    half_length = 0.5 * float(row["LengthM"])
    half_height_time = 0.5 * float(row["HeightTimeMs"])
    strike = np.asarray([np.cos(azimuth), -np.sin(azimuth)], dtype=float)
    dip_horizontal = np.asarray([np.sin(azimuth), np.cos(azimuth)], dtype=float)
    horizontal_dip_half = (half_height_time * float(geometry_time_scale)) / max(np.tan(dip), 1.0e-6)
    center_xy = np.asarray([float(row["CenterX"]), float(row["CenterY"])], dtype=float)
    center_t = float(row["CenterTime"])
    corners = []
    for strike_sign, dip_sign in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
        xy = center_xy + strike_sign * half_length * strike + dip_sign * horizontal_dip_half * dip_horizontal
        corners.append((float(xy[0]), float(xy[1]), float(center_t + dip_sign * half_height_time)))
    return corners


def write_vtk(path: Path, df: pd.DataFrame, title: str, geometry_time_scale: float = 1.0) -> None:
    points: list[tuple[float, float, float]] = []
    polygons: list[list[int]] = []
    for _, row in df.iterrows():
        base = len(points)
        points.extend(patch_vertices(row, geometry_time_scale=geometry_time_scale))
        polygons.append([base, base + 1, base + 2, base + 3])
    lines = ["# vtk DataFile Version 3.0", title, "ASCII", "DATASET POLYDATA", f"POINTS {len(points)} float"]
    lines.extend(f"{x:.6f} {y:.6f} {z:.6f}" for x, y, z in points)
    lines.append(f"POLYGONS {len(polygons)} {sum(len(poly)+1 for poly in polygons)}")
    lines.extend(f"{len(poly)} {' '.join(str(idx) for idx in poly)}" for poly in polygons)
    lines.append(f"CELL_DATA {len(polygons)}")
    scalar_cols = [
        ("FractureScaleCode", "int"),
        ("SourceDensity", "float"),
        ("SourceDensityRenderNorm", "float"),
        ("Confidence", "float"),
        ("LengthM", "float"),
        ("HeightTimeMs", "float"),
        ("PatchAreaM2", "float"),
        ("DipAzimuthDeg", "float"),
        ("AzimuthDeg", "float"),
        ("DipDeg", "float"),
    ]
    for col, typ in scalar_cols:
        lines.append(f"SCALARS {col} {typ} 1")
        lines.append("LOOKUP_TABLE default")
        values = np.nan_to_num(pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        if typ == "int":
            lines.extend(str(int(v)) for v in values)
        else:
            lines.extend(f"{float(v):.6f}" for v in values)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = read_json(config_path)
    output_dir = Path(config["output_dir"]).resolve()
    ensure_dir(output_dir)
    paths = output_paths(output_dir)
    small = normalize_input(read_csv_flexible(Path(config["small_dfn_csv"]).resolve()), "small", Path(config["small_dfn_csv"]).resolve())
    medium = normalize_input(read_csv_flexible(Path(config["medium_dfn_csv"]).resolve()), "medium", Path(config["medium_dfn_csv"]).resolve())
    large = normalize_input(read_csv_flexible(Path(config["large_dfn_csv"]).resolve()), "large", Path(config["large_dfn_csv"]).resolve())
    input_qc = taigu_input_qc({"small": small, "medium": medium, "large": large}, config)
    boundary_rows = input_qc.pop("boundary_audit_rows", [])
    pd.DataFrame(boundary_rows).to_csv(
        paths["input_boundary_audit_csv"],
        index=False,
        encoding="utf-8-sig",
    )
    input_qc["boundary_audit_csv"] = str(paths["input_boundary_audit_csv"])
    if input_qc["status"] != "pass":
        raise ValueError(f"Taigu Step7D input QC failed: {input_qc}")
    large_dfn_vtk = Path(str(config["large_dfn_vtk"])).resolve()
    if not large_dfn_vtk.exists():
        raise FileNotFoundError(f"Step7C unified VTK not found: {large_dfn_vtk}")
    original_fault_mesh = extract_geometry_group(
        large_dfn_vtk,
        ORIGINAL_FAULT_GEOMETRY_GROUP_CODE,
    ).triangulate()
    if original_fault_mesh.n_cells <= 0:
        raise RuntimeError("Step7C unified VTK contains no original-fault triangles")
    original_fault_centers = np.asarray(original_fault_mesh.cell_centers().points, dtype=float)
    original_fault_fingerprint = geometry_fingerprint(original_fault_mesh)
    major = pd.concat([medium, large], ignore_index=True)
    small_annotated, small_relation_summary = annotate_small_near_major(
        small,
        major,
        config,
        original_fault_centers=original_fault_centers,
    )
    fused = pd.concat([large, medium, small_annotated], ignore_index=True)
    fused["PatchID"] = [f"fused_multiscale_{idx + 1:06d}" for idx in range(len(fused))]
    fused = add_render_columns(fused)
    fused.to_csv(paths["dfn_csv"], index=False, encoding="utf-8-sig")
    audit_cols = ["PatchID", "FractureScale", "SourceType", "ConstraintLevel", "CenterX", "CenterY", "CenterTime", "LengthM", "HeightTimeMs", "DipAzimuthDeg", "AzimuthDeg", "DipDeg", "PatchAreaM2", "Step7SourceFile"]
    if "StructuralRelation" in fused.columns:
        audit_cols.extend(["StructuralRelation", "NearestMajorPatchID", "NearestMajorScale", "NearestMajorDistanceM"])
    audit = fused[audit_cols].copy()
    audit["Action"] = "keep_multiscale_patch"
    audit.to_csv(paths["audit_csv"], index=False, encoding="utf-8-sig")
    write_vtk_enabled = bool(config.get("write_vtk", True))
    if write_vtk_enabled:
        predicted_vtk = output_dir / ".fused_multiscale_predicted_only_raw_time.vtk"
        write_vtk(predicted_vtk, fused, "step7d_fused_multiscale_predicted_only_raw_time", geometry_time_scale=float(config.get("geometry_time_scale_m_per_ms", 2.0)))
        unified_write = write_unified_dfn_vtk(paths["raw_vtk"], predicted_vtk, large_dfn_vtk)
        predicted_vtk.unlink(missing_ok=True)
        unified_summary = unified_vtk_summary(paths["raw_vtk"])
    else:
        unified_write = {}
        unified_summary = {}
    summary = {
        "status": "pass",
        "config_path": str(config_path),
        "generation_logic": "step7d_large_hard_medium_prior_small_background_fusion",
        "inputs": {
            "small_dfn_csv": str(Path(config["small_dfn_csv"]).resolve()),
            "medium_dfn_csv": str(Path(config["medium_dfn_csv"]).resolve()),
            "large_dfn_csv": str(Path(config["large_dfn_csv"]).resolve()),
            "large_dfn_vtk": str(large_dfn_vtk),
            "original_fault_manifest_csv": str(Path(str(config["original_fault_manifest_csv"])).resolve()) if config.get("original_fault_manifest_csv") else "",
        },
        "outputs": {key: str(value) for key, value in paths.items()},
        "input_counts": {"small": int(len(small)), "medium": int(len(medium)), "large": int(len(large))},
        "small_relation_summary": small_relation_summary,
        "taigu_input_qc": input_qc,
        "patch_count": int(len(fused)),
        "unified_vtk": {**unified_write, **unified_summary},
        "scale_counts": {str(k): int(v) for k, v in fused["FractureScale"].value_counts(dropna=False).items()},
        "source_type_counts": {str(k): int(v) for k, v in fused["SourceType"].value_counts(dropna=False).items()},
        "structural_relation_counts": {str(k): int(v) for k, v in fused["StructuralRelation"].value_counts(dropna=False).items()} if "StructuralRelation" in fused.columns else {},
        "patch_stats": {
            "length_m": finite_stats(fused["LengthM"]),
            "height_time_ms": finite_stats(fused["HeightTimeMs"]),
            "area_m2": finite_stats(fused["PatchAreaM2"]),
            "dip_azimuth_deg": finite_stats(fused["DipAzimuthDeg"]),
            "azimuth_deg": finite_stats(fused["AzimuthDeg"]),
            "dip_deg": finite_stats(fused["DipDeg"]),
        },
        "checks": {
            "has_all_scales": set(fused["FractureScale"].astype(str)).issuperset({"small", "medium", "large"}),
            "csv_exists": paths["dfn_csv"].exists(),
            "raw_vtk_exists": bool(not write_vtk_enabled or paths["raw_vtk"].exists()),
            "audit_exists": paths["audit_csv"].exists(),
            "unified_vtk_has_predicted_and_original_groups": bool(
                not write_vtk_enabled
                or (
                    int(unified_summary.get("predicted_cell_count", -1)) == len(fused)
                    and int(unified_summary.get("original_fault_cell_count", 0)) > 0
                )
            ),
            "original_fault_geometry_preserved": bool(
                not write_vtk_enabled
                or unified_summary.get("original_fault_geometry_fingerprint") == original_fault_fingerprint
            ),
            "original_fault_render_area_uses_predicted_median": bool(
                not write_vtk_enabled
                or unified_write.get("original_fault_render_area_policy")
                == "predicted_patch_area_median_not_physical_triangle_area"
            ),
            "original_fault_manifest_passthrough_exists": bool(config.get("original_fault_manifest_csv") and Path(str(config["original_fault_manifest_csv"])).resolve().exists()),
            "taigu_input_qc_pass": input_qc["status"] == "pass",
        },
    }
    summary["status"] = "pass" if all(bool(v) for v in summary["checks"].values()) else "fail"
    paths["summary_json"].write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[step7d-fused] CSV: {paths['dfn_csv']}", flush=True)
    print(f"[step7d-fused] VTK: {'disabled' if not write_vtk_enabled else paths['raw_vtk']}", flush=True)
    print(f"[step7d-fused] status={summary['status']} patch_count={len(fused)}", flush=True)
    return 0 if summary["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
