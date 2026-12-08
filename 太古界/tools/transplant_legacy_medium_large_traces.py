#!/usr/bin/env python3
"""Transplant preserved legacy section traces into a new DFN VTK."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--legacy-intersections", type=Path, required=True)
    p.add_argument("--current-vtk", type=Path, required=True)
    p.add_argument("--well-segments-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--trace-thickness-m", type=float, default=1.0)
    p.add_argument("--small-supplement-csv", type=Path)
    return p


def load_well_track(directory: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(directory.glob("*.csv")):
        frame = pd.read_csv(path, usecols=["X", "Y", "TIME"], low_memory=False)
        for column in ("X", "Y", "TIME"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frames.append(frame.dropna())
    track = pd.concat(frames, ignore_index=True)
    return (
        track.sort_values("TIME")
        .drop_duplicates("TIME")
        .reset_index(drop=True)
    )


def trace_quad(
    row,
    track: pd.DataFrame,
    thickness_m: float,
) -> list[tuple[float, float, float]] | None:
    projection = str(row.projection).upper()
    z1 = float(row.z1)
    z2 = float(row.z2)
    center_time = 0.5 * (z1 + z2)
    well_x = float(np.interp(center_time, track["TIME"], track["X"]))
    well_y = float(np.interp(center_time, track["TIME"], track["Y"]))
    half = 0.5 * float(thickness_m)
    if projection == "XZ":
        h1 = float(row.h1)
        h2 = float(row.h2)
        return [
            (h1, well_y - half, z1),
            (h2, well_y - half, z2),
            (h2, well_y + half, z2),
            (h1, well_y + half, z1),
        ]
    if projection == "YZ":
        h1 = float(row.h1)
        h2 = float(row.h2)
        return [
            (well_x - half, h1, z1),
            (well_x - half, h2, z2),
            (well_x + half, h2, z2),
            (well_x + half, h1, z1),
        ]
    return None


def write_polydata(
    path: Path,
    rows: pd.DataFrame,
    track: pd.DataFrame,
    thickness_m: float,
) -> vtk.vtkPolyData:
    points = vtk.vtkPoints()
    polygons = vtk.vtkCellArray()
    scale_values: list[str] = []
    layer_values: list[str] = []
    projection_values: list[str] = []
    source_values: list[str] = []
    for row in rows.itertuples(index=False):
        vertices = trace_quad(row, track, thickness_m)
        if vertices is None:
            continue
        start = points.InsertNextPoint(*vertices[0])
        points.InsertNextPoint(*vertices[1])
        points.InsertNextPoint(*vertices[2])
        points.InsertNextPoint(*vertices[3])
        polygons.InsertNextCell(4)
        for offset in range(4):
            polygons.InsertCellPoint(start + offset)
        scale_values.append(str(row.scale))
        layer_values.append(str(row.layer))
        projection_values.append(str(row.projection))
        source_values.append("legacy_no_extension_section_trace")
    data = vtk.vtkPolyData()
    data.SetPoints(points)
    data.SetPolys(polygons)

    def add_string_array(name: str, values: list[str]) -> None:
        array = vtk.vtkStringArray()
        array.SetName(name)
        for value in values:
            array.InsertNextValue(value)
        data.GetCellData().AddArray(array)

    add_string_array("FractureScale", scale_values)
    add_string_array("LayerGroup", layer_values)
    add_string_array("LegacyDisplayProjection", projection_values)
    add_string_array("SourceType", source_values)
    writer = vtk.vtkDataSetWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(data)
    writer.SetFileTypeToBinary()
    writer.Write()
    return data


def write_patch_polydata(
    path: Path,
    rows: pd.DataFrame,
) -> vtk.vtkPolyData:
    points = vtk.vtkPoints()
    polygons = vtk.vtkCellArray()
    for row in rows.itertuples(index=False):
        start = points.InsertNextPoint(row.V1X, row.V1Y, row.V1Z)
        points.InsertNextPoint(row.V2X, row.V2Y, row.V2Z)
        points.InsertNextPoint(row.V3X, row.V3Y, row.V3Z)
        points.InsertNextPoint(row.V4X, row.V4Y, row.V4Z)
        polygons.InsertNextCell(4)
        for offset in range(4):
            polygons.InsertCellPoint(start + offset)
    data = vtk.vtkPolyData()
    data.SetPoints(points)
    data.SetPolys(polygons)
    writer = vtk.vtkDataSetWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(data)
    writer.SetFileTypeToBinary()
    writer.Write()
    return data


def append_geometry_polydata(
    current: vtk.vtkPolyData,
    addition: vtk.vtkPolyData,
    addition_rows: pd.DataFrame,
    *,
    legacy_no_extension: bool,
    small_density_supplement: bool,
) -> vtk.vtkPolyData:
    """Append geometry while preserving and extending current cell arrays."""

    current_cell_count = int(current.GetNumberOfCells())
    addition_cell_count = int(addition.GetNumberOfCells())
    combined = vtk.vtkPolyData()
    combined.DeepCopy(current)

    current_points = current.GetPoints()
    point_count = int(current_points.GetNumberOfPoints())
    combined_points = combined.GetPoints()
    addition_points = addition.GetPoints()
    for index in range(int(addition_points.GetNumberOfPoints())):
        combined_points.InsertNextPoint(addition_points.GetPoint(index))

    combined_polys = combined.GetPolys()
    addition_polys = addition.GetPolys()
    addition_polys.InitTraversal()
    id_list = vtk.vtkIdList()
    while addition_polys.GetNextCell(id_list):
        combined_polys.InsertNextCell(id_list.GetNumberOfIds())
        for index in range(id_list.GetNumberOfIds()):
            combined_polys.InsertCellPoint(
                point_count + int(id_list.GetId(index))
            )

    layer_codes = {
        "上部复合层": 1,
        "太古界风化壳": 2,
        "上部补充层": 3,
        "基底以下补充层": 4,
    }
    layer_values = (
        addition_rows["layer"]
        if "layer" in addition_rows.columns
        else addition_rows["LayerGroup"]
    )
    projection_values = (
        addition_rows["projection"]
        if "projection" in addition_rows.columns
        else pd.Series("", index=addition_rows.index)
    )
    default_tail = {
        "LayerCode": np.asarray(
            [layer_codes.get(str(value), -1) for value in layer_values],
            dtype=np.int32,
        ),
        "GeometryGroupCode": np.ones(addition_cell_count, dtype=np.int32),
        "OriginalFaultFlag": np.zeros(addition_cell_count, dtype=np.int32),
        "IsWellControlPatch": np.zeros(addition_cell_count, dtype=np.int32),
        "FractureScaleCode": np.full(addition_cell_count, -1, dtype=np.int32),
        "LegacyNoExtension": np.full(
            addition_cell_count,
            1 if legacy_no_extension else 0,
            dtype=np.int32,
        ),
        "LegacyProjectionCode": np.asarray(
            [
                1 if str(value).upper() == "XZ" else 2
                if str(value).strip()
                else 0
                for value in projection_values
            ],
            dtype=np.int32,
        ),
        "SmallDensitySupplement": np.full(
            addition_cell_count,
            1 if small_density_supplement else 0,
            dtype=np.int32,
        ),
    }
    original_arrays = combined.GetCellData()
    array_names = [
        original_arrays.GetArrayName(index)
        for index in range(original_arrays.GetNumberOfArrays())
    ]
    array_values: dict[str, np.ndarray] = {}
    for name in array_names:
        old_array = original_arrays.GetArray(name)
        values = vtk_to_numpy(old_array)
        if name in default_tail:
            tail = np.asarray(default_tail[name], dtype=values.dtype)
        else:
            tail_shape = (addition_cell_count,) + values.shape[1:]
            fill_value = -1 if np.issubdtype(values.dtype, np.integer) else 0.0
            tail = np.full(tail_shape, fill_value, dtype=values.dtype)
        array_values[name] = np.concatenate([values, tail], axis=0)
    array_values.setdefault(
        "LegacyNoExtension",
        np.concatenate(
            [
                np.zeros(current_cell_count, dtype=np.int32),
                default_tail["LegacyNoExtension"],
            ]
        ),
    )
    array_values.setdefault(
        "LegacyProjectionCode",
        np.concatenate(
            [
                np.zeros(current_cell_count, dtype=np.int32),
                default_tail["LegacyProjectionCode"],
            ]
        ),
    )
    array_values.setdefault(
        "SmallDensitySupplement",
        np.concatenate(
            [
                np.zeros(current_cell_count, dtype=np.int32),
                default_tail["SmallDensitySupplement"],
            ]
        ),
    )
    combined.GetCellData().Initialize()
    for name, values in array_values.items():
        array = numpy_to_vtk(
            np.ascontiguousarray(values),
            deep=True,
        )
        array.SetName(name)
        combined.GetCellData().AddArray(array)
    combined.Modified()
    return combined


def main() -> int:
    args = parser().parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    legacy = pd.read_csv(
        args.legacy_intersections,
        encoding="utf-8-sig",
        low_memory=False,
    )
    legacy = legacy[
        legacy["scale"].astype(str).str.lower().isin(("medium", "large"))
    ].copy()
    for column in ("h1", "z1", "h2", "z2"):
        legacy[column] = pd.to_numeric(legacy[column], errors="coerce")
    legacy = legacy.dropna(subset=["h1", "z1", "h2", "z2"]).reset_index(
        drop=True
    )
    track = load_well_track(args.well_segments_dir.resolve())
    legacy_intersections_path = (
        output_dir / "legacy_medium_large_intersections.csv"
    )
    legacy.to_csv(
        legacy_intersections_path,
        index=False,
        encoding="utf-8-sig",
    )
    legacy_path = output_dir / "legacy_medium_large_patches.csv"
    rows = []
    for index, row in legacy.iterrows():
        neighbors = trace_quad(row, track, float(args.trace_thickness_m))
        if neighbors is None:
            continue
        rows.append(
            {
                "PatchID": f"legacy_noext_{index:05d}",
                "LayerGroup": str(row.layer),
                "FractureScale": str(row.scale).lower(),
                "LegacyDisplayProjection": str(row.projection).upper(),
                "SourceType": "legacy_no_extension_section_trace",
                "CenterX": float(np.mean([point[0] for point in neighbors])),
                "CenterY": float(np.mean([point[1] for point in neighbors])),
                "CenterTime": float(np.mean([point[2] for point in neighbors])),
                "V1X": neighbors[0][0],
                "V1Y": neighbors[0][1],
                "V1Z": neighbors[0][2],
                "V2X": neighbors[1][0],
                "V2Y": neighbors[1][1],
                "V2Z": neighbors[1][2],
                "V3X": neighbors[2][0],
                "V3Y": neighbors[2][1],
                "V3Z": neighbors[2][2],
                "V4X": neighbors[3][0],
                "V4Y": neighbors[3][1],
                "V4Z": neighbors[3][2],
            }
        )
    legacy_patches = pd.DataFrame(rows)
    legacy_patches.to_csv(legacy_path, index=False, encoding="utf-8-sig")

    legacy_vtk_path = output_dir / "legacy_medium_large_raw_time.vtk"
    legacy_data = write_polydata(
        legacy_vtk_path,
        legacy,
        track,
        float(args.trace_thickness_m),
    )

    reader = vtk.vtkDataSetReader()
    reader.SetFileName(str(args.current_vtk.resolve()))
    reader.ReadAllScalarsOn()
    reader.ReadAllVectorsOn()
    reader.ReadAllNormalsOn()
    reader.ReadAllTCoordsOn()
    reader.ReadAllFieldsOn()
    reader.Update()
    current = reader.GetOutput()
    combined = append_geometry_polydata(
        current,
        legacy_data,
        legacy,
        legacy_no_extension=True,
        small_density_supplement=False,
    )
    supplement_vtk_path = None
    supplement_count = 0
    if args.small_supplement_csv is not None:
        supplement = pd.read_csv(
            args.small_supplement_csv.resolve(),
            encoding="utf-8-sig",
            low_memory=False,
        )
        supplement = supplement.dropna(
            subset=["V1X", "V1Y", "V1Z", "V2X", "V2Y", "V2Z",
                    "V3X", "V3Y", "V3Z", "V4X", "V4Y", "V4Z"]
        ).reset_index(drop=True)
        supplement_vtk_path = output_dir / "small_density_supplement_raw_time.vtk"
        supplement_data = write_patch_polydata(
            supplement_vtk_path,
            supplement,
        )
        combined = append_geometry_polydata(
            combined,
            supplement_data,
            supplement,
            legacy_no_extension=False,
            small_density_supplement=True,
        )
        supplement_count = int(len(supplement))
    combined_path = (
        output_dir / "well_corrected_dfn_with_legacy_medium_large_small2x_raw_time.vtk"
    )
    writer = vtk.vtkDataSetWriter()
    writer.SetFileName(str(combined_path))
    writer.SetInputData(combined)
    writer.SetFileTypeToBinary()
    writer.Write()

    summary = {
        "status": "pass",
        "legacy_intersections": str(args.legacy_intersections.resolve()),
        "current_vtk": str(args.current_vtk.resolve()),
        "legacy_trace_count": int(len(legacy)),
        "legacy_patch_count": int(len(legacy_patches)),
        "legacy_scale_counts": {
            str(key): int(value)
            for key, value in legacy["scale"].value_counts().items()
        },
        "legacy_projection_counts": {
            str(key): int(value)
            for key, value in legacy["projection"].value_counts().items()
        },
        "trace_thickness_m": float(args.trace_thickness_m),
        "legacy_only_vtk": str(legacy_vtk_path),
        "legacy_intersections_csv": str(legacy_intersections_path),
        "legacy_patch_csv": str(legacy_path),
        "combined_vtk": str(combined_path),
        "combined_vtk_cells": int(combined.GetNumberOfCells()),
        "small_supplement_csv": (
            str(args.small_supplement_csv.resolve())
            if args.small_supplement_csv is not None
            else None
        ),
        "small_supplement_vtk": (
            str(supplement_vtk_path) if supplement_vtk_path is not None else None
        ),
        "small_supplement_count": supplement_count,
        "note": (
            "The original legacy 3D patch CSV was deleted. These polygons "
            "preserve the actual legacy XZ/YZ section traces by extruding "
            "each trace into a narrow 3D patch."
        ),
    }
    summary_path = output_dir / "legacy_medium_large_transplant_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"[legacy-transplant] traces={len(legacy)} "
        f"combined_cells={combined.GetNumberOfCells()}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
