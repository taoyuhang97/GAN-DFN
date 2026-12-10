#!/usr/bin/env python3
"""Export a thinned, enlarged sandstone Step8 DFN as negative-Z VTKs."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy


ROOT = Path(__file__).resolve().parents[1]
STEP8 = ROOT / "优化阶段二/正式主线/output/formal_mine_multiscale_flow_v1_seg1/step8_well_correction_small10x_medium_unlimited_v1"
DEFAULT_OUTPUT = STEP8.parent / "step8_derived_small40pct_size150pct_scale_categories_v2"
SCALE_CODES = {"small": 1, "medium": 2, "large": 3}
FAULT_SCALE_CODE = 4
SCALE_NAMES = {1: "small", 2: "medium", 3: "large", FAULT_SCALE_CODE: "original_fault"}
LAYER_CODES = {"沙三段": 3, "沙四段": 4}
FILES = {
    "all_large_with_original_faults_z_negative.vtk": (None, "large", True),
    "all_medium_z_negative.vtk": (None, "medium", False),
    "all_small_z_negative.vtk": (None, "small", False),
    "all_multiscale_with_original_faults_z_negative.vtk": (None, None, True),
    "sha3_multiscale_z_negative.vtk": ("沙三段", None, False),
    "sha4_multiscale_z_negative.vtk": ("沙四段", None, False),
}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=STEP8)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--small-fraction", type=float, default=0.4)
    parser.add_argument("--size-factor", type=float, default=1.5)
    parser.add_argument("--min-free-gb", type=float, default=3.0)
    parser.add_argument("--replace-derived-output", action="store_true")
    return parser.parse_args()


def read_source(source_dir: Path) -> tuple[pd.DataFrame, vtk.vtkPolyData, np.ndarray, np.ndarray]:
    csv_path = source_dir / "well_corrected_dfn_fracture_patches.csv"
    vtk_path = source_dir / "well_corrected_dfn_raw_time.vtk"
    columns = ["PatchID", "LayerGroup", "FractureScale", "CenterX", "CenterY", "CenterTime", "LengthM", "HeightTimeMs", "HeightM", "PatchArea", "PatchAreaM2", "PatchEquivalentRadiusM", "AzimuthDeg", "DipAzimuthDeg", "DipDeg", "SourceDensity", "Confidence"]
    frame = pd.read_csv(csv_path, usecols=columns, low_memory=False)
    reader = vtk.vtkPolyDataReader()
    reader.SetFileName(str(vtk_path))
    reader.ReadAllScalarsOn()
    reader.Update()
    if reader.GetErrorCode():
        raise RuntimeError(f"cannot read source VTK: {reader.GetErrorCode()}")
    mesh = reader.GetOutput()
    groups = vtk_to_numpy(mesh.GetCellData().GetArray("GeometryGroupCode"))
    predicted_count = len(frame)
    if mesh.GetNumberOfCells() <= predicted_count or not np.all(groups[:predicted_count] == 1) or not np.all(groups[predicted_count:] == 2):
        raise ValueError("source VTK cell order does not match predicted CSV plus original faults")
    offsets = vtk_to_numpy(mesh.GetPolys().GetOffsetsArray())
    connectivity = vtk_to_numpy(mesh.GetPolys().GetConnectivityArray())
    if not np.all(np.diff(offsets[:predicted_count + 1]) == 4) or not np.all(np.diff(offsets[predicted_count:]) == 3):
        raise ValueError("source VTK must contain predicted quads followed by fault triangles")
    if not np.array_equal(connectivity[:predicted_count * 4], np.arange(predicted_count * 4)):
        raise ValueError("predicted VTK points are not uniquely ordered by CSV row")
    if not frame["LayerGroup"].isin(LAYER_CODES).all() or not frame["FractureScale"].isin(SCALE_CODES).all():
        raise ValueError("unexpected layer or scale in Step8 CSV")
    if frame["PatchID"].duplicated().any():
        raise ValueError("duplicate PatchID in Step8 CSV")
    for column in ("LengthM", "HeightTimeMs", "AzimuthDeg", "DipDeg"):
        actual = vtk_to_numpy(mesh.GetCellData().GetArray(column))[:predicted_count]
        if not np.allclose(frame[column].to_numpy(dtype=float), actual, rtol=1e-5, atol=1e-4):
            raise ValueError(f"CSV and VTK do not agree on {column}")
    return frame, mesh, groups, vtk_to_numpy(mesh.GetPoints().GetData())


def choose_small(frame: pd.DataFrame, fraction: float, seed: int, eligible: np.ndarray | None = None) -> np.ndarray:
    if not 0 < fraction <= 1:
        raise ValueError("small fraction must be in (0, 1]")
    selected = frame["FractureScale"].ne("small").to_numpy(copy=True)
    small = frame["FractureScale"].eq("small").to_numpy()
    if eligible is None:
        eligible = np.ones(len(frame), dtype=bool)
    if len(eligible) != len(frame) or not np.all(eligible[~small]):
        raise ValueError("invalid geometry eligibility for predicted patches")
    rng = np.random.default_rng(seed)
    for layer in LAYER_CODES:
        layer_mask = frame["LayerGroup"].eq(layer).to_numpy() & small
        target = round(int(layer_mask.sum()) * fraction)
        candidates = np.flatnonzero(layer_mask & eligible)
        if len(candidates) < target:
            raise ValueError(f"insufficient nondegenerate small patches in {layer}")
        center_x = frame["CenterX"].to_numpy(dtype=float)
        center_y = frame["CenterY"].to_numpy(dtype=float)
        cells = np.column_stack((np.floor(center_x[candidates] / 1000).astype(np.int64), np.floor(center_y[candidates] / 1000).astype(np.int64)))
        _, group_ids = np.unique(cells, axis=0, return_inverse=True)
        counts = np.bincount(group_ids)
        quota = target * counts / len(candidates)
        take = np.floor(quota).astype(int)
        remainders = np.argsort(-(quota - take), kind="stable")
        take[remainders[:target - int(take.sum())]] += 1
        scores = rng.random(len(candidates))
        for group_index, number in enumerate(take):
            members = np.flatnonzero(group_ids == group_index)
            chosen = members[np.argsort(scores[members], kind="stable")[:number]]
            selected[candidates[chosen]] = True
    return selected


def set_cell_array(mesh: vtk.vtkPolyData, name: str, values: np.ndarray) -> None:
    array = numpy_to_vtk(np.ascontiguousarray(values), deep=True)
    array.SetName(name)
    mesh.GetCellData().RemoveArray(name)
    mesh.GetCellData().AddArray(array)


def polygon_areas(vertices: np.ndarray) -> np.ndarray:
    first = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    second = np.cross(vertices[:, 2] - vertices[:, 0], vertices[:, 3] - vertices[:, 0])
    return 0.5 * (np.linalg.norm(first, axis=1) + np.linalg.norm(second, axis=1))


def transform(mesh: vtk.vtkPolyData, frame: pd.DataFrame, points: np.ndarray, factor: float) -> np.ndarray:
    if factor <= 0:
        raise ValueError("size factor must be positive")
    predicted_count = len(frame)
    centers = frame[["CenterX", "CenterY", "CenterTime"]].to_numpy(dtype=float)
    vertices = points[:predicted_count * 4].reshape(predicted_count, 4, 3)
    original_vertices = vertices.copy()
    original_fault_points = points[predicted_count * 4:].copy()
    vertices[:] = centers[:, None, :] + factor * (vertices - centers[:, None, :])
    if not np.allclose(vertices - centers[:, None, :], factor * (original_vertices - centers[:, None, :]), atol=1e-7):
        raise ValueError("predicted vertex scaling failed")
    areas = polygon_areas(vertices)
    if not np.allclose(areas, polygon_areas(original_vertices) * factor * factor, rtol=1e-7, atol=1e-5):
        raise ValueError("geometry area did not scale by the square of size factor")
    points[:, 2] *= -1
    if not np.all(points[:, 2] < 0):
        raise ValueError("output coordinates must have negative Z")
    if not np.array_equal(points[predicted_count * 4:, :2], original_fault_points[:, :2]) or not np.array_equal(points[predicted_count * 4:, 2], -original_fault_points[:, 2]):
        raise ValueError("original fault geometry changed beyond Z sign")
    cell_count = mesh.GetNumberOfCells()
    scale_codes = np.full(cell_count, FAULT_SCALE_CODE, dtype=np.int32)
    layer_codes = vtk_to_numpy(mesh.GetCellData().GetArray("LayerCode")).copy()
    scale_labels = np.full(cell_count, "original_fault", dtype=object)
    for scale, code in SCALE_CODES.items():
        scale_mask = frame["FractureScale"].eq(scale).to_numpy()
        scale_codes[:predicted_count][scale_mask] = code
        scale_labels[:predicted_count][scale_mask] = scale
    layer_codes[:predicted_count] = frame["LayerGroup"].map(LAYER_CODES).to_numpy(dtype=np.int32)
    set_cell_array(mesh, "FractureScaleCode", scale_codes)
    set_cell_array(mesh, "LayerCode", layer_codes)
    mesh.GetCellData().RemoveArray("FractureScaleName")
    scale_name_array = vtk.vtkStringArray()
    scale_name_array.SetName("FractureScaleName")
    scale_name_array.SetNumberOfValues(cell_count)
    for index, value in enumerate(scale_labels):
        scale_name_array.SetValue(index, str(value))
    mesh.GetCellData().AddArray(scale_name_array)
    for name, multiplier in (("LengthM", factor), ("HeightTimeMs", factor)):
        source = mesh.GetCellData().GetArray(name)
        if source is not None:
            values = vtk_to_numpy(source).copy()
            values[:predicted_count] *= multiplier
            set_cell_array(mesh, name, values)
            expected = frame[name].to_numpy(dtype=float) * multiplier
            if not np.allclose(values[:predicted_count], expected, rtol=1e-5, atol=1e-3, equal_nan=True):
                raise ValueError(f"scaled VTK {name} does not match source CSV")
    for name in ("PatchArea", "PatchAreaM2"):
        source = mesh.GetCellData().GetArray(name)
        if source is None:
            raise ValueError(f"missing source VTK area field: {name}")
        values = vtk_to_numpy(source).copy()
        values[:predicted_count] = areas
        set_cell_array(mesh, name, values)
    for name in ("AzimuthDeg", "DipDeg"):
        values = vtk_to_numpy(mesh.GetCellData().GetArray(name))[:predicted_count]
        if not np.allclose(values, frame[name].to_numpy(dtype=float), rtol=1e-5, atol=1e-4):
            raise ValueError(f"orientation changed in {name}")
    return areas


def write_selected_csv(path: Path, frame: pd.DataFrame, selected: np.ndarray, points: np.ndarray, areas: np.ndarray, factor: float) -> None:
    derived = frame.loc[selected].copy().reset_index(drop=True)
    for name, multiplier in (("LengthM", factor), ("HeightTimeMs", factor), ("HeightM", factor), ("PatchEquivalentRadiusM", factor)):
        derived[name] = pd.to_numeric(derived[name], errors="coerce") * multiplier
    derived["PatchArea"] = areas[selected]
    derived["PatchAreaM2"] = areas[selected]
    derived["FractureScaleCode"] = derived["FractureScale"].map(SCALE_CODES)
    derived["LayerCode"] = derived["LayerGroup"].map(LAYER_CODES)
    vertices = points[:len(frame) * 4].reshape(len(frame), 4, 3)[selected]
    for vertex_index in range(4):
        for axis_index, axis in enumerate("XYZ"):
            derived[f"V{vertex_index + 1}{axis}"] = vertices[:, vertex_index, axis_index]
    derived.to_csv(path, index=False)


def extract(mesh: vtk.vtkPolyData, indices: np.ndarray) -> vtk.vtkPolyData:
    selection_ids = numpy_to_vtkIdTypeArray(np.ascontiguousarray(indices, dtype=np.int64), deep=True)
    node = vtk.vtkSelectionNode()
    node.SetFieldType(vtk.vtkSelectionNode.CELL)
    node.SetContentType(vtk.vtkSelectionNode.INDICES)
    node.SetSelectionList(selection_ids)
    selection = vtk.vtkSelection()
    selection.AddNode(node)
    extractor = vtk.vtkExtractSelection()
    extractor.SetInputData(0, mesh)
    extractor.SetInputData(1, selection)
    geometry = vtk.vtkGeometryFilter()
    geometry.SetInputConnection(extractor.GetOutputPort())
    geometry.Update()
    output = vtk.vtkPolyData()
    output.ShallowCopy(geometry.GetOutput())
    return output


def write_vtk(path: Path, mesh: vtk.vtkPolyData) -> None:
    temporary = path.with_suffix(".tmp.vtk")
    writer = vtk.vtkPolyDataWriter()
    writer.SetFileName(str(temporary))
    writer.SetInputData(mesh)
    writer.SetFileTypeToBinary()
    if writer.Write() != 1:
        raise RuntimeError(f"VTK write failed: {path}")
    temporary.replace(path)


def verify_vtk(path: Path, predicted_count: int, fault_count: int, layer: str | None, scale: str | None) -> None:
    reader = vtk.vtkPolyDataReader()
    reader.SetFileName(str(path))
    reader.ReadAllScalarsOn()
    reader.Update()
    if reader.GetErrorCode():
        raise RuntimeError(f"VTK readback failed: {path}")
    mesh = reader.GetOutput()
    if mesh.GetNumberOfCells() != predicted_count + fault_count:
        raise ValueError(f"VTK readback cell count mismatch: {path}")
    if not np.all(vtk_to_numpy(mesh.GetPoints().GetData())[:, 2] < 0):
        raise ValueError(f"VTK readback has nonnegative Z: {path}")
    cells = mesh.GetCellData()
    groups = vtk_to_numpy(cells.GetArray("GeometryGroupCode"))
    scale_codes = vtk_to_numpy(cells.GetArray("FractureScaleCode"))
    layer_codes = vtk_to_numpy(cells.GetArray("LayerCode"))
    if int((groups == 1).sum()) != predicted_count or int((groups == 2).sum()) != fault_count:
        raise ValueError(f"VTK readback geometry groups mismatch: {path}")
    if not np.all(scale_codes[groups == 2] == FAULT_SCALE_CODE):
        raise ValueError(f"original-fault scale code mismatch: {path}")
    scale_name_array = cells.GetAbstractArray("FractureScaleName")
    if scale_name_array is None:
        raise ValueError(f"missing readable fracture scale names: {path}")
    scale_names = np.asarray([scale_name_array.GetValue(index) for index in range(scale_name_array.GetNumberOfValues())])
    expected_names = np.where(groups == 2, "original_fault", np.asarray([SCALE_NAMES.get(int(code), "unknown") for code in scale_codes]))
    if not np.array_equal(scale_names, expected_names):
        raise ValueError(f"readable fracture scale names mismatch: {path}")
    if scale is not None and not np.all(scale_codes[groups == 1] == SCALE_CODES[scale]):
        raise ValueError(f"VTK readback scale mismatch: {path}")
    if layer is not None and not np.all(layer_codes == LAYER_CODES[layer]):
        raise ValueError(f"VTK readback layer mismatch: {path}")
    for name in ("LengthM", "HeightTimeMs", "PatchArea", "PatchAreaM2", "AzimuthDeg", "DipDeg"):
        values = vtk_to_numpy(cells.GetArray(name))[groups == 1]
        if not np.isfinite(values).all():
            raise ValueError(f"VTK readback nonfinite {name}: {path}")
    if not np.allclose(
        vtk_to_numpy(cells.GetArray("PatchArea"))[groups == 1],
        vtk_to_numpy(cells.GetArray("PatchAreaM2"))[groups == 1],
        rtol=1e-7,
        atol=1e-5,
    ):
        raise ValueError(f"VTK readback area fields disagree: {path}")


def main() -> None:
    args = arguments()
    source_dir = args.source_dir.resolve()
    output_dir = args.output_dir.resolve()
    if source_dir == output_dir or source_dir in output_dir.parents:
        raise ValueError("output must not overwrite source files")
    if output_dir.exists():
        existing = {path.name for path in output_dir.iterdir()}
        partial = {"derivation_config.json", "patch_derivation_audit.csv", "derived_dfn_fracture_patches.csv"}
        if existing and not args.replace_derived_output and (existing - partial or (output_dir / "derivation_summary.json").exists()):
            raise FileExistsError(f"derived output directory contains completed or unexpected files: {output_dir}")
        if existing and args.replace_derived_output:
            existing_config = json.loads((output_dir / "derivation_config.json").read_text(encoding="utf-8"))
            if existing_config["source_dir"] != str(source_dir) or existing_config["output_dir"] != str(output_dir):
                raise ValueError("existing derived directory has different source or output")
    free_gb = shutil.disk_usage(output_dir.parent).free / 1e9
    if free_gb < args.min_free_gb:
        raise RuntimeError(f"free disk {free_gb:.2f} GB is below required {args.min_free_gb:.2f} GB")
    frame, mesh, groups, points = read_source(source_dir)
    original_fault_count = int((groups == 2).sum())
    source_areas = polygon_areas(points[:len(frame) * 4].reshape(len(frame), 4, 3))
    eligible = source_areas > 1e-8
    if not np.all(eligible[frame["FractureScale"].ne("small").to_numpy()]):
        raise ValueError("medium or large source contains degenerate geometry")
    selected = choose_small(frame, args.small_fraction, args.seed, eligible)
    selected_frame = frame.loc[selected].copy()
    expected = {scale: int(selected_frame["FractureScale"].eq(scale).sum()) for scale in SCALE_CODES}
    print(f"selected {expected}, original_faults={original_fault_count}, excluded_degenerate_source={int((~eligible).sum())}", flush=True)
    areas = transform(mesh, frame, points, args.size_factor)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "seed": args.seed,
        "small_fraction": args.small_fraction,
        "size_factor": args.size_factor,
        "small_sampling": "fixed-seed per-layer 1 km XY grid quotas; all small patches share the same selection rule",
        "degenerate_source_rule": "exclude zero-area small patches before sampling, while preserving per-layer quotas",
        "coordinate_rule": "negative raw TWT (Z=-TIME), no vertical compression",
        "original_fault_rule": "retain source triangles and attributes; flip Z only",
    }
    (output_dir / "derivation_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    audit = frame[["PatchID", "LayerGroup", "FractureScale"]].copy()
    audit["Selected"] = selected.astype(np.int8)
    audit.to_csv(output_dir / "patch_derivation_audit.csv", index=False)
    selected_csv = output_dir / "derived_dfn_fracture_patches.csv"
    write_selected_csv(selected_csv, frame, selected, points, areas, args.size_factor)
    fault_indices = np.arange(len(frame), mesh.GetNumberOfCells(), dtype=np.int64)
    files = {}
    for filename, (layer, scale, include_faults) in FILES.items():
        mask = selected.copy()
        if layer is not None:
            mask &= frame["LayerGroup"].eq(layer).to_numpy()
        if scale is not None:
            mask &= frame["FractureScale"].eq(scale).to_numpy()
        indices = np.flatnonzero(mask).astype(np.int64)
        if include_faults:
            indices = np.concatenate((indices, fault_indices))
        derived = extract(mesh, indices)
        if derived.GetNumberOfCells() != len(indices):
            raise ValueError(f"cell count mismatch: {filename}")
        if not np.all(vtk_to_numpy(derived.GetPoints().GetData())[:, 2] < 0):
            raise ValueError(f"nonnegative Z in {filename}")
        output_groups = vtk_to_numpy(derived.GetCellData().GetArray("GeometryGroupCode"))
        output_scales = vtk_to_numpy(derived.GetCellData().GetArray("FractureScaleCode"))
        if int((output_groups == 2).sum()) != (original_fault_count if include_faults else 0):
            raise ValueError(f"original fault count mismatch in {filename}")
        if scale is not None and not np.all(output_scales[output_groups == 1] == SCALE_CODES[scale]):
            raise ValueError(f"scale mismatch in {filename}")
        if layer is not None:
            output_layers = vtk_to_numpy(derived.GetCellData().GetArray("LayerCode"))
            if not np.all(output_layers == LAYER_CODES[layer]):
                raise ValueError(f"layer mismatch in {filename}")
        output_path = output_dir / filename
        write_vtk(output_path, derived)
        verify_vtk(output_path, int(mask.sum()), original_fault_count if include_faults else 0, layer, scale)
        files[filename] = {"cells": int(len(indices)), "predicted": int(mask.sum()), "original_faults": original_fault_count if include_faults else 0, "bytes": output_path.stat().st_size}
        print(f"wrote {filename}: {len(indices)} cells", flush=True)
    summary = {
        "status": "pass",
        "source_csv": str(source_dir / "well_corrected_dfn_fracture_patches.csv"),
        "source_vtk": str(source_dir / "well_corrected_dfn_raw_time.vtk"),
        "seed": args.seed,
        "small_fraction": args.small_fraction,
        "size_factor": args.size_factor,
        "z_rule": "Z_new = -Z_source after isotropic predicted-patch enlargement; original faults only flipped",
        "area_rule": "PatchArea and PatchAreaM2 recomputed from enlarged 3D vertices using source Step8 XYZ/time coordinate convention",
        "scale_codes": SCALE_CODES,
        "original_fault_scale_code": FAULT_SCALE_CODE,
        "scale_names": SCALE_NAMES,
        "layer_codes": LAYER_CODES,
        "input_predicted": len(frame),
        "output_predicted": int(selected.sum()),
        "output_by_scale": expected,
        "output_by_layer_and_scale": {layer: {scale: int(((selected_frame["LayerGroup"] == layer) & (selected_frame["FractureScale"] == scale)).sum()) for scale in SCALE_CODES} for layer in LAYER_CODES},
        "original_faults": original_fault_count,
        "excluded_degenerate_source": int((~eligible).sum()),
        "derived_csv": str(selected_csv),
        "files": files,
        "free_gb_after": shutil.disk_usage(output_dir).free / 1e9,
    }
    (output_dir / "derivation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_dir / "README.md").write_text(
        "# 砂砾岩 Step8 派生 VTK\n\n"
        "以 derivation_config.json 所列正式 Step8 为输入；小尺度抽稀至各层原数量的 40%，"
        "中、大尺度数量不变。预测裂缝的实际顶点围绕原中心按 1.5 倍缩放，"
        "长度、高度同步乘 1.5，PatchArea 与 PatchAreaM2 按新顶点重新计算。"
        "原始断层三角面只在两个标明 with_original_faults 的整体文件中出现。\n\n"
        "所有 VTK 使用 Z=-TWT(ms)，未作纵轴除以 5 或其他压缩。"
        "面几何翻转后，VTK 中沿用源数据的 AzimuthDeg、DipDeg 作为地质属性；"
        "若从负 Z 几何重新计算倾向，应先恢复正 TWT 坐标。"
        "FractureScaleCode: 1=small, 2=medium, 3=large, 4=original_fault；"
        "FractureScaleName 为可读类别字段；"
        "LayerCode: 3=沙三段, 4=沙四段。"
        "本目录是展示/分析派生，不替代正式 Step8。\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": "pass", "output": str(output_dir), "files": files}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
