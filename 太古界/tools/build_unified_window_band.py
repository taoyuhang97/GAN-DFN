#!/usr/bin/env python3
"""Build a single-X-line-band contract and configs for the unified Taigu window."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parents[2]
TAIGU = REPO / "太古界"
DEFAULT_GRID = (
    TAIGU
    / "common/attribute_demo_grid/output/taigu_attribute_grid_quanqu1/attribute_demo_grid.csv"
)
DEFAULT_MAPPING = (
    TAIGU
    / "common/attribute_demo_grid/output/taigu_attribute_grid_quanqu1/attribute_demo_grid_mapping.npz"
)
DEFAULT_HORIZON = (
    TAIGU
    / "common/horizon_contract/output/taigu_attribute_full_horizon_contract_v1/demo_horizon_contract.csv"
)
DEFAULT_OUTPUT_ROOT = TAIGU / "unified_window_smoke/output/xline_ix569_588_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-csv", type=Path, default=DEFAULT_GRID)
    parser.add_argument("--mapping-npz", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--horizon-csv", type=Path, default=DEFAULT_HORIZON)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--x-line-start", type=int, default=569)
    parser.add_argument("--x-line-end", type=int, default=588)
    parser.add_argument("--top-extension-ms", type=float, default=300.0)
    parser.add_argument("--bottom-extension-ms", type=float, default=600.0)
    parser.add_argument("--time-floor-ms", type=float, default=1800.0)
    parser.add_argument("--time-ceiling-ms", type=float, default=4800.0)
    parser.add_argument("--block-x-line-count", type=int, default=20)
    parser.add_argument(
        "--patch-safety-cap",
        type=int,
        default=250000,
        help="Step7A safety cap; use 0 to disable for a full-mine run.",
    )
    return parser.parse_args()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def override(base: dict[str, Any], **values: Any) -> dict[str, Any]:
    out = dict(base)
    out.update(values)
    return out


def main() -> int:
    args = parse_args()
    output_root = args.output_root.resolve()
    data_dir = output_root / "data"
    config_dir = output_root / "configs"
    data_dir.mkdir(parents=True, exist_ok=True)
    config_dir.mkdir(parents=True, exist_ok=True)

    if args.x_line_end < args.x_line_start:
        raise ValueError("x-line end must be greater than or equal to x-line start")

    grid = pd.read_csv(args.grid_csv.resolve(), encoding="utf-8-sig")
    selected = grid[
        grid["IX"].between(int(args.x_line_start), int(args.x_line_end))
    ].copy()
    if selected.empty:
        raise RuntimeError("selected X-line band is empty")
    expected_x_lines = int(args.x_line_end - args.x_line_start + 1)
    if selected["IX"].nunique() != expected_x_lines:
        raise RuntimeError(
            f"selected band has {selected['IX'].nunique()} X-lines, expected {expected_x_lines}"
        )
    selected["IXGlobal"] = selected["IX"].astype(np.int32)
    selected["IX"] = selected["IX"].astype(np.int32) - int(args.x_line_start)
    selected = selected.sort_values(["IX", "IY"]).reset_index(drop=True)
    band_grid_csv = data_dir / "attribute_demo_grid.csv"
    selected.to_csv(band_grid_csv, index=False, encoding="utf-8-sig")

    with np.load(args.mapping_npz.resolve()) as payload:
        mapping = {name: np.asarray(payload[name]) for name in payload.files}
    global_ix = np.asarray(mapping["ix"], dtype=np.int32)
    keep = (global_ix >= int(args.x_line_start)) & (
        global_ix <= int(args.x_line_end)
    )
    if int(keep.sum()) != len(selected):
        raise RuntimeError(
            f"mapping band count {int(keep.sum())} != grid band count {len(selected)}"
        )
    band_mapping: dict[str, np.ndarray] = {}
    for name, values in mapping.items():
        array = np.asarray(values)
        if array.ndim == 1 and len(array) == len(global_ix):
            array = array[keep]
        if name == "ix":
            array = np.asarray(array, dtype=np.int32) - int(args.x_line_start)
        if name == "output_trace_index":
            array = np.arange(len(selected), dtype=np.int64)
        band_mapping[name] = array
    mapping_npz = data_dir / "attribute_demo_grid_mapping.npz"
    np.savez_compressed(mapping_npz, **band_mapping)

    horizon = pd.read_csv(args.horizon_csv.resolve(), encoding="utf-8-sig")
    for column in (
        "TraceIdx",
        "X",
        "Y",
        "IX",
        "IY",
        "TopTimeMs",
        "MidTimeMs",
        "BaseTimeMs",
        "SurfaceValid",
    ):
        horizon[column] = pd.to_numeric(horizon[column], errors="coerce")

    top = horizon["TopTimeMs"].to_numpy(dtype=np.float64)
    mid = horizon["MidTimeMs"].to_numpy(dtype=np.float64)
    base = horizon["BaseTimeMs"].to_numpy(dtype=np.float64)
    original_valid = horizon["SurfaceValid"].fillna(0).astype(bool).to_numpy()
    valid = (
        original_valid
        & np.isfinite(top)
        & np.isfinite(mid)
        & np.isfinite(base)
        & (top < mid)
        & (mid < base)
    )
    top_v = np.maximum(top - float(args.top_extension_ms), float(args.time_floor_ms))
    base_v = np.minimum(base + float(args.bottom_extension_ms), float(args.time_ceiling_ms))
    upper_supp = valid & (top_v < top)
    base_supp = valid & (base < base_v)

    unified = horizon.copy()
    unified["TopVTimeMs"] = top_v.astype(np.float32)
    unified["BaseVTimeMs"] = base_v.astype(np.float32)
    unified["OriginalSurfaceValid"] = original_valid.astype(np.uint8)
    unified["SurfaceValid"] = valid.astype(np.uint8)
    unified["UpperSuppPresent"] = upper_supp.astype(np.uint8)
    unified["UpperPresent"] = valid.astype(np.uint8)
    unified["CrustPresent"] = valid.astype(np.uint8)
    unified["BaseSuppPresent"] = base_supp.astype(np.uint8)
    unified_csv = data_dir / "unified_horizon_contract.csv"
    unified.to_csv(unified_csv, index=False, encoding="utf-8-sig")

    adapter = horizon.copy()
    adapter["OriginalTopTimeMs"] = top.astype(np.float32)
    adapter["OriginalMidTimeMs"] = mid.astype(np.float32)
    adapter["OriginalBaseTimeMs"] = base.astype(np.float32)
    adapter["TopVTimeMs"] = top_v.astype(np.float32)
    adapter["BaseVTimeMs"] = base_v.astype(np.float32)
    adapter["TopTimeMs"] = top_v.astype(np.float32)
    adapter["MidTimeMs"] = mid.astype(np.float32)
    adapter["BaseTimeMs"] = base_v.astype(np.float32)
    adapter["SurfaceValid"] = valid.astype(np.uint8)
    adapter_csv = data_dir / "model_horizon_contract.csv"
    adapter.to_csv(adapter_csv, index=False, encoding="utf-8-sig")

    band_trace_ids = selected["TraceIdx"].to_numpy(dtype=np.int64)
    band_mask = horizon["TraceIdx"].isin(band_trace_ids).to_numpy()
    band_x = horizon.loc[band_mask, "X"].to_numpy(dtype=np.float64)
    target_block = {
        "name": f"taigu_unified_xline_{args.x_line_start}_{args.x_line_end}",
        "x_min": float(band_x.min()),
        "x_max": float(band_x.max()),
        "y_min": float(horizon.loc[band_mask, "Y"].min()),
        "y_max": float(horizon.loc[band_mask, "Y"].max()),
    }

    model_path = (
        TAIGU
        / "step6a_density_volume/output/taigu_step6a_attribute_multilog_v2/models/step6_two_stage_density_models.joblib"
    )
    contract_version = "taigu_step6a_attribute_multilog_v2"
    attribute_paths = {
        "Coherence": "/data/shared/project-oil/wx数据/埕岛太古界/体数据/Chengdao-Taigujie-Eigenstructure Coherence.sgy",
        "AntTrack": "/data/shared/project-oil/wx数据/埕岛太古界/体数据/Chengdao-Taigujie-AntTracking.sgy",
        "CurvatureMax": "/data/shared/project-oil/wx数据/埕岛太古界/体数据/Chengdao-Taigujie-Most Positive Curvature.sgy",
    }
    trace_header = (
        TAIGU
        / "common/attribute_trace_contract/output/taigu_attribute_trace_header_v1/attribute_trace_header.csv"
    )
    normalization = (
        TAIGU
        / "common/attribute_sampling/output/taigu_attribute_contract_v3/attribute_normalization_contract.json"
    )

    step6a_dir = output_root / "step6a"
    step6a_small_dir = output_root / "step6a_small"
    step6b_dir = output_root / "step6b"
    step6c_dir = output_root / "step6c"
    step6d_dir = output_root / "step6d"
    step7a_dir = output_root / "step7a"
    step7b_dir = output_root / "step7b"
    step7c_dir = output_root / "step7c"
    step7d_dir = output_root / "step7d"
    step8_dir = output_root / "step8"

    step6a = {
        "version": "taigu_unified_xline_band_v1",
        "output_dir": str(step6a_dir),
        "model_joblib": str(model_path),
        "demo_grid_csv": str(band_grid_csv),
        "horizon_contract_csv": str(unified_csv),
        "attribute_normalization_contract_json": str(normalization),
        "attribute_normalization_contract_version": "taigu_attribute_contract_v3",
        "trace_header_csv": str(trace_header),
        "attribute_volume_paths": attribute_paths,
        "attribute_invalid_rules": {},
        "attribute_time_origins_ms": {
            "Coherence": 1800.0,
            "AntTrack": 1800.0,
            "CurvatureMax": 1800.0,
        },
        "block_x_line_count": max(int(args.block_x_line_count), 1),
        "sample_interval_ms": 2.0,
        "unified_window_extension": {
            "enabled": True,
            "top_extension_ms": float(args.top_extension_ms),
            "bottom_extension_ms": float(args.bottom_extension_ms),
            "time_floor_ms": float(args.time_floor_ms),
            "time_ceiling_ms": float(args.time_ceiling_ms),
        },
        "horizon_fill_enabled": True,
        "max_horizon_fill_distance_m": 25.0,
        "min_horizon_thickness_ms": 1.0,
    }

    step6a_small = override(
        read_json(
            TAIGU
            / "step6a_density_volume/configs/taigu_step6a_small_background_quanqu1.json"
        ),
        version="taigu_unified_xline_step6a_small_v1",
        model_contract_version=contract_version,
        density_sgy=str(step6a_dir / "predicted_fracture_density.sgy"),
        trace_mapping_npz=str(step6a_dir / "trace_mapping.npz"),
        horizon_contract_table=str(adapter_csv),
        output_dir=str(step6a_small_dir),
    )

    step6b_template = read_json(
        TAIGU
        / "step6b_medium_corridor/configs/taigu_step6b_medium_v7_anttrack_led_quanqu1.json"
    )
    expected_6b_key = """taigu_step6a_attribute_multilog_v2"""
    step6b = override(
        step6b_template,
        version="taigu_unified_xline_step6b_v1",
        input_density_sgy=str(step6a_dir / "predicted_fracture_density.sgy"),
        trace_mapping_npz=str(mapping_npz),
        step6a_trace_mapping_npz=str(step6a_dir / "trace_mapping.npz"),
        horizon_contract_table=str(adapter_csv),
        horizon_contract_csv=str(adapter_csv),
        step6a_prediction_summary_json=str(
            step6a_dir / "prediction_summary.json"
        ),
        expected_step6a_model_contract_version=expected_6b_key,
        output_dir=str(step6b_dir),
    )
    step6b.pop("horizon_windows_npz", None)

    step6c_template = read_json(
        TAIGU
        / "step6c_large_fault/configs/taigu_step6c_large_v3_attribute_v3_quanqu1.json"
    )
    step6c = override(
        step6c_template,
        version="taigu_unified_xline_step6c_v1",
        input_density_sgy=str(step6a_dir / "predicted_fracture_density.sgy"),
        trace_mapping_npz=str(mapping_npz),
        horizon_contract_table=str(adapter_csv),
        output_dir=str(step6c_dir),
    )
    step6c["large_evidence"] = dict(step6c_template["large_evidence"])
    step6c["large_evidence"].update(
        {
            "sample_start_ms": float(args.time_floor_ms),
            "sample_stop_ms": float(args.time_ceiling_ms),
        }
    )

    step6d_template = read_json(
        TAIGU
        / "step6d_multiscale_bundle/configs/taigu_step6d_multiscale_quanqu1.json"
    )
    step6d = override(
        step6d_template,
        version="taigu_unified_xline_step6d_v1",
        model_contract_version=contract_version,
        step6a_dir=str(step6a_small_dir),
        step6b_dir=str(step6b_dir),
        step6c_dir=str(step6c_dir),
        small_score_sgy=str(step6a_small_dir / "small_background_score.sgy"),
        small_qc=str(step6a_small_dir / "small_background_qc.json"),
        input_density_sgy=str(step6a_dir / "predicted_fracture_density.sgy"),
        trace_mapping_npz=str(mapping_npz),
        horizon_contract_table=str(adapter_csv),
        output_dir=str(step6d_dir),
    )

    step7a_template = read_json(
        TAIGU / "step7a_small_scale_dfn/configs/taigu_step7a_quanqu1.json"
    )
    step7a = override(
        step7a_template,
        version="taigu_unified_xline_step7a_v1",
        output_dir=str(step7a_dir),
        density_sgy=str(step6d_dir / "background_small_density.sgy"),
        damage_density_sgy=str(step6d_dir / "large_damage_small_density.sgy"),
        window_code_npz=str(step6a_dir / "window_code.npz"),
        step6a_prediction_summary_json=str(
            step6d_dir / "multiscale_bundle_summary.json"
        ),
        expected_step6a_model_contract_version=contract_version,
        trace_mapping_npz=str(mapping_npz),
        demo_grid_csv=str(band_grid_csv),
        horizon_contract_csv=str(adapter_csv),
        step3_groups_root=str(
            TAIGU
            / "step3_imaging_groups/output/taigu_step3_imaging_multilog_v2/groups"
        ),
        step2_segments_root=str(
            TAIGU / "step2_well_log_segments/output/taigu_step2_multilog_v1"
        ),
    )
    step7a["sampling"] = dict(step7a_template["sampling"])
    if int(args.patch_safety_cap) > 0:
        step7a["sampling"]["safety_max_patch_count"] = int(
            args.patch_safety_cap
        )
    else:
        step7a["sampling"].pop("safety_max_patch_count", None)

    step7b_template = read_json(
        TAIGU
        / "step7b_multiscale_initial_dfn/configs/taigu_step7b_medium_v7_anttrack_led_quanqu1.json"
    )
    step7b = override(
        step7b_template,
        version="taigu_unified_xline_step7b_v1",
        medium_prior_sgy=str(step6b_dir / "medium_corridor_prior.sgy"),
        medium_components_npz=str(
            step6b_dir / "medium_corridor_components.npz"
        ),
        medium_component_summary_csv=str(
            step6b_dir / "medium_corridor_component_summary.csv"
        ),
        step6b_qc_json=str(step6b_dir / "medium_corridor_qc.json"),
        trace_mapping_npz=str(mapping_npz),
        output_dir=str(step7b_dir),
        target_block=target_block,
    )

    step7c_template = read_json(
        TAIGU
        / "step7c_large_fault_dfn/configs/taigu_step7c_large_v3_attribute_v3_quanqu1_seg1.json"
    )
    step7c = override(
        step7c_template,
        large_prior_sgy=str(step6c_dir / "large_fault_prior.sgy"),
        large_prior_components_npz=str(
            step6c_dir / "large_fault_prior_components.npz"
        ),
        large_component_summary_csv=str(
            step6c_dir / "large_fault_component_summary.csv"
        ),
        original_fault_surface_vtk=str(
            step6c_dir / "original_fault_units_demo_raw_time.vtk"
        ),
        original_fault_manifest_csv=str(
            step6c_dir / "original_fault_unit_manifest.csv"
        ),
        fault_patch_overlap_csv=str(
            step6c_dir / "original_fault_rasterization_audit.csv"
        ),
        trace_mapping_npz=str(mapping_npz),
        horizon_contract_table=str(adapter_csv),
        output_dir=str(step7c_dir),
        target_block=target_block,
        time_min_ms=float(args.time_floor_ms),
        time_max_ms=float(args.time_ceiling_ms),
    )

    step7d_template = read_json(
        TAIGU
        / "step7d_multiscale_fused_dfn/configs/taigu_step7d_fused_v1_quanqu1_seg1.json"
    )
    step7d = override(
        step7d_template,
        small_dfn_csv=str(step7a_dir / "fracture_patches_unified.csv"),
        medium_dfn_csv=str(step7b_dir / "medium_dfn_patches_unified.csv"),
        large_dfn_csv=str(step7c_dir / "large_fault_dfn_patches_unified.csv"),
        large_dfn_vtk=str(step7c_dir / "large_fault_dfn_raw_time.vtk"),
        original_fault_manifest_csv=str(
            step7c_dir / "original_fault_unit_manifest.csv"
        ),
        horizon_contract_table=str(unified_csv),
        output_dir=str(step7d_dir),
        target_block=target_block,
        allow_large_boundary_patches=True,
        boundary_center_tolerance_m=100.0,
        require_boundary_geometry_intersects_target=True,
        max_boundary_retained_fraction=0.01,
    )

    step8_template = read_json(
        TAIGU
        / "step8_well_correction/configs/taigu_step8_attribute_multiscale_v1_quanqu1_seg1.json"
    )
    step8 = override(
        step8_template,
        version="taigu_unified_xline_step8_v1",
        initial_dfn_csv=str(step7d_dir / "fused_multiscale_dfn_patches.csv"),
        initial_dfn_vtk=str(step7d_dir / "fused_multiscale_dfn_raw_time.vtk"),
        initial_dfn_summary_json=str(
            step7d_dir / "fused_multiscale_summary.json"
        ),
        original_fault_manifest_csv=str(
            step7c_dir / "original_fault_unit_manifest.csv"
        ),
        fracture_points_csv=str(
            TAIGU
            / "step4_fracture_prediction/output/taigu_step4_multilog_v2/predictions/all_wells_merged_fracture_points.csv"
        ),
        real_well_samples_root=str(
            TAIGU / "step2_well_log_segments/output/taigu_step2_multilog_v1"
        ),
        step3_groups_root=str(
            TAIGU
            / "step3_imaging_groups/output/taigu_step3_imaging_multilog_v2/groups"
        ),
        imaging_control_priority_mode="well_layer",
        imaging_match_keep_all_valid=True,
        imaging_geometry_match_ratio_min=0.95,
        horizon_contract_table=str(unified_csv),
        output_dir=str(step8_dir),
        target_block=target_block,
    )

    configs = {
        "step6a_predict.json": step6a,
        "step6a_small.json": step6a_small,
        "step6b_medium.json": step6b,
        "step6c_large.json": step6c,
        "step6d_bundle.json": step6d,
        "step7a_small.json": step7a,
        "step7b_medium.json": step7b,
        "step7c_large.json": step7c,
        "step7d_fused.json": step7d,
        "step8_well_correction.json": step8,
    }
    for name, payload in configs.items():
        write_json(config_dir / name, payload)

    band_unified = unified.loc[band_mask].copy()
    selected_topv = pd.to_numeric(
        band_unified["TopVTimeMs"], errors="coerce"
    ).dropna()
    selected_basev = pd.to_numeric(
        band_unified["BaseVTimeMs"], errors="coerce"
    ).dropna()
    summary = {
        "status": "pass",
        "x_line_start_global": int(args.x_line_start),
        "x_line_end_global": int(args.x_line_end),
        "x_line_count": expected_x_lines,
        "trace_count": int(len(selected)),
        "coordinate_range": target_block,
        "grid_csv": str(band_grid_csv),
        "mapping_npz": str(mapping_npz),
        "unified_horizon_contract_csv": str(unified_csv),
        "model_horizon_contract_csv": str(adapter_csv),
        "time_axis": {
            "floor_ms": float(args.time_floor_ms),
            "ceiling_ms": float(args.time_ceiling_ms),
            "top_extension_ms": float(args.top_extension_ms),
            "bottom_extension_ms": float(args.bottom_extension_ms),
            "band_topv_min_ms": float(selected_topv.min()),
            "band_basev_max_ms": float(selected_basev.max()),
        },
        "valid_band_trace_count": int(valid[band_mask].sum()),
        "upper_supplement_band_trace_count": int(upper_supp[band_mask].sum()),
        "base_supplement_band_trace_count": int(base_supp[band_mask].sum()),
    }
    write_json(output_root / "prepared_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
