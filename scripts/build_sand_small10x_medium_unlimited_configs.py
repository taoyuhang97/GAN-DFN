#!/usr/bin/env python3
"""Build the versioned sand DFN configs for 10x small sampling and no medium cap."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT / "优化阶段二" / "正式主线"
VERSION = "small10x_medium_unlimited_v1"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def build_step7a() -> Path:
    source = (
        FORMAL
        / "step7a_small_scale_dfn/configs/formal_mine_multiscale_flow_v1.json"
    )
    config = copy.deepcopy(read_json(source))
    config["output_dir"] = str(
        FORMAL
        / "output/formal_mine_multiscale_flow_v1"
        / f"step7a_small_scale_{VERSION}"
    )
    config["step7a_fail_fast_patch_count_limit"] = 1_000_000
    for domain_name, scale, cap in (
        ("background", 10.0, None),
        ("medium_damage", 10.0, 1_800_000),
        ("large_damage", 10.0, 900_000),
    ):
        domain = config["small_domain_generation"][domain_name]
        domain["weighted_probability_scale"] = (
            float(domain["weighted_probability_scale"]) * scale
        )
        domain["fail_fast_patch_count_limit"] = 1_000_000
        if cap is not None:
            domain["max_selected_count"] = cap
    target = (
        FORMAL
        / "step7a_small_scale_dfn/configs"
        / f"formal_mine_multiscale_flow_v1_{VERSION}.json"
    )
    write_json(target, config)
    return target


def build_step7b() -> Path:
    source = (
        FORMAL
        / "step7b_multiscale_initial_dfn/configs"
        / "formal_mine_multiscale_flow_v1_medium_count36000_v1.json"
    )
    config = copy.deepcopy(read_json(source))
    config["target_patch_count"] = 0
    config["output_dir"] = str(
        FORMAL
        / "output/formal_mine_multiscale_flow_v1_seg1"
        / f"step7b_medium_unlimited_{VERSION}"
    )
    target = (
        FORMAL
        / "step7b_multiscale_initial_dfn/configs"
        / f"formal_mine_multiscale_flow_v1_medium_unlimited_{VERSION}.json"
    )
    write_json(target, config)
    return target


def build_step7d(step7a_config: Path, step7b_config: Path) -> Path:
    step7a = read_json(step7a_config)
    step7b = read_json(step7b_config)
    source = (
        FORMAL
        / "step7d_multiscale_fused_dfn/configs"
        / "formal_mine_multiscale_flow_v1_seg1.json"
    )
    config = copy.deepcopy(read_json(source))
    config["small_dfn_csv"] = str(
        Path(step7a["output_dir"]) / "small_dfn_patches.csv"
    )
    config["medium_dfn_csv"] = str(
        Path(step7b["output_dir"]) / "medium_dfn_patches.csv"
    )
    config["output_dir"] = str(
        FORMAL
        / "output/formal_mine_multiscale_flow_v1_seg1"
        / f"step7d_fused_{VERSION}"
    )
    target = (
        FORMAL
        / "step7d_multiscale_fused_dfn/configs"
        / f"formal_mine_multiscale_flow_v1_seg1_{VERSION}.json"
    )
    write_json(target, config)
    return target


def build_step8(step7d_config: Path) -> Path:
    step7d = read_json(step7d_config)
    source = (
        FORMAL
        / "step8_dfn_well_correction/configs"
        / "formal_mine_multiscale_flow_v1_seg1_imaging_priority_v2_small_only.json"
    )
    output_dir = (
        FORMAL
        / "output/formal_mine_multiscale_flow_v1_seg1"
        / f"step8_well_correction_{VERSION}"
    )
    step7d_output = Path(step7d["output_dir"])
    config = {
        "_extends": str(source.resolve()),
        "version": f"formal_mine_multiscale_flow_v1_seg1_{VERSION}",
        "initial_dfn_csv": str(
            step7d_output / "fused_multiscale_dfn_patches.csv"
        ),
        "initial_dfn_vtk": str(
            step7d_output / "fused_multiscale_dfn_raw_time.vtk"
        ),
        "initial_dfn_summary_json": str(
            step7d_output / "fused_multiscale_summary.json"
        ),
        "output_dir": str(output_dir),
    }
    target = (
        FORMAL
        / "step8_dfn_well_correction/configs"
        / f"formal_mine_multiscale_flow_v1_seg1_{VERSION}.json"
    )
    write_json(target, config)
    return target


def main() -> None:
    step7a = build_step7a()
    step7b = build_step7b()
    step7d = build_step7d(step7a, step7b)
    step8 = build_step8(step7d)
    for label, path in (
        ("Step7A", step7a),
        ("Step7B", step7b),
        ("Step7D", step7d),
        ("Step8", step8),
    ):
        print(f"{label}: {path}")


if __name__ == "__main__":
    main()
