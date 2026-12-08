#!/usr/bin/env python3
"""Build a display-only well track extending to the top of a large section."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("sand", "taigu"), required=True)
    p.add_argument("--top-time-ms", type=float, required=True)
    p.add_argument("--output-csv", type=Path, required=True)
    p.add_argument("--output-summary", type=Path, required=True)
    p.add_argument("--target-track", type=Path, action="append", required=True)
    p.add_argument("--deviation-file", type=Path, required=True)
    p.add_argument("--time-depth-file", type=Path)
    p.add_argument("--time-step-ms", type=float, default=0.25)
    return p


def read_numeric_table(path: Path, minimum_columns: int) -> np.ndarray:
    rows: list[list[float]] = []
    with path.open("r", encoding="latin1", errors="replace") as handle:
        for line in handle:
            if not line or line.lstrip().startswith("#"):
                continue
            parts = line.replace("\ufffd", "").split()
            values: list[float] = []
            for part in parts:
                try:
                    values.append(float(part))
                except ValueError:
                    continue
            if len(values) < minimum_columns:
                continue
            rows.append(values[:minimum_columns])
    if not rows:
        raise RuntimeError(f"no numeric rows found in {path}")
    return np.asarray(rows, dtype=np.float64)


def load_target_tracks(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
        required = {"TIME", "X", "Y"}
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"{path} missing columns {missing}")
        keep = ["TIME", "X", "Y"]
        if "MD" in frame.columns:
            keep.append("MD")
        elif "DEPT" in frame.columns:
            frame = frame.rename(columns={"DEPT": "MD"})
            keep.append("MD")
        work = frame[keep].copy()
        for column in keep:
            work[column] = pd.to_numeric(work[column], errors="coerce")
        frames.append(work.dropna(subset=keep))
    track = pd.concat(frames, ignore_index=True)
    return (
        track.sort_values("TIME")
        .drop_duplicates("TIME")
        .reset_index(drop=True)
    )


def extrapolate_linear(
    query: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    keep = np.concatenate([[True], np.diff(x) > 0.0])
    x = x[keep]
    y = y[keep]
    if len(x) < 2:
        raise ValueError("track needs at least two finite anchors")
    result = np.interp(query, x, y)
    low = query < x[0]
    high = query > x[-1]
    if low.any():
        slope = (y[1] - y[0]) / (x[1] - x[0])
        result[low] = y[0] + (query[low] - x[0]) * slope
    if high.any():
        slope = (y[-1] - y[-2]) / (x[-1] - x[-2])
        result[high] = y[-1] + (query[high] - x[-1]) * slope
    return result


def build_sand_track(
    target: pd.DataFrame,
    deviation_path: Path,
    time_depth_path: Path,
    *,
    top_time_ms: float,
    time_step_ms: float,
) -> tuple[pd.DataFrame, dict[str, object]]:
    deviation = read_numeric_table(deviation_path, 8)
    deviation_md = deviation[:, 0]
    deviation_x = deviation[:, 2]
    deviation_y = deviation[:, 3]
    depth = read_numeric_table(time_depth_path, 5)
    depth_time = depth[:, 0]
    depth_md = depth[:, 3]
    shallow = np.argsort(depth_time)[:50]
    shallow_time = depth_time[shallow]
    shallow_md = depth_md[shallow]
    md_time_coef = np.polyfit(shallow_time, shallow_md, 1)
    target_top_time = float(target["TIME"].min())
    times = np.arange(
        float(top_time_ms),
        target_top_time,
        max(float(time_step_ms), 1.0e-6),
    )
    if times.size == 0 or times[-1] < target_top_time:
        times = np.append(times, target_top_time)
    if "MD" not in target.columns:
        raise ValueError("sand display track needs MD or DEPT in target track")
    target_top_md = float(
        target.loc[target["TIME"].idxmin(), "MD"]
    )
    md = target_top_md - float(md_time_coef[0]) * (
        target_top_time - times
    )
    x = extrapolate_linear(md, deviation_md, deviation_x)
    y = extrapolate_linear(md, deviation_md, deviation_y)
    extension = pd.DataFrame(
        {
            "TIME": times,
            "MD": md,
            "X": x,
            "Y": y,
            "TrackSource": "upper_deviation_plus_extrapolated_time_depth",
        }
    )
    full = pd.concat(
        [
            extension,
            target.assign(TrackSource="target_log_track"),
        ],
        ignore_index=True,
        sort=False,
    )
    full = (
        full.sort_values("TIME")
        .drop_duplicates("TIME")
        .reset_index(drop=True)
    )
    return full, {
        "time_depth_anchor_count": 50,
        "time_depth_md_per_ms": float(md_time_coef[0]),
        "top_md_m": float(md[0]),
        "target_top_md_m": target_top_md,
    }


def integrated_offsets(
    md: np.ndarray,
    inc_deg: np.ndarray,
    azi_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    dm = np.diff(md)
    inc = np.deg2rad(0.5 * (inc_deg[:-1] + inc_deg[1:]))
    azi = np.deg2rad(0.5 * (azi_deg[:-1] + azi_deg[1:]))
    dx = np.concatenate([[0.0], np.cumsum(dm * np.sin(inc) * np.sin(azi))])
    dy = np.concatenate([[0.0], np.cumsum(dm * np.sin(inc) * np.cos(azi))])
    return dx, dy


def build_taigu_track(
    target: pd.DataFrame,
    deviation_path: Path,
    *,
    top_time_ms: float,
    time_step_ms: float,
) -> tuple[pd.DataFrame, dict[str, object]]:
    if "MD" not in target.columns:
        raise ValueError("Taigu display track needs MD in target track")
    dev = read_numeric_table(deviation_path, 10)
    dev_md = dev[:, 0]
    anchor = target.sort_values("TIME").iloc[0]
    anchor_md = float(anchor["MD"])
    anchor_x = float(anchor["X"])
    anchor_y = float(anchor["Y"])
    target_top_time = float(target["TIME"].min())
    local = target[
        target["TIME"] <= target_top_time + 200.0
    ].sort_values("TIME")
    md_time_coef = np.polyfit(
        local["TIME"].to_numpy(dtype=np.float64),
        local["MD"].to_numpy(dtype=np.float64),
        1,
    )
    x_time_coef = np.polyfit(
        local["TIME"].to_numpy(dtype=np.float64),
        local["X"].to_numpy(dtype=np.float64),
        1,
    )
    y_time_coef = np.polyfit(
        local["TIME"].to_numpy(dtype=np.float64),
        local["Y"].to_numpy(dtype=np.float64),
        1,
    )
    times = np.arange(
        float(top_time_ms),
        target_top_time,
        max(float(time_step_ms), 1.0e-6),
    )
    if times.size == 0 or times[-1] < target_top_time:
        times = np.append(times, target_top_time)
    md = anchor_md - float(md_time_coef[0]) * (
        target_top_time - times
    )
    # The shallow DEV/AZIM channel contains run-boundary reversals around
    # MD 3575-3675 and is unsuitable for direct integration. Continue the
    # trusted shallow target-track tangent instead.
    x = anchor_x + float(x_time_coef[0]) * (
        times - target_top_time
    )
    y = anchor_y + float(y_time_coef[0]) * (
        times - target_top_time
    )
    extension = pd.DataFrame(
        {
            "TIME": times,
            "MD": md,
            "X": x,
            "Y": y,
            "TrackSource": "upper_local_tangent_plus_extrapolated_time_depth",
        }
    )
    full = pd.concat(
        [
            extension,
            target.assign(TrackSource="target_log_track"),
        ],
        ignore_index=True,
        sort=False,
    )
    full = (
        full.sort_values("TIME")
        .drop_duplicates("TIME")
        .reset_index(drop=True)
    )
    return full, {
        "deviation_md_range_m": [float(dev_md.min()), float(dev_md.max())],
        "deviation_raw_integration_used": False,
        "anchor_md_m": anchor_md,
        "anchor_xy_m": [anchor_x, anchor_y],
        "local_tangent_window_ms": 200.0,
        "local_tangent_x_m_per_ms": float(x_time_coef[0]),
        "local_tangent_y_m_per_ms": float(y_time_coef[0]),
        "time_depth_anchor_ms": 200.0,
        "time_depth_md_per_ms": float(md_time_coef[0]),
        "top_md_m": float(md[0]),
    }


def main() -> int:
    args = parser().parse_args()
    target = load_target_tracks(args.target_track)
    if args.mode == "sand":
        if args.time_depth_file is None:
            raise ValueError("--time-depth-file is required for sand mode")
        display, details = build_sand_track(
            target,
            args.deviation_file.resolve(),
            args.time_depth_file.resolve(),
            top_time_ms=float(args.top_time_ms),
            time_step_ms=float(args.time_step_ms),
        )
    else:
        display, details = build_taigu_track(
            target,
            args.deviation_file.resolve(),
            top_time_ms=float(args.top_time_ms),
            time_step_ms=float(args.time_step_ms),
        )
    output = args.output_csv.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    display.to_csv(output, index=False, encoding="utf-8-sig")
    summary = {
        "status": "pass",
        "mode": args.mode,
        "top_time_ms": float(args.top_time_ms),
        "target_track_time_range_ms": [
            float(target["TIME"].min()),
            float(target["TIME"].max()),
        ],
        "display_track_time_range_ms": [
            float(display["TIME"].min()),
            float(display["TIME"].max()),
        ],
        "display_track_sample_count": int(len(display)),
        "display_csv": str(output),
        **details,
    }
    summary_path = args.output_summary.resolve()
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"[display-well-track] mode={args.mode} "
        f"time={display['TIME'].min():.3f}-{display['TIME'].max():.3f} "
        f"samples={len(display)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
