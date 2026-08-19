#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Plot one continuous R1 Pro action curve with POLICY/VR source coloring.

The finalized active-control LeRobot dataset contains only real POLICY and
intervention actions.  Controller-switch waiting time has already been removed
from the logical 15 Hz trajectory.  This utility keeps the curve continuous at
POLICY<->VR boundaries while coloring POLICY segments dark and VR segments light,
and writes quantitative action-jump metrics for every source transition.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ACTION_NAMES = [
    *(f"right_arm_j{i}" for i in range(7)),
    "right_gripper",
    *(f"left_arm_j{i}" for i in range(7)),
    "left_gripper",
    *(f"torso_j{i}" for i in range(4)),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Finalized LeRobot dataset root")
    parser.add_argument("--episode-index", type=int, required=True)
    parser.add_argument(
        "--dims",
        default="all",
        help="Action dimensions: all or comma-separated indices, e.g. 0,1,7,15",
    )
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--policy-color", default="#17365D", help="Dark POLICY curve color")
    parser.add_argument("--vr-color", default="#8DB4E2", help="Light VR curve color")
    parser.add_argument("--dpi", type=int, default=180)
    return parser.parse_args()


def _parse_dims(spec: str) -> list[int]:
    if spec.strip().lower() == "all":
        return list(range(20))
    dims = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        value = int(token)
        if not 0 <= value < 20:
            raise ValueError(f"Action dimension must be in [0, 19], got {value}")
        if value not in dims:
            dims.append(value)
    if not dims:
        raise ValueError("--dims selected no action dimensions")
    return dims


def _coerce_action(value) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.shape != (20,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"Expected finite action[20], got shape={arr.shape}")
    return arr


def _coerce_scalar_int(value) -> int:
    arr = np.asarray(value).reshape(-1)
    if arr.size != 1:
        raise ValueError(f"Expected scalar/shape[1] integer, got shape={np.asarray(value).shape}")
    return int(arr[0])


def load_episode(dataset_root: Path, episode_index: int) -> pd.DataFrame:
    parquet_files = sorted((dataset_root / "data").rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files under {dataset_root / 'data'}")

    requested = ["episode_index", "frame_index", "action", "action_source", "source_segment_index"]
    pieces = []
    for path in parquet_files:
        frame = pd.read_parquet(path)
        missing = set(requested) - set(frame.columns)
        if missing:
            raise ValueError(
                f"{path} missing {sorted(missing)}. Re-run the active-control LeRobot converter."
            )
        ep = np.asarray(frame["episode_index"], dtype=np.int64)
        selected = frame.loc[ep == int(episode_index), requested]
        if len(selected):
            pieces.append(selected)
    if not pieces:
        raise ValueError(f"episode_index={episode_index} not found under {dataset_root}")

    episode = pd.concat(pieces, ignore_index=True)
    episode["episode_index"] = episode["episode_index"].astype(np.int64)
    episode["frame_index"] = episode["frame_index"].astype(np.int64)
    episode["action_source"] = episode["action_source"].map(_coerce_scalar_int).astype(np.int64)
    episode["source_segment_index"] = (
        episode["source_segment_index"].map(_coerce_scalar_int).astype(np.int64)
    )
    episode = episode.sort_values("frame_index").reset_index(drop=True)

    expected = np.arange(len(episode), dtype=np.int64)
    actual = episode["frame_index"].to_numpy(dtype=np.int64)
    if not np.array_equal(actual, expected):
        raise ValueError(
            f"Episode frame_index is not contiguous 0..N-1: first values={actual[:10].tolist()}"
        )
    source = episode["action_source"].to_numpy(dtype=np.int64)
    if not np.all(np.isin(source, [0, 1])):
        raise ValueError("action_source must be 0=POLICY or 1=VR")

    episode["_action20"] = [_coerce_action(v) for v in episode["action"]]
    return episode


def boundary_table(episode: pd.DataFrame, fps: float) -> pd.DataFrame:
    actions = np.stack(episode["_action20"].to_list(), axis=0)
    source = episode["action_source"].to_numpy(dtype=np.int64)
    segment = episode["source_segment_index"].to_numpy(dtype=np.int64)
    rows = []
    for i in range(1, len(episode)):
        if source[i] == source[i - 1]:
            continue
        diff = actions[i] - actions[i - 1]
        rows.append(
            {
                "boundary_frame_index": int(i),
                "logical_time_sec": float(i / fps),
                "transition": "POLICY->VR" if source[i] == 1 else "VR->POLICY",
                "previous_source_segment_index": int(segment[i - 1]),
                "source_segment_index": int(segment[i]),
                "l2_jump": float(np.linalg.norm(diff)),
                "linf_jump": float(np.max(np.abs(diff))),
                "mean_abs_jump": float(np.mean(np.abs(diff))),
            }
        )
    return pd.DataFrame(rows)


def _source_runs(source: np.ndarray) -> Iterable[tuple[int, int, int]]:
    start = 0
    for i in range(1, len(source)):
        if source[i] != source[i - 1]:
            yield start, i, int(source[start])
            start = i
    yield start, len(source), int(source[start])


def plot_dimension(
    episode: pd.DataFrame,
    *,
    dim: int,
    fps: float,
    output_path: Path,
    policy_color: str,
    vr_color: str,
    dpi: int,
) -> None:
    actions = np.stack(episode["_action20"].to_list(), axis=0)
    source = episode["action_source"].to_numpy(dtype=np.int64)
    x = episode["frame_index"].to_numpy(dtype=np.float64) / fps
    y = actions[:, dim]

    fig, ax = plt.subplots(figsize=(12, 4.8))
    used_labels: set[int] = set()
    for start, end, source_id in _source_runs(source):
        # Include the previous endpoint so the POLICY<->VR curve remains visibly connected.
        draw_start = max(0, start - 1) if start > 0 else start
        color = policy_color if source_id == 0 else vr_color
        label = None
        if source_id not in used_labels:
            label = "POLICY" if source_id == 0 else "VR intervention"
            used_labels.add(source_id)
        ax.plot(x[draw_start:end], y[draw_start:end], color=color, linewidth=1.8, label=label)

    boundaries = np.flatnonzero(source[1:] != source[:-1]) + 1
    for index in boundaries:
        ax.axvline(x[index], linestyle="--", linewidth=0.8, alpha=0.6)

    ax.set_xlabel("Logical time (s, 15 Hz active-control timeline)")
    ax.set_ylabel(f"Action {dim}: {ACTION_NAMES[dim]}")
    ax.set_title(f"Episode {int(episode['episode_index'].iloc[0])} — {ACTION_NAMES[dim]}")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.episode_index < 0:
        raise ValueError("--episode-index must be non-negative")
    if args.fps <= 0:
        raise ValueError("--fps must be positive")
    dims = _parse_dims(args.dims)
    dataset_root = args.dataset.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else dataset_root / "analysis" / f"action_sources_episode_{args.episode_index:03d}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    episode = load_episode(dataset_root, args.episode_index)
    boundaries = boundary_table(episode, args.fps)
    boundary_csv = output_dir / "action_source_boundaries.csv"
    boundaries.to_csv(boundary_csv, index=False)

    print(f"episode_index={args.episode_index}, frames={len(episode)}, fps={args.fps:g}")
    print(f"POLICY frames={(episode['action_source'] == 0).sum()}")
    print(f"VR frames={(episode['action_source'] == 1).sum()}")
    if len(boundaries):
        print("\nAction-source boundaries:")
        print(boundaries.to_string(index=False))
    else:
        print("\nNo POLICY<->VR boundary in this episode.")
    print(f"\nBoundary metrics: {boundary_csv}")

    for dim in dims:
        output_path = output_dir / f"action_dim_{dim:02d}_{ACTION_NAMES[dim]}.png"
        plot_dimension(
            episode,
            dim=dim,
            fps=args.fps,
            output_path=output_path,
            policy_color=args.policy_color,
            vr_color=args.vr_color,
            dpi=args.dpi,
        )
        print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
