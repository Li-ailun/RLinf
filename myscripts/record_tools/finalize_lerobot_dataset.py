#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Concatenate active 15 Hz POLICY/intervention segments into a LeRobot trajectory.

Raw POLICY and intervention frames are stored separately.  Controller-switch
waiting intervals are intentionally not recorded.  The append-only
``timeline.jsonl`` is authoritative for active behavior order: logical control
ticks must be contiguous, each same-controller segment must remain 15 Hz, and
real POLICY<->intervention wall-clock gaps are retained only as audit metadata.
The final LeRobot timestamp is reprojected to ``frame_index / fps``.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from lerobot.datasets.lerobot_dataset import CODEBASE_VERSION, LeRobotDataset
from lerobot.datasets.utils import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_FEATURES,
    DEFAULT_PARQUET_PATH,
    DEFAULT_VIDEO_PATH,
)
from PIL import Image

# Keep the existing `python myscripts/record_tools/finalize_lerobot_dataset.py` entry point.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from myscripts.record_tools.recap_export_transaction import (  # noqa: E402
    export_lock,
    fingerprint_tree,
    resume_local_writer,
    staged_export,
)
from myscripts.record_tools.recap_rejected_episode import (  # noqa: E402
    TemporalJitterError,
    delete_rejected_episode,
    validate_rejected_episode,
)
from rlinf.utils.r1pro_layout import (  # noqa: E402
    LAYOUT_16D,
    LAYOUT_20D,
    canonical_layout,
    physical_dim,
    robot20_to_policy,
)

CAMERA_FEATURES = {
    "cam_high": "observation.images.cam_high",
    "cam_left_wrist": "observation.images.cam_left_wrist",
    "cam_right_wrist": "observation.images.cam_right_wrist",
}
# Fixed HWC export sizes, matching OpenPI's R1 Pro conversion convention.
R1PRO_IMAGE_SHAPES = {
    "cam_high": (360, 640, 3),
    "cam_left_wrist": (480, 640, 3),
    "cam_right_wrist": (480, 640, 3),
}
STATE_NAMES = [
    *(f"right_arm_j{i}" for i in range(7)),
    "right_gripper",
    *(f"left_arm_j{i}" for i in range(7)),
    "left_gripper",
    *(f"torso_j{i}" for i in range(4)),
]
TIMELINE_SCHEMA = "recap_r1pro_active_control_timeline_v2"
LEGACY_TIMELINE_SCHEMA = "recap_r1pro_behavior_timeline_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Create a v2.1 export, or append only new episodes to a compatible existing export.",
    )
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument(
        "--image-storage",
        choices=("image", "video"),
        default="image",
        help="Use video for compact AV1 MP4 camera storage (OpenPI v2.1 style), "
        "or image for embedded images. Both use head 640x360 and wrists 640x480; "
        "behavior labels are unchanged.",
    )
    parser.add_argument(
        "--action-layout",
        choices=("20d", "16d"),
        default="20d",
        help="Export absolute right-first 20D (legacy default) or left-first 16D targets. "
        "Native 16D rounds can only be exported with --action-layout 16d.",
    )
    parser.add_argument(
        "--action-horizon",
        type=int,
        default=50,
        help=(
            "Policy training action horizon used only for boundary audit labels "
            "(default: 50). It does not alter stitched behavior frames."
        ),
    )
    parser.add_argument("--image-writer-threads", type=int, default=8)
    parser.add_argument(
        "--image-queue-size",
        type=int,
        default=16,
        help="Maximum queued decoded images; producer waits when full (default: 16).",
    )
    parser.add_argument(
        "--on-temporal-jitter",
        choices=("delete", "error"),
        default="delete",
        help="Default: permanently delete only unexported overlong 15 Hz episodes after preflight. "
        "Use error to stop without deleting raw data.",
    )
    parser.add_argument(
        "--temporal-max-jitter-ms",
        type=float,
        default=35.0,
        help="Maximum absolute deviation from the nominal control-tick interval (default: 35 ms).",
    )
    parser.add_argument(
        "--policy-publish-max-latency-ms",
        type=float,
        default=80.0,
        help="Maximum POLICY publish delay from the corresponding 15 Hz control tick.",
    )
    parser.add_argument(
        "--intervention-action-future-tolerance-ms",
        type=float,
        default=25.0,
        help="Small tolerance for a concurrently updated intervention_action timestamp after tick start.",
    )
    parser.add_argument(
        "--allow-temporal-gaps",
        action="store_true",
        help="Testing only: allow missing control ticks. Formal RECAP conversion should leave this disabled.",
    )
    parser.add_argument(
        "--allow-dry-run",
        action="store_true",
        help="Allow accepted episodes with metadata.execute != true (testing only).",
    )
    return parser.parse_args()


def _episode_dirs(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        (path for path in directory.iterdir() if path.is_dir()),
        key=lambda path: path.name,
    )


def discover_episodes(input_root: Path) -> list[Path]:
    """Discover accepted episodes from all four leaf categories."""
    episodes: list[Path] = []
    for outcome in ("success", "failure"):
        episodes.extend(_episode_dirs(input_root / outcome))
        episodes.extend(_episode_dirs(input_root / "correction" / outcome))
    if not episodes:
        raise ValueError(
            f"No accepted episodes under {input_root}; expected success/, failure/, "
            "correction/success/, or correction/failure/."
        )
    return episodes


def _validate_vector20(frame: dict, key: str, *, where: str) -> np.ndarray:
    value = np.asarray(frame.get(key), dtype=np.float32)
    if value.shape != (20,) or not np.all(np.isfinite(value)):
        raise ValueError(f"Invalid {key} at {where}: shape={value.shape}")
    return value


def _local_reference(root: Path, relative: str) -> Path:
    """Keep every source dependency within the tree covered by its fingerprint."""
    path = Path(relative)
    if (
        path.is_absolute()
        or ".." in path.parts
        or not (root / path).resolve().is_relative_to(root.resolve())
    ):
        raise ValueError(
            f"Source reference must be relative and cannot escape its root: {root}: {relative}"
        )
    return root / path


def _validate_images(frame: dict, root: Path, *, where: str) -> None:
    if set(frame.get("images", {})) != set(CAMERA_FEATURES):
        raise ValueError(f"Camera set mismatch at {where}")
    for relative in frame["images"].values():
        path = _local_reference(root, relative)
        if not path.is_file():
            raise FileNotFoundError(path)


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _source_key(source_file: str, source_frame_index: int) -> tuple[str, int]:
    return (str(Path(source_file).as_posix()), int(source_frame_index))


def _strict_bool_field(
    record: dict, key: str, *, default: bool | None = None, where: str
) -> bool:
    if key not in record:
        if default is None:
            raise ValueError(f"Missing {key} at {where}")
        return bool(default)
    value = record[key]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and int(value) in (0, 1):
        return bool(value)
    raise ValueError(f"Expected boolean {key} at {where}, got {value!r}")


def _validate_source_labels(
    record: dict, source: str, *, where: str
) -> tuple[bool, int]:
    """Validate the two active-control training sources: POLICY=0, intervention=1."""
    if source not in {"policy", "intervention"}:
        raise ValueError(
            f"Unknown control_source={source!r} at {where}; expected policy/intervention"
        )
    if str(record.get("control_source", "")) != source:
        raise ValueError(f"control_source mismatch at {where}: expected {source!r}")
    intervention_flag = _strict_bool_field(
        record, "intervention_flag", default=(source == "intervention"), where=where
    )
    if intervention_flag != (source == "intervention"):
        raise ValueError(f"control_source/intervention_flag mismatch at {where}")
    expected_action_source = 1 if source == "intervention" else 0
    raw_action_source = record.get("action_source", expected_action_source)
    if isinstance(raw_action_source, (list, tuple, np.ndarray)):
        values = np.asarray(raw_action_source).reshape(-1)
        if values.size != 1:
            raise ValueError(f"action_source must contain one value at {where}")
        raw_action_source = values[0]
    action_source = int(raw_action_source)
    if action_source != expected_action_source:
        raise ValueError(
            f"control_source/action_source mismatch at {where}: source={source}, action_source={action_source}"
        )
    return intervention_flag, action_source


def _load_raw_sources(
    episode_dir: Path, manifest: dict
) -> tuple[dict[tuple[str, int], dict], set[tuple[str, int]]]:
    """Load every active POLICY/intervention source frame into one reference map."""
    intervention_layout = _source_intervention_layout(manifest, episode_dir)
    sources: dict[tuple[str, int], dict] = {}
    all_refs: set[tuple[str, int]] = set()

    # v7 handoff frames are intentionally not part of the new active-control contract.
    legacy_handoff_frames = _load_jsonl(episode_dir / "handoffs" / "frames.jsonl")
    declared_handoff = int(
        manifest.get("handoff_frame_count", len(legacy_handoff_frames))
    )
    if declared_handoff or legacy_handoff_frames:
        raise ValueError(
            f"Legacy handoff frames are not accepted by active-control concatenation: {episode_dir}. "
            "Re-record the correction episode with the pause-and-concatenate collector."
        )

    policy_frames = _load_jsonl(episode_dir / "frames.jsonl")
    expected_policy_count = int(manifest.get("policy_frame_count", len(policy_frames)))
    if len(policy_frames) != expected_policy_count:
        raise ValueError(f"Policy frame count mismatch: {episode_dir}")
    for expected_index, frame in enumerate(policy_frames):
        where = f"{episode_dir}:policy:{expected_index}"
        if int(frame.get("frame_index", -1)) != expected_index:
            raise ValueError(f"Non-contiguous policy frame indices: {episode_dir}")
        _validate_source_labels(frame, "policy", where=where)
        _validate_vector20(frame, "state20", where=where)
        action = _validate_vector20(frame, "action20", where=where)
        _validate_images(frame, episode_dir, where=where)
        key = _source_key("frames.jsonl", expected_index)
        if key in sources:
            raise ValueError(f"Duplicate source reference: {key}")
        sources[key] = {
            **frame,
            "_frame_root": episode_dir,
            "_behavior_action20": action,
            "_action_timestamp_ns": int(frame.get("policy_publish_monotonic_ns", -1)),
        }
        all_refs.add(key)

    intervention_frames = 0
    segments = manifest.get("intervention_segments", [])
    has_intervention = bool(manifest.get("has_intervention", False))
    declared_intervention_count = int(manifest.get("intervention_count", len(segments)))
    if declared_intervention_count != len(segments):
        raise ValueError(
            f"Manifest intervention_count mismatch in {episode_dir}: "
            f"declared={declared_intervention_count}, segments={len(segments)}"
        )
    if has_intervention and not segments:
        raise ValueError(
            f"Correction episode has no intervention_segments: {episode_dir}"
        )
    if not has_intervention and segments:
        raise ValueError(
            f"Autonomous episode unexpectedly contains intervention_segments: {episode_dir}"
        )
    segment_indices = [int(segment.get("segment_index", -1)) for segment in segments]
    if segment_indices != list(range(len(segments))):
        raise ValueError(
            f"Intervention segment indices must be contiguous 0..N-1 in {episode_dir}: {segment_indices}"
        )

    for segment_meta in segments:
        relative_path = segment_meta.get("relative_path")
        if not relative_path:
            raise ValueError(
                f"Intervention segment missing relative_path: {episode_dir}"
            )
        segment_dir = _local_reference(episode_dir, str(relative_path))
        source_file = f"{Path(str(relative_path)).as_posix()}/frames.jsonl"
        frames = _load_jsonl(segment_dir / "frames.jsonl")
        expected_count = int(segment_meta.get("frame_count", -1))
        if expected_count <= 0:
            raise ValueError(f"Formal correction segment is empty: {segment_dir}")
        if len(frames) != expected_count:
            raise ValueError(f"Intervention frame count mismatch: {segment_dir}")
        expected_generation = int(segment_meta.get("control_generation", -1))
        expected_segment_index = int(segment_meta.get("segment_index", -1))
        for expected_index, frame in enumerate(frames):
            where = f"{segment_dir}:{expected_index}"
            if int(frame.get("frame_index", -1)) != expected_index:
                raise ValueError(
                    f"Non-contiguous intervention frame indices: {segment_dir}"
                )
            _validate_source_labels(frame, "intervention", where=where)
            if int(frame.get("control_generation", -1)) != expected_generation:
                raise ValueError(
                    f"Intervention generation mismatch at {segment_dir}:{expected_index}"
                )
            if (
                int(frame.get("intervention_segment_index", -1))
                != expected_segment_index
            ):
                raise ValueError(
                    f"Intervention segment label mismatch at {segment_dir}:{expected_index}"
                )
            state = _validate_vector20(frame, "state20", where=where)
            intervention_action = _validate_vector20(
                frame, "intervention_action20", where=where
            )
            if intervention_layout == LAYOUT_16D and not np.array_equal(
                intervention_action[16:], state[16:]
            ):
                raise ValueError(
                    f"Native intervention torso audit must equal same-frame feedback at {where}"
                )
            _validate_images(frame, segment_dir, where=where)
            key = _source_key(source_file, expected_index)
            if key in sources:
                raise ValueError(f"Duplicate source reference: {key}")
            sources[key] = {
                **frame,
                "_frame_root": segment_dir,
                "_behavior_action20": intervention_action,
                "_action_timestamp_ns": int(
                    frame.get("intervention_action_timestamp_ns", -1)
                ),
            }
            all_refs.add(key)
            intervention_frames += 1

    expected_intervention_count = int(
        manifest.get("intervention_frame_count", intervention_frames)
    )
    if intervention_frames != expected_intervention_count:
        raise ValueError(f"Manifest intervention_frame_count mismatch: {episode_dir}")
    if has_intervention and intervention_frames <= 0:
        raise ValueError(
            f"Correction episode contains no valid intervention_action frames: {episode_dir}"
        )
    if has_intervention and len(policy_frames) <= 0:
        raise ValueError(
            f"Correction episode has no POLICY behavior frames: {episode_dir}. "
            "A pure teleoperation episode is a demonstration, not a correction episode."
        )
    return sources, all_refs


def _validate_manifest_category(
    episode_dir: Path, manifest: dict, *, allow_dry_run: bool
) -> None:
    if "accepted" in manifest and manifest["accepted"] is not True:
        raise ValueError(f"Episode is not accepted: {episode_dir}")
    outcome = manifest.get("outcome", manifest.get("decision"))
    if outcome not in {"success", "failure"}:
        raise ValueError(f"Accepted episode has invalid outcome: {episode_dir}")
    if manifest.get("is_success") is not (outcome == "success"):
        raise ValueError(f"Manifest success label mismatch: {episode_dir}")

    execute = manifest.get("metadata", {}).get("execute")
    if execute is not True and not allow_dry_run:
        raise ValueError(
            f"Refusing dry-run/non-executed accepted episode: {episode_dir}. "
            "Formal RECAP conversion requires metadata.execute=true."
        )

    has_intervention = bool(manifest.get("has_intervention", False))
    category = manifest.get("category")
    if has_intervention and category != "correction":
        raise ValueError(
            f"Intervention episode must have category='correction': {episode_dir}"
        )
    if not has_intervention and category != outcome:
        raise ValueError(
            f"Pure autonomous episode category must equal outcome ({outcome}), got {category!r}: {episode_dir}"
        )


def _validate_timeline(
    episode_dir: Path,
    manifest: dict,
    sources: dict[tuple[str, int], dict],
    all_source_refs: set[tuple[str, int]],
    *,
    fps: int,
    temporal_max_jitter_ms: float,
    policy_publish_max_latency_ms: float,
    intervention_action_future_tolerance_ms: float,
    allow_temporal_gaps: bool,
    jitter_errors: list[TemporalJitterError] | None = None,
) -> tuple[list[dict], dict[str, Any]]:
    timeline_path = episode_dir / "timeline.jsonl"
    timeline = _load_jsonl(timeline_path)
    if not timeline:
        raise ValueError(f"Missing/empty behavior timeline: {timeline_path}")

    schema = manifest.get("timeline_schema")
    has_intervention = bool(manifest.get("has_intervention", False))
    if schema == LEGACY_TIMELINE_SCHEMA:
        if has_intervention:
            raise ValueError(
                f"Legacy correction timeline {episode_dir} is not accepted by the new active-control contract; "
                "re-record correction data."
            )
    elif schema != TIMELINE_SCHEMA:
        raise ValueError(
            f"Unsupported/missing timeline schema in {episode_dir}: {schema!r}"
        )

    if len(timeline) != int(manifest.get("timeline_frame_count", -1)):
        raise ValueError(f"Timeline frame count mismatch: {episode_dir}")
    if len(timeline) != len(all_source_refs):
        raise ValueError(
            f"Timeline/source cardinality mismatch in {episode_dir}: "
            f"timeline={len(timeline)} sources={len(all_source_refs)}"
        )

    nominal_period_ns = int(round(1e9 / fps))
    max_jitter_ns = int(round(temporal_max_jitter_ms * 1e6))
    max_policy_latency_ns = int(round(policy_publish_max_latency_ms * 1e6))
    intervention_future_tolerance_ns = int(
        round(intervention_action_future_tolerance_ms * 1e6)
    )
    configured_action_max_age_ns = int(
        round(
            float(manifest.get("metadata", {}).get("vr_target_max_age_sec", 0.2)) * 1e9
        )
    )

    merged: list[dict] = []
    used_refs: set[tuple[str, int]] = set()
    previous_tick: int | None = None
    previous_mono: int | None = None
    previous_source: str | None = None
    previous_generation: int | None = None
    current_source_segment_index = -1
    current_intervention_segment: int | None = None
    intervention_block_count = 0
    policy_frame_count = 0
    intervention_frame_count = 0
    missing_tick_count = 0
    same_source_dt_values_ns: list[int] = []
    same_source_abs_jitter_ns: list[int] = []
    transition_counts: dict[str, int] = {}
    transition_audits: list[dict[str, Any]] = []

    for expected_timeline_index, entry in enumerate(timeline):
        where = f"{episode_dir}:{expected_timeline_index}"
        if int(entry.get("timeline_index", -1)) != expected_timeline_index:
            raise ValueError(f"Non-contiguous timeline_index at {where}")

        source = str(entry.get("control_source", ""))
        intervention_flag, action_source = _validate_source_labels(
            entry, source, where=where
        )
        segment_value = entry.get("intervention_segment_index")
        if source == "intervention":
            if segment_value is None:
                raise ValueError(
                    f"intervention frame missing intervention_segment_index at {where}"
                )
            intervention_segment_index = int(segment_value)
            if intervention_segment_index < 0:
                raise ValueError(f"Negative intervention_segment_index at {where}")
        else:
            if segment_value is not None:
                raise ValueError(
                    f"POLICY frame must not carry intervention_segment_index at {where}"
                )
            intervention_segment_index = None

        source_file = str(Path(str(entry.get("source_file", ""))).as_posix())
        source_frame_index = int(entry.get("source_frame_index", -1))
        key = _source_key(source_file, source_frame_index)
        if key in used_refs:
            raise ValueError(
                f"Source frame referenced more than once in timeline: {episode_dir}:{key}"
            )
        if key not in sources:
            raise ValueError(
                f"Timeline references missing source frame: {episode_dir}:{key}"
            )
        used_refs.add(key)
        source_frame = sources[key]

        tick = int(entry.get("control_tick_index", -1))
        mono = int(entry.get("monotonic_timestamp_ns", -1))
        wall = int(entry.get("timestamp_ns", -1))
        generation = int(entry.get("control_generation", -1))
        action_timestamp_ns = int(entry.get("action_timestamp_ns", -1))
        if min(tick, mono, wall, generation, action_timestamp_ns) < 0:
            raise ValueError(f"Negative/missing temporal field at {where}")

        for field, expected in (
            ("control_tick_index", tick),
            ("monotonic_timestamp_ns", mono),
            ("timestamp_ns", wall),
            ("control_generation", generation),
        ):
            if int(source_frame.get(field, -1)) != expected:
                raise ValueError(
                    f"Timeline/source {field} mismatch at {where}: timeline={expected}, "
                    f"source={source_frame.get(field)!r}"
                )
        sf_intervention, sf_action_source = _validate_source_labels(
            source_frame, source, where=f"{where}:source"
        )
        if (sf_intervention, sf_action_source) != (intervention_flag, action_source):
            raise ValueError(f"Timeline/source behavior provenance mismatch at {where}")
        source_segment_value = source_frame.get("intervention_segment_index")
        if source == "intervention":
            if int(source_segment_value) != intervention_segment_index:
                raise ValueError(
                    f"Timeline/source intervention_segment_index mismatch at {where}"
                )
        elif source_segment_value is not None:
            raise ValueError(
                f"POLICY source frame unexpectedly has intervention_segment_index at {where}"
            )
        if int(source_frame.get("_action_timestamp_ns", -1)) != action_timestamp_ns:
            raise ValueError(f"Timeline/source action timestamp mismatch at {where}")

        source_transition = previous_source is not None and source != previous_source
        transition_type = "none"
        tick_delta = None
        dt_ns = None
        jitter_ns = None
        transition_real_gap_ns = None
        transition_compressed_wait_ns = None
        action_jump_l2 = None
        action_jump_linf = None
        action_jump_mean_abs = None

        if previous_tick is not None and previous_mono is not None:
            tick_delta = tick - previous_tick
            if tick_delta <= 0:
                raise ValueError(
                    f"Non-increasing logical control_tick_index at {where}"
                )
            if not allow_temporal_gaps and tick_delta != 1:
                raise ValueError(
                    f"Missing logical behavior tick at {where}: previous={previous_tick}, current={tick}. "
                    "Active-control concatenation requires delta=1."
                )
            missing_tick_count += max(0, tick_delta - 1)
            dt_ns = mono - previous_mono
            if dt_ns <= 0:
                raise ValueError(f"Non-increasing monotonic time at {where}")

            if source_transition:
                transition_type = f"{previous_source}_to_{source}"
                transition_counts[transition_type] = (
                    transition_counts.get(transition_type, 0) + 1
                )
                if transition_type not in {
                    "policy_to_intervention",
                    "intervention_to_policy",
                }:
                    raise ValueError(
                        f"Unsupported source transition {transition_type} at {where}"
                    )
                if previous_generation is None or generation != previous_generation + 1:
                    raise ValueError(
                        f"Controller source transition must advance control_generation exactly by one at {where}: "
                        f"{previous_generation}->{generation}"
                    )
                current_source_segment_index += 1
                transition_real_gap_ns = int(dt_ns)
                transition_compressed_wait_ns = int(
                    max(0, dt_ns - nominal_period_ns * tick_delta)
                )
                prev_action = np.asarray(
                    merged[-1]["_behavior_action20"], dtype=np.float64
                )
                cur_action = np.asarray(
                    source_frame["_behavior_action20"], dtype=np.float64
                )
                diff = cur_action - prev_action
                action_jump_l2 = float(np.linalg.norm(diff))
                action_jump_linf = float(np.max(np.abs(diff)))
                action_jump_mean_abs = float(np.mean(np.abs(diff)))
                transition_audits.append(
                    {
                        "output_frame_index": int(expected_timeline_index),
                        "transition_type": transition_type,
                        "previous_control_generation": int(previous_generation),
                        "control_generation": int(generation),
                        "real_gap_ms": float(dt_ns / 1e6),
                        "compressed_wait_ms": float(
                            transition_compressed_wait_ns / 1e6
                        ),
                        "action_jump_l2": action_jump_l2,
                        "action_jump_linf": action_jump_linf,
                        "action_jump_mean_abs": action_jump_mean_abs,
                    }
                )
            else:
                if (
                    previous_generation is not None
                    and generation != previous_generation
                ):
                    raise ValueError(
                        f"control_generation changed without recorded controller-source transition at {where}: "
                        f"{previous_generation}->{generation}"
                    )
                expected_dt_ns = nominal_period_ns * tick_delta
                jitter_ns = dt_ns - expected_dt_ns
                same_source_dt_values_ns.append(int(dt_ns))
                same_source_abs_jitter_ns.append(int(abs(jitter_ns)))
                if abs(jitter_ns) > max_jitter_ns:
                    error = TemporalJitterError(
                        episode_dir,
                        expected_timeline_index,
                        dt_ns,
                        expected_dt_ns,
                        temporal_max_jitter_ms,
                    )
                    error.deletable = error.deletable and tick_delta == 1
                    if jitter_errors is None:
                        raise error
                    jitter_errors.append(error)
        else:
            current_source_segment_index = 0

        if source == "intervention":
            intervention_frame_count += 1
            if previous_source != "intervention":
                if intervention_segment_index != intervention_block_count:
                    raise ValueError(
                        f"Unexpected intervention segment order at {where}: "
                        f"expected={intervention_block_count}, got={intervention_segment_index}"
                    )
                current_intervention_segment = intervention_segment_index
                intervention_block_count += 1
            elif intervention_segment_index != current_intervention_segment:
                raise ValueError(
                    f"intervention_segment_index changed inside one contiguous intervention block at {where}"
                )
        else:
            policy_frame_count += 1
            current_intervention_segment = None

        publish_latency_ns = None
        intervention_action_age_ns = None
        if source == "policy":
            publish_latency_ns = action_timestamp_ns - mono
            if publish_latency_ns < 0:
                raise ValueError(f"POLICY publish predates behavior sample at {where}")
            if publish_latency_ns > max_policy_latency_ns:
                raise ValueError(
                    f"POLICY publish latency too large at {where}: "
                    f"{publish_latency_ns / 1e6:.3f} ms > {policy_publish_max_latency_ms:.3f} ms"
                )
        else:
            intervention_action_age_ns = mono - action_timestamp_ns
            if intervention_action_age_ns < -intervention_future_tolerance_ns:
                raise ValueError(
                    f"intervention_action timestamp is too far after behavior sample at {where}: "
                    f"{-intervention_action_age_ns / 1e6:.3f} ms"
                )
            if intervention_action_age_ns > configured_action_max_age_ns:
                raise ValueError(
                    f"intervention_action too stale at {where}: "
                    f"age={intervention_action_age_ns / 1e6:.3f} ms > "
                    f"configured={configured_action_max_age_ns / 1e6:.3f} ms"
                )

        merged.append(
            {
                **source_frame,
                "_merged_index": expected_timeline_index,
                "_timeline_index": expected_timeline_index,
                "_control_tick_index": tick,
                "_monotonic_timestamp_ns": mono,
                "_wall_timestamp_ns": wall,
                "_control_generation": generation,
                "_action_source": action_source,
                "_source_segment_index": int(current_source_segment_index),
                "_source_transition": source_transition,
                "_transition_type": transition_type,
                "_tick_delta": tick_delta,
                "_dt_ns": dt_ns,
                "_jitter_ns": jitter_ns,
                "_transition_real_gap_ns": transition_real_gap_ns,
                "_transition_compressed_wait_ns": transition_compressed_wait_ns,
                "_action_jump_l2": action_jump_l2,
                "_action_jump_linf": action_jump_linf,
                "_action_jump_mean_abs": action_jump_mean_abs,
                "_action_timestamp_ns": action_timestamp_ns,
                "_policy_publish_latency_ns": publish_latency_ns,
                "_intervention_action_age_ns": intervention_action_age_ns,
                "_intervention_segment_index": intervention_segment_index,
                "intervention_flag": intervention_flag,
                "action_source": action_source,
                "control_source": source,
            }
        )
        previous_tick = tick
        previous_mono = mono
        previous_source = source
        previous_generation = generation

    expected_intervention_blocks = int(manifest.get("intervention_count", 0))
    if intervention_block_count != expected_intervention_blocks:
        raise ValueError(
            f"Timeline intervention segment count mismatch in {episode_dir}: "
            f"timeline_blocks={intervention_block_count}, manifest={expected_intervention_blocks}"
        )
    if used_refs != all_source_refs:
        missing = sorted(all_source_refs - used_refs)
        extra = sorted(used_refs - all_source_refs)
        raise ValueError(
            f"Timeline does not cover raw behavior frames exactly once in {episode_dir}: "
            f"unreferenced={missing[:5]}, unexpected={extra[:5]}"
        )

    intervention_positions = [
        i for i, frame in enumerate(merged) if frame["control_source"] == "intervention"
    ]
    first_intervention_index = (
        intervention_positions[0] if intervention_positions else None
    )
    last_intervention_index = (
        intervention_positions[-1] if intervention_positions else None
    )
    has_policy_before_first_intervention = bool(
        first_intervention_index is not None
        and any(
            frame["control_source"] == "policy"
            for frame in merged[:first_intervention_index]
        )
    )
    has_policy_after_last_intervention = bool(
        last_intervention_index is not None
        and any(
            frame["control_source"] == "policy"
            for frame in merged[last_intervention_index + 1 :]
        )
    )

    transition_waits_ns = [
        int(item["compressed_wait_ms"] * 1e6) for item in transition_audits
    ]
    summary = {
        "episode_path": str(episode_dir),
        "timeline_schema": schema,
        "timeline_semantics": "active_control_segments_concat",
        "frames": len(merged),
        "policy_frames": int(policy_frame_count),
        "intervention_frames": int(intervention_frame_count),
        "source_segments": int(current_source_segment_index + 1),
        "source_transitions": int(sum(transition_counts.values())),
        "transition_counts": transition_counts,
        "transition_audits": transition_audits,
        "policy_to_intervention_transitions": int(
            transition_counts.get("policy_to_intervention", 0)
        ),
        "intervention_to_policy_transitions": int(
            transition_counts.get("intervention_to_policy", 0)
        ),
        "intervention_segments": int(intervention_block_count),
        "has_policy_before_first_intervention": has_policy_before_first_intervention,
        "has_policy_after_last_intervention": has_policy_after_last_intervention,
        "first_control_tick": int(merged[0]["_control_tick_index"]),
        "last_control_tick": int(merged[-1]["_control_tick_index"]),
        "missing_control_ticks": int(missing_tick_count),
        "nominal_fps": int(fps),
        "nominal_period_ms": nominal_period_ns / 1e6,
        "same_source_max_abs_jitter_ms": (
            0.0
            if not same_source_abs_jitter_ns
            else max(same_source_abs_jitter_ns) / 1e6
        ),
        "same_source_p95_abs_jitter_ms": (
            0.0
            if not same_source_abs_jitter_ns
            else float(
                np.percentile(
                    np.asarray(same_source_abs_jitter_ns, dtype=np.float64), 95
                )
            )
            / 1e6
        ),
        "same_source_mean_dt_ms": (
            None
            if not same_source_dt_values_ns
            else float(np.mean(np.asarray(same_source_dt_values_ns, dtype=np.float64)))
            / 1e6
        ),
        "same_source_std_dt_ms": (
            None
            if not same_source_dt_values_ns
            else float(np.std(np.asarray(same_source_dt_values_ns, dtype=np.float64)))
            / 1e6
        ),
        "transition_compressed_wait_total_ms": float(sum(transition_waits_ns) / 1e6),
        "transition_compressed_wait_max_ms": (
            0.0 if not transition_waits_ns else float(max(transition_waits_ns) / 1e6)
        ),
        "strict_contiguous_logical_control_ticks": not allow_temporal_gaps,
        "strict_15hz_within_source_segments": True,
        "temporal_max_jitter_ms": float(temporal_max_jitter_ms),
    }
    return merged, summary


def _annotate_action_chunk_boundaries(
    frames: list[dict], action_horizon: int
) -> dict[str, Any]:
    """Audit H-step chunks; POLICY<->intervention boundaries remain valid supervision."""
    if action_horizon <= 0:
        raise ValueError("action_horizon must be positive")
    if not frames:
        raise ValueError("Cannot audit an empty episode")
    n = len(frames)
    sources = [str(frame["control_source"]) for frame in frames]
    transition_positions = [i for i in range(1, n) if sources[i] != sources[i - 1]]
    transition_set = set(transition_positions)
    next_transition: list[int | None] = [None] * n
    next_idx: int | None = None
    for i in range(n - 1, -1, -1):
        if i + 1 in transition_set:
            next_idx = i + 1
        next_transition[i] = next_idx

    previous_transition = 0
    crossing_total = 0
    crossing_policy = 0
    crossing_intervention = 0
    truncated_total = 0
    for i, frame in enumerate(frames):
        if i in transition_set:
            previous_transition = i
        end = min(n, i + action_horizon)
        window_sources = sources[i:end]
        valid_steps = len(window_sources)
        intervention_steps = sum(source == "intervention" for source in window_sources)
        crosses = any(source != sources[i] for source in window_sources)
        truncated = valid_steps < action_horizon
        frame["_steps_since_control_transition"] = int(i - previous_transition)
        frame["_steps_to_next_control_transition"] = (
            None if next_transition[i] is None else int(next_transition[i] - i)
        )
        frame["_chunk_valid_steps"] = int(valid_steps)
        frame["_chunk_intervention_steps"] = int(intervention_steps)
        frame["_chunk_intervention_fraction"] = float(intervention_steps / valid_steps)
        frame["_chunk_contains_intervention"] = bool(intervention_steps > 0)
        frame["_chunk_all_intervention"] = bool(intervention_steps == valid_steps)
        frame["_chunk_crosses_control_boundary"] = bool(crosses)
        frame["_chunk_truncated_by_episode_end"] = bool(truncated)
        crossing_total += int(crosses)
        crossing_policy += int(crosses and sources[i] == "policy")
        crossing_intervention += int(crosses and sources[i] == "intervention")
        truncated_total += int(truncated)

    return {
        "action_horizon": int(action_horizon),
        "chunk_boundary_crossing_anchors": int(crossing_total),
        "policy_chunk_boundary_crossing_anchors": int(crossing_policy),
        "intervention_chunk_boundary_crossing_anchors": int(crossing_intervention),
        "chunk_truncated_by_episode_end_anchors": int(truncated_total),
    }


def _read_manifest(episode_dir: Path) -> dict:
    manifest_path = episode_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {episode_dir}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _source_policy_layout(manifest: dict, episode_dir: Path) -> str:
    metadata = manifest.get("metadata", {})
    contract = {
        "policy_action_layout",
        "policy_action_dim",
        "policy_torso_commanded",
        "raw_action_layout",
    }
    audit_key = "policy_torso_audit"
    if not contract.intersection(metadata) and audit_key not in metadata:
        # Historical staging used 20D targets and declared no layout metadata.
        return LAYOUT_20D
    missing = contract.difference(metadata)
    if missing:
        raise ValueError(
            f"Incomplete R1 Pro action layout metadata at {episode_dir}: missing {sorted(missing)}"
        )

    layout = canonical_layout(metadata["policy_action_layout"])
    dim = metadata["policy_action_dim"]
    if type(dim) is not int or dim != physical_dim(layout):
        raise ValueError(
            f"policy_action_dim does not match {layout} at {episode_dir}: {dim!r}"
        )
    if canonical_layout(metadata["raw_action_layout"]) != LAYOUT_20D:
        raise ValueError(
            f"Staging must use the raw robot-facing 20D layout: {episode_dir}"
        )
    if metadata["policy_torso_commanded"] is not (layout == LAYOUT_20D):
        raise ValueError(
            f"policy_torso_commanded does not match {layout} at {episode_dir}"
        )
    if audit_key in metadata and (
        layout != LAYOUT_16D or metadata[audit_key] != "feedback_only"
    ):
        raise ValueError(f"{audit_key} does not match {layout} at {episode_dir}")
    return layout


def _source_intervention_layout(manifest: dict, episode_dir: Path) -> str:
    """Validate physical VR targets independently of their raw20 storage container."""
    metadata = manifest.get("metadata", {})
    layout_key, audit_key = "intervention_action_layout", "intervention_torso_audit"
    if layout_key not in metadata:
        if audit_key in metadata:
            raise ValueError(
                f"intervention audit is missing action layout at {episode_dir}"
            )
        # Historical native-policy episodes could still capture all 20 VR targets.
        return LAYOUT_20D
    layout = canonical_layout(metadata[layout_key])
    if layout != _source_policy_layout(manifest, episode_dir):
        raise ValueError(
            f"intervention action layout must match policy layout at {episode_dir}"
        )
    if layout == LAYOUT_16D:
        if metadata.get(audit_key) != "feedback_only":
            raise ValueError(
                f"Native intervention torso audit must be feedback_only at {episode_dir}"
            )
    elif audit_key in metadata:
        raise ValueError(
            f"20D intervention cannot use torso audit instead of targets at {episode_dir}"
        )
    return layout


def load_episode(
    episode_dir: Path,
    *,
    fps: int = 15,
    temporal_max_jitter_ms: float = 35.0,
    policy_publish_max_latency_ms: float = 80.0,
    intervention_action_future_tolerance_ms: float = 25.0,
    action_horizon: int = 50,
    allow_temporal_gaps: bool = False,
    allow_dry_run: bool = False,
) -> tuple[dict, list[dict]]:
    """Load, fully audit, and stitch one complete accepted behavior trajectory."""
    manifest = _read_manifest(episode_dir)
    _validate_manifest_category(episode_dir, manifest, allow_dry_run=allow_dry_run)
    sources, all_refs = _load_raw_sources(episode_dir, manifest)
    jitter_errors: list[TemporalJitterError] = []
    merged, summary = _validate_timeline(
        episode_dir,
        manifest,
        sources,
        all_refs,
        fps=fps,
        temporal_max_jitter_ms=temporal_max_jitter_ms,
        policy_publish_max_latency_ms=policy_publish_max_latency_ms,
        intervention_action_future_tolerance_ms=intervention_action_future_tolerance_ms,
        allow_temporal_gaps=allow_temporal_gaps,
        jitter_errors=jitter_errors,
    )
    summary.update(_annotate_action_chunk_boundaries(merged, action_horizon))
    manifest = {**manifest, "_temporal_stitch_summary": summary}
    if jitter_errors:
        error = jitter_errors[0]
        error.deletable = all(item.deletable for item in jitter_errors)
        error.frames, error.manifest = merged, manifest
        raise error
    return manifest, merged


def validate_image_aspect_ratio(
    path: Path, size: tuple[int, int], target_shape: tuple[int, int, int]
) -> None:
    """Never normalize size by distorting, cropping or padding the camera view."""
    width, height = size
    target_height, target_width, _ = target_shape
    if width * target_height != height * target_width:
        raise ValueError(
            f"Source image aspect ratio mismatch: {path}: {width}x{height} cannot "
            f"resize to {target_width}x{target_height} without changing geometry; "
            "raw data is preserved, no stretch/crop/pad is allowed"
        )


def read_rgb(path: Path, target_shape: tuple[int, int, int]) -> np.ndarray:
    """Match OpenPI's RGB/Lanczos conversion, with a field-of-view safety check."""
    target_height, target_width, _ = target_shape
    try:
        with Image.open(path) as source:
            source.load()
            validate_image_aspect_ratio(path, source.size, target_shape)
            image = source.convert("RGB")
            if image.size != (target_width, target_height):
                image = image.resize(
                    (target_width, target_height), Image.Resampling.LANCZOS
                )
            return np.asarray(image, dtype=np.uint8)
    except OSError as error:
        raise OSError(f"Cannot decode staging image: {path}") from error


def build_features(
    image_shapes: dict[str, tuple[int, ...]],
    action_layout: str = "20d",
    image_storage: str = "image",
) -> dict:
    layout = canonical_layout(action_layout)
    dim = physical_dim(layout)
    state_names = (
        STATE_NAMES[8:16] + STATE_NAMES[:8] if layout == LAYOUT_16D else STATE_NAMES
    )
    action_names = [f"target_{name}" for name in state_names]
    features = {
        feature: {
            "dtype": image_storage,
            "shape": (3, *image_shapes[camera][:2])
            if image_storage == "video"
            else image_shapes[camera],
            "names": ["channels", "height", "width"]
            if image_storage == "video"
            else ["height", "width", "channel"],
        }
        for camera, feature in CAMERA_FEATURES.items()
    }
    features.update(
        {
            "observation.state": {
                "dtype": "float32",
                "shape": (dim,),
                "names": state_names,
            },
            "action": {"dtype": "float32", "shape": (dim,), "names": action_names},
            "intervention_flag": {"dtype": "bool", "shape": (1,), "names": None},
            # 0=POLICY, 1=VR/intervention.  Kept explicitly for later action-curve coloring.
            "action_source": {"dtype": "int64", "shape": (1,), "names": ["source_id"]},
            # Increments at every POLICY<->VR boundary within one episode.
            "source_segment_index": {
                "dtype": "int64",
                "shape": (1,),
                "names": ["segment_index"],
            },
            "is_success": {"dtype": "bool", "shape": (1,), "names": None},
            "done": {"dtype": "bool", "shape": (1,), "names": None},
        }
    )
    return features


def _write_temporal_frame_sidecar(
    stream,
    *,
    episode_index: int,
    output_frame_index: int,
    episode_dir: Path,
    manifest: dict,
    frame: dict,
    source_policy_layout: str,
) -> None:
    record = {
        "episode_index": int(episode_index),
        "frame_index": int(output_frame_index),
        "raw_episode_path": str(episode_dir),
        "category": manifest.get("category"),
        "outcome": manifest.get("outcome"),
        "policy_action_layout": source_policy_layout,
        "intervention_action_layout": _source_intervention_layout(
            manifest, episode_dir
        ),
        "intervention_torso_audit": manifest.get("metadata", {}).get(
            "intervention_torso_audit"
        ),
        "policy_torso_commanded": source_policy_layout == LAYOUT_20D,
        "timeline_index": int(frame["_timeline_index"]),
        "control_tick_index": int(frame["_control_tick_index"]),
        "monotonic_timestamp_ns": int(frame["_monotonic_timestamp_ns"]),
        "timestamp_ns": int(frame["_wall_timestamp_ns"]),
        "control_source": str(frame["control_source"]),
        "action_source": int(frame["_action_source"]),
        "source_segment_index": int(frame["_source_segment_index"]),
        "intervention_flag": bool(frame["intervention_flag"]),
        "requested_control_mode": frame.get("requested_control_mode"),
        "control_phase": frame.get("control_phase"),
        "control_generation": int(frame["_control_generation"]),
        "source_transition": bool(frame["_source_transition"]),
        "transition_type": str(frame["_transition_type"]),
        "tick_delta": frame["_tick_delta"],
        "raw_dt_ns": frame["_dt_ns"],
        "same_source_jitter_ns": frame["_jitter_ns"],
        "transition_real_gap_ns": frame["_transition_real_gap_ns"],
        "transition_compressed_wait_ns": frame["_transition_compressed_wait_ns"],
        "action_jump_l2": frame["_action_jump_l2"],
        "action_jump_linf": frame["_action_jump_linf"],
        "action_jump_mean_abs": frame["_action_jump_mean_abs"],
        "action_timestamp_ns": int(frame["_action_timestamp_ns"]),
        "policy_publish_latency_ns": frame["_policy_publish_latency_ns"],
        "intervention_action_age_ns": frame["_intervention_action_age_ns"],
        "intervention_segment_index": frame["_intervention_segment_index"],
        "steps_since_control_transition": int(frame["_steps_since_control_transition"]),
        "steps_to_next_control_transition": frame["_steps_to_next_control_transition"],
        "chunk_valid_steps": int(frame["_chunk_valid_steps"]),
        "chunk_intervention_steps": int(frame["_chunk_intervention_steps"]),
        "chunk_intervention_fraction": float(frame["_chunk_intervention_fraction"]),
        "chunk_contains_intervention": bool(frame["_chunk_contains_intervention"]),
        "chunk_all_intervention": bool(frame["_chunk_all_intervention"]),
        "chunk_crosses_control_boundary": bool(
            frame["_chunk_crosses_control_boundary"]
        ),
        "chunk_truncated_by_episode_end": bool(
            frame["_chunk_truncated_by_episode_end"]
        ),
    }
    stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def _read_export_json(root: Path, name: str) -> dict:
    try:
        return json.loads((root / "meta" / name).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(
            f"Incomplete or unrecognized existing export: {root}/meta/{name}"
        ) from error


def _legacy_audit_fields(provenance: dict, *, indexed: bool) -> set[str]:
    """Recognize only the two historical v4 writer variants present in Git."""
    evolution = {
        "exported_action_layout",
        "exported_action_semantics",
        "image_storage",
        "raw_action_layout",
        "source_intervention_action_layouts",
        "source_policy_action_layouts",
    }
    missing = evolution - provenance.keys()
    if not missing:
        return set()
    if not indexed and missing == {"source_intervention_action_layouts"}:
        # 0fc8062c: intervention layout was not yet included in the time audit.
        return {"intervention_action_layout", "intervention_torso_audit"}
    if not indexed and missing == evolution:
        # 228a9f67: this converter only wrote embedded images and right-first 20D.
        provenance.update(image_storage="image", exported_action_layout=LAYOUT_20D)
        return {
            "policy_action_layout",
            "policy_torso_commanded",
            "intervention_action_layout",
            "intervention_torso_audit",
        }
    raise ValueError("Unrecognized historical provenance fields; use a new export path")


def _validate_episode_stats(stats: dict, features: dict, length: int) -> None:
    """Do not silently aggregate missing features or a partial old episode."""
    for key, feature in features.items():
        values = stats.get(key, {})
        if not {"min", "max", "mean", "std", "count"}.issubset(values):
            raise ValueError(f"Existing episode stats missing fields: {key}")
        # Images use sampled statistics; their count need not equal episode length.
        if feature["dtype"] in {"image", "video"}:
            continue
        if values["count"] != [length]:
            raise ValueError(f"Existing episode stats count mismatch: {key}")
        for field in ("min", "max", "mean", "std"):
            array = np.asarray(values[field])
            if array.shape != tuple(feature["shape"]) or not np.all(np.isfinite(array)):
                raise ValueError(
                    f"Existing episode stats shape/nonfinite value: {key}.{field}"
                )


def _existing_export(
    output: Path, input_root: Path, repo_id: str, options: dict
) -> dict:
    """Check metadata and old identities before permitting any append writes."""
    if not output.is_dir() or any(path.is_symlink() for path in output.rglob("*")):
        raise ValueError(
            f"Existing output must be a complete local directory without symlinks: {output}"
        )
    info = _read_export_json(output, "info.json")
    provenance = _read_export_json(output, "recap_provenance.json")
    report = _read_export_json(output, "recap_temporal_stitch_report.json")
    if (
        info.get("codebase_version") != "v2.1"
        or provenance.get("schema") != "recap_r1pro_provenance_v4_active_control_concat"
    ):
        raise ValueError(
            "Existing export schema mismatch; expected this converter's LeRobot v2.1/v4 export"
        )
    if report.get("formal_conversion_passed") is not True:
        raise ValueError(
            "Existing export is incomplete: temporal validation did not pass"
        )
    if provenance.get("source_input") != str(input_root):
        raise ValueError(
            "Existing source_input mismatch; do not combine different raw roots implicitly"
        )
    legacy_audit_fields = _legacy_audit_fields(
        provenance, indexed=(output / "meta/recap_export_index.json").exists()
    )
    layout = canonical_layout(options["action_layout"])
    for key in (
        "fps",
        "image_storage",
        "action_horizon",
        "allow_dry_run",
        "allow_temporal_gaps",
        "temporal_max_jitter_ms",
        "policy_publish_max_latency_ms",
        "intervention_action_future_tolerance_ms",
    ):
        if provenance.get(key) != options[key]:
            raise ValueError(f"Existing conversion setting mismatch: {key}")
    if provenance.get("exported_action_layout") != layout:
        raise ValueError("Existing action_layout mismatch")
    if info.get("fps") != options["fps"] or info.get("robot_type") != (
        "r1pro_16d" if layout == LAYOUT_16D else "r1pro"
    ):
        raise ValueError("Existing FPS/robot_type mismatch")
    if info.get("data_path") != DEFAULT_PARQUET_PATH or info.get("video_path") != (
        DEFAULT_VIDEO_PATH if options["image_storage"] == "video" else None
    ):
        raise ValueError(
            "Existing data/video path must use standard relative v2.1 templates"
        )
    if info.get("chunks_size") != DEFAULT_CHUNK_SIZE:
        raise ValueError("Existing chunks_size mismatch")
    count, frame_count = int(info["total_episodes"]), int(info["total_frames"])
    summaries = report.get("episodes", [])
    if (
        count <= 0
        or len(summaries) != count
        or provenance.get("episodes") != count
        or provenance.get("frames") != frame_count
    ):
        raise ValueError("Existing episode/frame metadata count mismatch")
    tables = {}
    for name, key in (
        ("episodes.jsonl", "episode_index"),
        ("episodes_stats.jsonl", "episode_index"),
        ("tasks.jsonl", "task_index"),
    ):
        rows = _load_jsonl(output / "meta" / name)
        expected = info["total_tasks"] if key == "task_index" else count
        if len(rows) != expected or [row.get(key) for row in rows] != list(
            range(expected)
        ):
            raise ValueError(f"Existing metadata index mismatch: {name}")
        tables[name] = rows
    if len({row["task"] for row in tables["tasks.jsonl"]}) != info["total_tasks"]:
        raise ValueError("Existing tasks metadata contains duplicate prompts")
    image_shapes = {}
    for camera, key in CAMERA_FEATURES.items():
        feature = info["features"][key]
        shape = feature["shape"]
        if len(shape) != 3 or feature["dtype"] != options["image_storage"]:
            raise ValueError(f"Existing camera schema mismatch: {key}")
        if options["image_storage"] == "video":
            if shape[0] != 3:
                raise ValueError(f"Existing camera channels mismatch: {key}")
            image_shapes[camera] = (*shape[1:], 3)
        else:
            if shape[-1] != 3:
                raise ValueError(f"Existing camera channels mismatch: {key}")
            image_shapes[camera] = tuple(shape)
        if image_shapes[camera] != R1PRO_IMAGE_SHAPES[camera]:
            height, width, _ = R1PRO_IMAGE_SHAPES[camera]
            raise ValueError(
                f"Existing camera resolution mismatch for {camera}: expected {width}x{height}. "
                "Use a new --output directory to re-export from raw sources; "
                "existing datasets are not resized or overwritten."
            )
    expected_features = {
        **build_features(image_shapes, layout, options["image_storage"]),
        **DEFAULT_FEATURES,
    }
    for key, expected in expected_features.items():
        actual = info["features"].get(key, {})
        for field in ("dtype", "shape", "names"):
            if json.dumps(actual.get(field)) != json.dumps(expected.get(field)):
                raise ValueError(f"Existing feature schema mismatch: {key}.{field}")
    index_path = output / "meta/recap_export_index.json"
    index = _read_export_json(output, index_path.name) if index_path.exists() else None
    if index is not None and (
        index.get("schema") != "recap_r1pro_incremental_export_v1"
        or index.get("repo_id") != repo_id
        or index.get("source_input") != str(input_root)
        or len(index.get("episodes", [])) != count
    ):
        raise ValueError("Incremental index schema/repo_id/source/count mismatch")
    old_entries = []
    expected_files = set()
    offset = 0
    for i, summary in enumerate(summaries):
        path = Path(summary["episode_path"])
        if (
            summary.get("episode_index") != i
            or not path.is_relative_to(input_root)
            or path.resolve() != path
        ):
            raise ValueError("Existing raw episode identity mismatch")
        length = int(summary["frames"])
        if length <= 0 or tables["episodes.jsonl"][i]["length"] != length:
            raise ValueError("Existing episode length mismatch")
        _validate_episode_stats(
            tables["episodes_stats.jsonl"][i].get("stats", {}),
            expected_features,
            length,
        )
        relative = info["data_path"].format(
            episode_chunk=i // info["chunks_size"], episode_index=i
        )
        parquet = output / relative
        if (
            not parquet.resolve().is_relative_to(output)
            or not parquet.is_file()
            or pq.ParquetFile(parquet).metadata.num_rows != length
        ):
            raise ValueError(f"Existing parquet missing/length mismatch: {parquet}")
        expected_files.add(parquet)
        if options["image_storage"] == "video":
            for camera in CAMERA_FEATURES.values():
                relative_video = info["video_path"].format(
                    episode_chunk=i // info["chunks_size"],
                    episode_index=i,
                    video_key=camera,
                )
                video = output / relative_video
                if (
                    not video.resolve().is_relative_to(output)
                    or not video.is_file()
                    or video.stat().st_size == 0
                ):
                    raise ValueError(f"Existing video missing: {video}")
        entry = {
            "episode_index": i,
            "raw_episode_path": str(path),
            "frames": length,
            "global_offset": offset,
        }
        if index is not None:
            saved = index["episodes"][i]
            if any(
                saved.get(key) != entry[key]
                for key in ("episode_index", "raw_episode_path", "frames")
            ):
                raise ValueError("Incremental index episode identity mismatch")
            entry.update(saved)
        entry["parquet"] = parquet
        old_entries.append(entry)
        offset += length
    if (
        offset != frame_count
        or len({entry["raw_episode_path"] for entry in old_entries}) != count
    ):
        raise ValueError("Existing frame count or raw path uniqueness mismatch")
    if set((output / "data").rglob("*.parquet")) != expected_files:
        raise ValueError("Existing output contains incomplete/unindexed parquet files")
    expected_videos = count * 3 if options["image_storage"] == "video" else 0
    if (
        info.get("total_videos") != expected_videos
        or len(list(output.rglob("*.mp4"))) != expected_videos
    ):
        raise ValueError("Existing video count mismatch")
    # Immutable payloads are hard-linked into the transaction. Never allow a
    # resumed image writer to overwrite a link left at a future episode index.
    for directory in (output / "images").glob("*/episode_*"):
        suffix = directory.name.removeprefix("episode_")
        if not suffix.isdigit() or int(suffix) >= count:
            raise ValueError(
                f"Existing residual image path for an unindexed episode: {directory}"
            )
    return {
        "info": info,
        "provenance": provenance,
        "report": report,
        "entries": old_entries,
        "tasks": tables["tasks.jsonl"],
        "image_shapes": image_shapes,
        "legacy_audit_fields": legacy_audit_fields,
    }


def _validate_existing_video_headers(output: Path, old: dict) -> None:
    """Reject broken MP4 headers before irreversible source cleanup (no re-encode)."""
    import av

    info = old["info"]
    for entry in old["entries"]:
        index = entry["episode_index"]
        for camera, key in CAMERA_FEATURES.items():
            video = output / info["video_path"].format(
                episode_chunk=index // info["chunks_size"],
                episode_index=index,
                video_key=key,
            )
            try:
                with av.open(str(video)) as container:
                    if len(container.streams.video) != 1:
                        raise ValueError(
                            f"Existing video stream count mismatch: {video}"
                        )
                    stream = container.streams.video[0]
                    if (
                        stream.frames != entry["frames"]
                        or (stream.height, stream.width, 3)
                        != old["image_shapes"][camera]
                    ):
                        raise ValueError(
                            f"Existing video header/length mismatch: {video}"
                        )
            except av.error.FFmpegError as error:
                raise ValueError(
                    f"Cannot read existing video header: {video}"
                ) from error


def _validate_known_episode(
    entry: dict,
    manifest: dict,
    frames: list[dict],
    sidecar_rows: list[dict],
    old: dict,
    layout: str,
) -> None:
    """One-time legacy migration validates numeric rows and time audit, not lossy AV1 pixels."""
    episode_dir = Path(entry["raw_episode_path"])
    if len(frames) != entry["frames"]:
        raise ValueError(f"Known raw episode changed length: {episode_dir}")
    fields = [
        "observation.state",
        "action",
        "intervention_flag",
        "action_source",
        "source_segment_index",
        "is_success",
        "done",
        "timestamp",
        "index",
        "frame_index",
        "episode_index",
        "task_index",
    ]
    table = pq.read_table(entry["parquet"], columns=fields)
    expected = {
        "observation.state": [
            robot20_to_policy(frame["state20"], layout) for frame in frames
        ],
        "action": [
            robot20_to_policy(frame["_behavior_action20"], layout) for frame in frames
        ],
        "intervention_flag": [frame["intervention_flag"] for frame in frames],
        "action_source": [frame["_action_source"] for frame in frames],
        "source_segment_index": [frame["_source_segment_index"] for frame in frames],
        "is_success": [bool(manifest["is_success"])] * len(frames),
        "done": [i == len(frames) - 1 for i in range(len(frames))],
        "timestamp": np.arange(len(frames), dtype=np.float32) / old["info"]["fps"],
        "index": np.arange(
            entry["global_offset"], entry["global_offset"] + len(frames)
        ),
        "frame_index": np.arange(len(frames)),
        "episode_index": [entry["episode_index"]] * len(frames),
    }
    task_map = {row["task"]: row["task_index"] for row in old["tasks"]}
    if manifest["prompt"] not in task_map:
        raise ValueError(f"Known raw episode prompt changed: {episode_dir}")
    expected["task_index"] = [task_map[manifest["prompt"]]] * len(frames)
    for key, values in expected.items():
        actual = np.asarray(table[key].to_pylist())
        if not np.array_equal(actual, np.asarray(values, dtype=actual.dtype)):
            raise ValueError(f"Known raw episode changed: {episode_dir}, field={key}")
    for i, (frame, recorded) in enumerate(zip(frames, sidecar_rows, strict=True)):
        buffer = io.StringIO()
        _write_temporal_frame_sidecar(
            buffer,
            episode_index=entry["episode_index"],
            output_frame_index=i,
            episode_dir=episode_dir,
            manifest=manifest,
            frame=frame,
            source_policy_layout=_source_policy_layout(manifest, episode_dir),
        )
        expected_audit = json.loads(buffer.getvalue())
        for key in old["legacy_audit_fields"]:
            expected_audit.pop(key)
        if expected_audit != recorded:
            raise ValueError(
                f"Known raw episode temporal audit changed: {episode_dir}, frame={i}"
            )


def convert_dataset(
    input_root: Path,
    output_root: Path,
    repo_id: str,
    *,
    fps: int = 15,
    action_layout: str = "20d",
    image_storage: str = "image",
    action_horizon: int = 50,
    image_writer_threads: int = 8,
    image_queue_size: int = 16,
    on_temporal_jitter: str = "delete",
    isolate_episodes: bool = False,
    temporal_max_jitter_ms: float = 35.0,
    policy_publish_max_latency_ms: float = 80.0,
    intervention_action_future_tolerance_ms: float = 25.0,
    allow_temporal_gaps: bool = False,
    allow_dry_run: bool = False,
) -> tuple[int, int]:
    """Preflight sources, reject authorized bad intervals, and commit each episode."""
    if on_temporal_jitter not in {"delete", "error"}:
        raise ValueError("on_temporal_jitter must be delete or error")
    canonical_layout(action_layout)
    if not isinstance(repo_id, str) or not repo_id.strip():
        raise ValueError("repo_id must be a non-empty string")
    if any(
        type(value) is not int
        for value in (fps, action_horizon, image_writer_threads, image_queue_size)
    ):
        raise ValueError("FPS/horizon/image writer resource limits must be integers")
    if (
        fps <= 0
        or action_horizon <= 0
        or image_writer_threads < 0
        or image_queue_size <= 0
    ):
        raise ValueError("Invalid FPS/horizon/image writer resource limits")
    if image_writer_threads > 32:
        raise ValueError(
            "image_writer_threads must be <=32; use a small bounded writer pool"
        )
    if not math.isfinite(temporal_max_jitter_ms) or temporal_max_jitter_ms < 0:
        raise ValueError("temporal_max_jitter_ms must be finite and non-negative")
    if (
        not math.isfinite(policy_publish_max_latency_ms)
        or policy_publish_max_latency_ms <= 0
        or not math.isfinite(intervention_action_future_tolerance_ms)
        or intervention_action_future_tolerance_ms < 0
    ):
        raise ValueError("Temporal action tolerances are invalid")
    if image_storage not in {"image", "video"}:
        raise ValueError(f"image_storage must be image or video, got {image_storage!r}")
    options = {
        "fps": fps,
        "action_layout": action_layout,
        "image_storage": image_storage,
        "action_horizon": action_horizon,
        "image_writer_threads": image_writer_threads,
        "image_queue_size": image_queue_size,
        "temporal_max_jitter_ms": temporal_max_jitter_ms,
        "policy_publish_max_latency_ms": policy_publish_max_latency_ms,
        "intervention_action_future_tolerance_ms": intervention_action_future_tolerance_ms,
        "allow_temporal_gaps": allow_temporal_gaps,
        "allow_dry_run": allow_dry_run,
    }
    input_root = input_root.expanduser().absolute()
    if input_root.resolve() != input_root:
        raise ValueError("Input root must be canonical, without symlink aliases")
    if output_root.expanduser().is_symlink():
        raise ValueError("Output must not be a symlink")
    output_root = output_root.expanduser().resolve()
    if (
        output_root == input_root
        or output_root.is_relative_to(input_root)
        or input_root.is_relative_to(output_root)
    ):
        raise ValueError("Source and output roots must not overlap")
    load_kwargs = {
        key: value
        for key, value in options.items()
        if key
        not in {
            "action_layout",
            "image_storage",
            "image_writer_threads",
            "image_queue_size",
        }
    }
    # The source lock also prevents two new converters targeting different
    # outputs from racing a source deletion. Stop the recorder before exporting.
    with export_lock(input_root), export_lock(output_root):
        episodes = discover_episodes(input_root)
        old = (
            _existing_export(output_root, input_root, repo_id, options)
            if output_root.exists()
            else None
        )
        print(
            f"Checking {len(episodes)} accepted episode(s): fingerprinting source files; existing media will not be re-encoded",
            flush=True,
        )
        fingerprints, ids, round_policies, manifests = {}, set(), set(), {}
        for episode in episodes:
            if episode.resolve() != episode or not episode.is_relative_to(input_root):
                raise ValueError(
                    f"Source episode alias/symlink is not supported: {episode}"
                )
            manifest = _read_manifest(episode)
            _validate_manifest_category(episode, manifest, allow_dry_run=allow_dry_run)
            if (
                not isinstance(manifest.get("prompt"), str)
                or not manifest["prompt"].strip()
            ):
                raise ValueError(f"Missing/invalid prompt: {episode}")
            source_layout = _source_policy_layout(manifest, episode)
            _source_intervention_layout(manifest, episode)
            if (
                source_layout == LAYOUT_16D
                and canonical_layout(action_layout) == LAYOUT_20D
            ):
                raise ValueError(
                    f"Native 16D source cannot be exported as 20D: {episode}"
                )
            manifests[str(episode)] = manifest
            metadata = manifest.get("metadata", {})
            if "rate_hz" in metadata and metadata["rate_hz"] != fps:
                raise ValueError(
                    f"Source recording rate does not match export FPS: {episode}"
                )
            round_id, policy_id = metadata.get("round_id"), metadata.get("policy_id")
            if (
                "round_id" in metadata and (type(round_id) is not int or round_id <= 0)
            ) or (
                "policy_id" in metadata
                and (not isinstance(policy_id, str) or not policy_id.strip())
            ):
                raise ValueError(f"Invalid round_id/policy_id: {episode}")
            round_policies.add((round_id, policy_id))
            identity = manifest.get("staging_episode_id")
            if identity and identity in ids:
                raise ValueError(f"Duplicate staging_episode_id: {identity}")
            if identity:
                ids.add(identity)
            fingerprints[str(episode)] = {
                "raw_episode_path": str(episode),
                "staging_episode_id": identity,
                "sha256": fingerprint_tree(episode),
            }
        if len(round_policies) != 1:
            raise ValueError(
                "Mixed or missing round_id/policy_id labels in one conversion"
            )
        if old is not None and round_policies != {
            (old["provenance"].get("round_id"), old["provenance"].get("policy_id"))
        }:
            raise ValueError("Existing round_id/policy_id mismatch")
        entries = []
        if old is not None:
            with (output_root / "meta/recap_temporal_stitch.jsonl").open(
                encoding="utf-8"
            ) as stream:
                for entry in old["entries"]:
                    path = entry["raw_episode_path"]
                    if path not in fingerprints:
                        raise ValueError(f"Known source episode missing/moved: {path}")
                    rows = []
                    for i in range(entry["frames"]):
                        line = stream.readline()
                        if not line:
                            raise ValueError("Existing temporal sidecar is incomplete")
                        row = json.loads(line)
                        if (
                            row.get("episode_index"),
                            row.get("frame_index"),
                            row.get("raw_episode_path"),
                        ) != (entry["episode_index"], i, path):
                            raise ValueError(
                                "Existing temporal sidecar identity mismatch"
                            )
                        rows.append(row)
                    current = fingerprints[path]
                    if "sha256" in entry:
                        if (
                            entry["sha256"] != current["sha256"]
                            or entry.get("staging_episode_id")
                            != current["staging_episode_id"]
                        ):
                            raise ValueError(
                                f"Known source episode fingerprint changed: {path}"
                            )
                    else:
                        manifest, frames = load_episode(Path(path), **load_kwargs)
                        if "policy_action_layout" in old["legacy_audit_fields"] and (
                            _source_policy_layout(manifest, Path(path)) != LAYOUT_20D
                            or _source_intervention_layout(manifest, Path(path))
                            != LAYOUT_20D
                        ):
                            raise ValueError(
                                "Historical image/20D export source layout mismatch"
                            )
                        _validate_known_episode(
                            entry,
                            manifest,
                            frames,
                            rows,
                            old,
                            canonical_layout(action_layout),
                        )
                    entries.append(
                        {
                            **current,
                            "episode_index": entry["episode_index"],
                            "frames": entry["frames"],
                        }
                    )
                if stream.read().strip():
                    raise ValueError(
                        "Existing temporal sidecar has unexpected extra rows"
                    )
        known = {entry["raw_episode_path"] for entry in entries}
        pending = [path for path in episodes if str(path) not in known]
        if old is not None and not pending:
            print(
                f"No new episodes; unchanged episodes={len(entries)}, frames={old['info']['total_frames']}"
            )
            return len(entries), int(old["info"]["total_frames"])
        if old is not None:
            for key, source_layout in (
                ("source_policy_action_layouts", _source_policy_layout),
                ("source_intervention_action_layouts", _source_intervention_layout),
            ):
                actual_layouts = sorted(
                    {
                        source_layout(
                            manifests[entry["raw_episode_path"]],
                            Path(entry["raw_episode_path"]),
                        )
                        for entry in entries
                    }
                )
                previous_layouts = old["provenance"].get(key)
                if previous_layouts is not None and previous_layouts != actual_layouts:
                    raise ValueError(
                        f"Existing source layout provenance mismatch: {key}"
                    )
                old["provenance"][key] = actual_layouts
            derived = list((output_root / "meta").glob("*.parquet"))
            derived += list(output_root.glob("**/*mixture*config*.yaml"))
            derived += list((output_root / "meta").glob("*advantage*.json"))
            extra_features = (
                set(old["info"]["features"])
                - set(build_features(old["image_shapes"], action_layout, image_storage))
                - {"timestamp", "frame_index", "episode_index", "index", "task_index"}
            )
            if derived or extra_features:
                raise ValueError(
                    "Cannot append to frozen export with derived returns/advantages/features; use a new output and recompute labels"
                )
        print(
            f"[PREFLIGHT] Checking {len(pending)} new episode(s), including images; no video encoding yet",
            flush=True,
        )
        if CODEBASE_VERSION != "v2.1":
            raise RuntimeError(
                f"R1 Pro RECAP export requires LeRobot v2.1 support, got {CODEBASE_VERSION}"
            )
        if image_storage == "video":
            import av

            try:
                av.Codec("libsvtav1", "w")
            except (ValueError, av.error.FFmpegError) as error:
                raise RuntimeError(
                    "AV1 encoder libsvtav1 is unavailable in the current LeRobot/PyAV environment"
                ) from error
        rejected: dict[Path, dict] = {}
        for path in pending:
            issue = None
            try:
                manifest, frames = load_episode(path, **load_kwargs)
            except TemporalJitterError as error:
                if (
                    on_temporal_jitter != "delete"
                    or not error.deletable
                    or fps != 15
                    or allow_temporal_gaps
                    or allow_dry_run
                ):
                    raise
                manifest, frames = error.manifest, error.frames
                issue = error.audit_record()
            # Decode one image at a time. A corrupt image/shape is NOT permission
            # to delete raw data, even when the episode also has excessive jitter.
            for frame in frames:
                for camera in CAMERA_FEATURES:
                    image_path = Path(frame["_frame_root"]) / frame["images"][camera]
                    # OpenCV tolerates truncated JPEGs; Pillow's full decode
                    # must succeed before a temporal error can permit deletion.
                    try:
                        with Image.open(image_path) as image:
                            image.load()
                            validate_image_aspect_ratio(
                                image_path, image.size, R1PRO_IMAGE_SHAPES[camera]
                            )
                    except OSError as error:
                        raise OSError(
                            f"Cannot decode staging image: {image_path}"
                        ) from error
            if issue is not None:
                if (
                    manifest.get("accepted") is not True
                    or manifest.get("metadata", {}).get("rate_hz") != 15
                ):
                    raise ValueError(
                        f"Rejected source lacks accepted/15 Hz identity: {path}"
                    )
                stat = path.stat()
                rejected[path] = {
                    "schema": "recap_r1pro_rejected_episode_v1",
                    **fingerprints[str(path)],
                    **issue,
                    "source_inode": [stat.st_dev, stat.st_ino],
                    "frames": len(frames),
                    "output": str(output_root),
                }
            del frames
        audit = output_root.parent / f".{output_root.name}.rejected_episodes.jsonl"
        if rejected and old is not None and image_storage == "video":
            _validate_existing_video_headers(output_root, old)
        # Check every candidate before deleting even the first one.
        for path, record in rejected.items():
            validate_rejected_episode(input_root, path, record)
        for path, record in rejected.items():
            delete_rejected_episode(input_root, path, audit, record)
        pending = [path for path in pending if path not in rejected]
        result = (len(entries), int(old["info"]["total_frames"]) if old else 0)
        for path in pending:
            # A completed episode is the smallest independently published unit.
            # Re-read metadata before each snapshot, never roll prior commits back.
            previous = (
                _existing_export(output_root, input_root, repo_id, options)
                if output_root.exists()
                else None
            )
            if previous is not None and list((output_root / "meta").glob("*.parquet")):
                raise ValueError(
                    "Cannot append to frozen export with derived returns/advantages"
                )
            with staged_export(output_root) as working:
                if isolate_episodes:
                    from myscripts.record_tools.recap_export_worker import (
                        write_episode_isolated,
                    )

                    result = write_episode_isolated(
                        input_root, working, repo_id, path, options, previous
                    )
                else:
                    result = _write_dataset(
                        input_root,
                        working,
                        repo_id,
                        **options,
                        episode_dirs=[path],
                        previous=previous,
                    )
                current = fingerprints[str(path)]
                if fingerprint_tree(path) != current["sha256"]:
                    raise ValueError(
                        f"Source episode changed during conversion: {path}"
                    )
                summaries = _read_export_json(
                    working, "recap_temporal_stitch_report.json"
                )["episodes"]
                entry = {
                    **current,
                    "episode_index": len(entries),
                    "frames": int(summaries[-1]["frames"]),
                }
                index = {
                    "schema": "recap_r1pro_incremental_export_v1",
                    "repo_id": repo_id,
                    "source_input": str(input_root),
                    "episodes": [*entries, entry],
                }
                (working / "meta/recap_export_index.json").write_text(
                    json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            entries.append(entry)
            print(
                f"[COMMITTED] episode_index={entry['episode_index']} source={path} "
                f"total_episodes={result[0]} total_frames={result[1]}",
                flush=True,
            )
        print(
            f"Export complete: appended={len(pending)}, skipped={len(known)}, rejected_deleted={len(rejected)}, "
            f"total_episodes={result[0]}, total_frames={result[1]}"
        )
        return result


def _write_dataset(
    input_root: Path,
    output_root: Path,
    repo_id: str,
    *,
    fps: int = 15,
    action_layout: str = "20d",
    image_storage: str = "image",
    action_horizon: int = 50,
    image_writer_threads: int = 8,
    image_queue_size: int = 16,
    temporal_max_jitter_ms: float = 35.0,
    policy_publish_max_latency_ms: float = 80.0,
    intervention_action_future_tolerance_ms: float = 25.0,
    allow_temporal_gaps: bool = False,
    allow_dry_run: bool = False,
    episode_dirs: list[Path],
    previous: dict | None = None,
) -> tuple[int, int]:
    """Validate active 15 Hz segments, compress switch waits, and emit fixed-rate LeRobot."""
    input_root = input_root.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    if fps <= 0:
        raise ValueError("fps must be positive")
    if action_horizon <= 0:
        raise ValueError("action_horizon must be positive")
    if temporal_max_jitter_ms < 0:
        raise ValueError("temporal_max_jitter_ms must be non-negative")
    if (
        policy_publish_max_latency_ms <= 0
        or intervention_action_future_tolerance_ms < 0
    ):
        raise ValueError("Temporal action tolerances are invalid")
    if CODEBASE_VERSION != "v2.1":
        raise RuntimeError(
            f"R1 Pro RECAP export requires LeRobot v2.1 support, got {CODEBASE_VERSION}"
        )
    if image_storage not in ("image", "video"):
        raise ValueError(
            f"image_storage must be 'image' or 'video', got {image_storage!r}"
        )
    if image_storage == "video":
        import av

        # LeRobot v2.1 uses PyAV's encoder, not the system ffmpeg executable.
        # Fail before creating output; never silently fall back to another codec.
        try:
            av.Codec("libsvtav1", "w")
        except (ValueError, av.error.FFmpegError) as error:
            raise RuntimeError(
                "AV1 encoder libsvtav1 is unavailable in the current LeRobot/PyAV environment"
            ) from error

    layout = canonical_layout(action_layout)
    source_layouts = []
    source_intervention_layouts = []
    for episode_dir in episode_dirs:
        manifest = _read_manifest(episode_dir)
        source_layout = _source_policy_layout(manifest, episode_dir)
        source_intervention_layouts.append(
            _source_intervention_layout(manifest, episode_dir)
        )
        if source_layout == LAYOUT_16D and layout == LAYOUT_20D:
            raise ValueError(
                f"Native 16D policy episode cannot be exported as 20D training targets: {episode_dir}. "
                "Its policy torso entries are feedback only. Use --action-layout 16d."
            )
        source_layouts.append(source_layout)
    load_kwargs = {
        "fps": fps,
        "temporal_max_jitter_ms": temporal_max_jitter_ms,
        "policy_publish_max_latency_ms": policy_publish_max_latency_ms,
        "intervention_action_future_tolerance_ms": intervention_action_future_tolerance_ms,
        "action_horizon": action_horizon,
        "allow_temporal_gaps": allow_temporal_gaps,
        "allow_dry_run": allow_dry_run,
    }
    image_shapes = dict(R1PRO_IMAGE_SHAPES)
    if previous is not None and image_shapes != previous["image_shapes"]:
        raise ValueError("New episode camera resolution mismatch with existing dataset")
    if previous is not None:
        dataset = resume_local_writer(output_root, repo_id, 0)
    else:
        dataset = LeRobotDataset.create(
            repo_id=repo_id,
            root=output_root,
            robot_type="r1pro_16d" if layout == LAYOUT_16D else "r1pro",
            fps=fps,
            features=build_features(image_shapes, layout, image_storage),
            use_videos=image_storage == "video",
            image_writer_threads=0,
        )
    from myscripts.record_tools.recap_export_worker import BoundedImageWriter

    dataset.image_writer = BoundedImageWriter(image_writer_threads, image_queue_size)

    temporal_sidecar_path = output_root / "meta" / "recap_temporal_stitch.jsonl"

    prior = dict(previous["provenance"]) if previous is not None else {}
    if previous is not None:
        # Historical exports omit these sets. Reconstruct after each reload,
        # including in the isolated worker; parent-only mutations do not survive.
        for key, source_layout in (
            ("source_policy_action_layouts", _source_policy_layout),
            ("source_intervention_action_layouts", _source_intervention_layout),
        ):
            prior[key] = sorted(
                {
                    source_layout(
                        _read_manifest(Path(entry["raw_episode_path"])),
                        Path(entry["raw_episode_path"]),
                    )
                    for entry in previous["entries"]
                }
            )
    old_count = int(prior.get("episodes", 0))
    round_ids: set[int] = (
        {prior["round_id"]} if prior.get("round_id") is not None else set()
    )
    policy_ids: set[str] = {prior["policy_id"]} if prior.get("policy_id") else set()
    total_frames = int(prior.get("frames", 0))
    correction_episodes = int(prior.get("correction_episodes", 0))
    intervention_frames_total = int(prior.get("intervention_frames", 0))
    policy_frames_total = int(prior.get("policy_frames", 0))
    temporal_summaries: list[dict[str, Any]] = (
        list(previous["report"]["episodes"]) if previous is not None else []
    )

    with contextlib.ExitStack() as resources:

        def stop_writer():
            writer, dataset.image_writer = dataset.image_writer, None
            if writer is not None:
                writer.stop()

        resources.callback(stop_writer)
        temporal_stream = resources.enter_context(
            open(
                temporal_sidecar_path,
                "a" if previous is not None else "w",
                encoding="utf-8",
            )
        )
        for episode_index, (episode_dir, source_layout) in enumerate(
            zip(episode_dirs, source_layouts, strict=True), start=old_count
        ):
            manifest, frames = load_episode(episode_dir, **load_kwargs)
            if _source_policy_layout(manifest, episode_dir) != source_layout:
                raise ValueError(
                    f"Staging layout changed during conversion: {episode_dir}"
                )
            metadata = manifest.get("metadata", {})
            if "round_id" in metadata:
                round_ids.add(int(metadata["round_id"]))
            if metadata.get("policy_id"):
                policy_ids.add(str(metadata["policy_id"]))
            is_success = bool(manifest["is_success"])
            has_intervention = bool(manifest.get("has_intervention", False))
            correction_episodes += int(has_intervention)
            prompt = str(manifest["prompt"])
            summary = dict(manifest["_temporal_stitch_summary"])
            summary["episode_index"] = int(episode_index)
            summary["category"] = manifest.get("category")
            summary["outcome"] = manifest.get("outcome")
            temporal_summaries.append(summary)

            for index, frame in enumerate(frames):
                root = Path(frame["_frame_root"])
                images = {
                    feature: read_rgb(
                        root / frame["images"][camera], image_shapes[camera]
                    )
                    for camera, feature in CAMERA_FEATURES.items()
                }
                for camera, feature in CAMERA_FEATURES.items():
                    if images[feature].shape != image_shapes[camera]:
                        raise ValueError(
                            f"Image shape changed for {camera} in {episode_dir}: "
                            f"expected {image_shapes[camera]}, got {images[feature].shape}"
                        )
                intervention_flag = bool(frame["intervention_flag"])
                action_source = int(frame["_action_source"])
                source_segment_index = int(frame["_source_segment_index"])
                intervention_frames_total += int(intervention_flag)
                policy_frames_total += int(not intervention_flag)
                dataset.add_frame(
                    {
                        **images,
                        "observation.state": robot20_to_policy(
                            frame["state20"], layout
                        ),
                        "action": robot20_to_policy(
                            frame["_behavior_action20"], layout
                        ),
                        "intervention_flag": np.asarray(
                            [intervention_flag], dtype=np.bool_
                        ),
                        "action_source": np.asarray([action_source], dtype=np.int64),
                        "source_segment_index": np.asarray(
                            [source_segment_index], dtype=np.int64
                        ),
                        "is_success": np.asarray([is_success], dtype=np.bool_),
                        "done": np.asarray([index == len(frames) - 1], dtype=np.bool_),
                    },
                    task=prompt,
                    # Raw timing has already been strictly validated.  LeRobot receives
                    # an exact fixed-rate 15 Hz timeline by construction.
                    timestamp=index / fps,
                )
                _write_temporal_frame_sidecar(
                    temporal_stream,
                    episode_index=episode_index,
                    output_frame_index=index,
                    episode_dir=episode_dir,
                    manifest=manifest,
                    frame=frame,
                    source_policy_layout=source_layout,
                )
            dataset.save_episode()
            # Only new data is written; do not retain all encoded images in RAM.
            dataset.hf_dataset = dataset.create_hf_dataset()
            if image_storage == "video":
                # The upstream image writer can swallow a PNG write failure.
                # Never accept a shorter video that shifts observation/action alignment.
                for camera, feature in CAMERA_FEATURES.items():
                    video_path = output_root / dataset.meta.get_video_file_path(
                        episode_index, feature
                    )
                    with av.open(str(video_path)) as video:
                        stream = video.streams.video[0]
                        actual_frames = stream.frames
                        if (stream.height, stream.width, 3) != image_shapes[camera]:
                            raise RuntimeError(
                                f"Encoded video resolution mismatch: {video_path}"
                            )
                    if actual_frames != len(frames):
                        raise RuntimeError(
                            f"Encoded video has {actual_frames} frames, expected {len(frames)}: {video_path}"
                        )
            total_frames += len(frames)

    if len(round_ids) > 1:
        raise ValueError(f"Mixed round IDs in one conversion: {sorted(round_ids)}")
    if len(policy_ids) > 1:
        raise ValueError(f"Mixed policy IDs in one conversion: {sorted(policy_ids)}")

    provenance = {
        "schema": "recap_r1pro_provenance_v4_active_control_concat",
        "source_input": str(input_root),
        "round_id": next(iter(round_ids), None),
        "policy_id": next(iter(policy_ids), None),
        "episodes": old_count + len(episode_dirs),
        "correction_episodes": correction_episodes,
        "frames": total_frames,
        "policy_frames": policy_frames_total,
        "intervention_frames": intervention_frames_total,
        "fps": int(fps),
        "action_horizon": int(action_horizon),
        "image_storage": image_storage,
        "allow_dry_run": bool(allow_dry_run),
        "allow_temporal_gaps": bool(allow_temporal_gaps),
        "temporal_max_jitter_ms": float(temporal_max_jitter_ms),
        "policy_publish_max_latency_ms": float(policy_publish_max_latency_ms),
        "intervention_action_future_tolerance_ms": float(
            intervention_action_future_tolerance_ms
        ),
        "temporal_stitch_sidecar": temporal_sidecar_path.name,
        "timeline_semantics": "active_control_segments_concat",
        "transition_wait_recording": "excluded",
        "final_timestamp_semantics": "frame_index_divided_by_15_after_active_segment_concatenation",
        # Historical compatibility marker gates strict RECAP checks. Physical
        # target width/order is declared separately below and in the per-frame
        # sidecar; native16 raw20 torso slots are feedback-only audit values.
        "intervention_action_semantics": "absolute_robot_facing_target20",
        "raw_action_layout": LAYOUT_20D,
        "exported_action_layout": layout,
        "exported_action_semantics": (
            "absolute_policy_facing_target16"
            if layout == LAYOUT_16D
            else "absolute_robot_facing_target20"
        ),
        "source_policy_action_layouts": sorted(
            set(source_layouts) | set(prior.get("source_policy_action_layouts", []))
        ),
        "source_intervention_action_layouts": sorted(
            set(source_intervention_layouts)
            | set(prior.get("source_intervention_action_layouts", []))
        ),
        "action_source_semantics": {"0": "policy", "1": "intervention"},
        "source_segment_index_semantics": "increments_at_each_policy_intervention_boundary",
    }
    provenance_path = output_root / "meta" / "recap_provenance.json"
    provenance_path.write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report = {
        "schema": "recap_r1pro_temporal_stitch_report_v4_active_control_concat",
        "formal_conversion_passed": True,
        "fps": int(fps),
        "action_horizon": int(action_horizon),
        "nominal_period_ms": 1000.0 / fps,
        "timeline_semantics": "active_control_segments_concat",
        "strict_contiguous_logical_control_ticks": not allow_temporal_gaps,
        "strict_15hz_within_source_segments": True,
        "source_transition_wait_is_compressed": True,
        "temporal_max_jitter_ms": float(temporal_max_jitter_ms),
        "episodes": temporal_summaries,
        "global_missing_control_ticks": sum(
            int(summary["missing_control_ticks"]) for summary in temporal_summaries
        ),
        "global_same_source_max_abs_jitter_ms": max(
            (
                float(summary["same_source_max_abs_jitter_ms"])
                for summary in temporal_summaries
            ),
            default=0.0,
        ),
        "global_transition_compressed_wait_total_ms": sum(
            float(summary["transition_compressed_wait_total_ms"])
            for summary in temporal_summaries
        ),
        "global_transition_compressed_wait_max_ms": max(
            (
                float(summary["transition_compressed_wait_max_ms"])
                for summary in temporal_summaries
            ),
            default=0.0,
        ),
        "global_chunk_boundary_crossing_anchors": sum(
            int(summary["chunk_boundary_crossing_anchors"])
            for summary in temporal_summaries
        ),
        "global_policy_chunk_boundary_crossing_anchors": sum(
            int(summary["policy_chunk_boundary_crossing_anchors"])
            for summary in temporal_summaries
        ),
        "global_intervention_chunk_boundary_crossing_anchors": sum(
            int(summary["intervention_chunk_boundary_crossing_anchors"])
            for summary in temporal_summaries
        ),
        "global_chunk_truncated_by_episode_end_anchors": sum(
            int(summary["chunk_truncated_by_episode_end_anchors"])
            for summary in temporal_summaries
        ),
    }
    report_path = output_root / "meta" / "recap_temporal_stitch_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return old_count + len(episode_dirs), total_frames


def main() -> None:
    args = parse_args()
    episodes, frames = convert_dataset(
        args.input,
        args.output,
        args.repo_id,
        fps=args.fps,
        action_layout=args.action_layout,
        image_storage=args.image_storage,
        action_horizon=args.action_horizon,
        image_writer_threads=args.image_writer_threads,
        image_queue_size=args.image_queue_size,
        on_temporal_jitter=args.on_temporal_jitter,
        isolate_episodes=True,
        temporal_max_jitter_ms=args.temporal_max_jitter_ms,
        policy_publish_max_latency_ms=args.policy_publish_max_latency_ms,
        intervention_action_future_tolerance_ms=args.intervention_action_future_tolerance_ms,
        allow_temporal_gaps=args.allow_temporal_gaps,
        allow_dry_run=args.allow_dry_run,
    )
    print(f"Converted episodes={episodes}, frames={frames}, output={args.output}")


if __name__ == "__main__":
    main()
