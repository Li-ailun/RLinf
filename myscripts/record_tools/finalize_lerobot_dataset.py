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
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from lerobot.datasets.lerobot_dataset import CODEBASE_VERSION, LeRobotDataset

# Keep the existing `python myscripts/record_tools/finalize_lerobot_dataset.py` entry point.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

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
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument(
        "--image-storage",
        choices=("image", "video"),
        default="image",
        help="Use video for compact AV1 MP4 camera storage (OpenPI v2.1 style), "
        "or image for the legacy embedded-image format. Resolution and behavior labels are unchanged.",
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
    return sorted((path for path in directory.iterdir() if path.is_dir()), key=lambda path: path.name)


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


def _validate_images(frame: dict, root: Path, *, where: str) -> None:
    if set(frame.get("images", {})) != set(CAMERA_FEATURES):
        raise ValueError(f"Camera set mismatch at {where}")
    for relative in frame["images"].values():
        if not (root / relative).is_file():
            raise FileNotFoundError(root / relative)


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


def _validate_source_labels(record: dict, source: str, *, where: str) -> tuple[bool, int]:
    """Validate the two active-control training sources: POLICY=0, intervention=1."""
    if source not in {"policy", "intervention"}:
        raise ValueError(f"Unknown control_source={source!r} at {where}; expected policy/intervention")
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


def _load_raw_sources(episode_dir: Path, manifest: dict) -> tuple[dict[tuple[str, int], dict], set[tuple[str, int]]]:
    """Load every active POLICY/intervention source frame into one reference map."""
    intervention_layout = _source_intervention_layout(manifest, episode_dir)
    sources: dict[tuple[str, int], dict] = {}
    all_refs: set[tuple[str, int]] = set()

    # v7 handoff frames are intentionally not part of the new active-control contract.
    legacy_handoff_frames = _load_jsonl(episode_dir / "handoffs" / "frames.jsonl")
    declared_handoff = int(manifest.get("handoff_frame_count", len(legacy_handoff_frames)))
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
        raise ValueError(f"Correction episode has no intervention_segments: {episode_dir}")
    if not has_intervention and segments:
        raise ValueError(f"Autonomous episode unexpectedly contains intervention_segments: {episode_dir}")
    segment_indices = [int(segment.get("segment_index", -1)) for segment in segments]
    if segment_indices != list(range(len(segments))):
        raise ValueError(
            f"Intervention segment indices must be contiguous 0..N-1 in {episode_dir}: {segment_indices}"
        )

    for segment_meta in segments:
        relative_path = segment_meta.get("relative_path")
        if not relative_path:
            raise ValueError(f"Intervention segment missing relative_path: {episode_dir}")
        segment_dir = episode_dir / str(relative_path)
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
                raise ValueError(f"Non-contiguous intervention frame indices: {segment_dir}")
            _validate_source_labels(frame, "intervention", where=where)
            if int(frame.get("control_generation", -1)) != expected_generation:
                raise ValueError(f"Intervention generation mismatch at {segment_dir}:{expected_index}")
            if int(frame.get("intervention_segment_index", -1)) != expected_segment_index:
                raise ValueError(f"Intervention segment label mismatch at {segment_dir}:{expected_index}")
            state = _validate_vector20(frame, "state20", where=where)
            intervention_action = _validate_vector20(frame, "intervention_action20", where=where)
            if intervention_layout == LAYOUT_16D and not np.array_equal(intervention_action[16:], state[16:]):
                raise ValueError(f"Native intervention torso audit must equal same-frame feedback at {where}")
            _validate_images(frame, segment_dir, where=where)
            key = _source_key(source_file, expected_index)
            if key in sources:
                raise ValueError(f"Duplicate source reference: {key}")
            sources[key] = {
                **frame,
                "_frame_root": segment_dir,
                "_behavior_action20": intervention_action,
                "_action_timestamp_ns": int(frame.get("intervention_action_timestamp_ns", -1)),
            }
            all_refs.add(key)
            intervention_frames += 1

    expected_intervention_count = int(manifest.get("intervention_frame_count", intervention_frames))
    if intervention_frames != expected_intervention_count:
        raise ValueError(f"Manifest intervention_frame_count mismatch: {episode_dir}")
    if has_intervention and intervention_frames <= 0:
        raise ValueError(f"Correction episode contains no valid intervention_action frames: {episode_dir}")
    if has_intervention and len(policy_frames) <= 0:
        raise ValueError(
            f"Correction episode has no POLICY behavior frames: {episode_dir}. "
            "A pure teleoperation episode is a demonstration, not a correction episode."
        )
    return sources, all_refs


def _validate_manifest_category(episode_dir: Path, manifest: dict, *, allow_dry_run: bool) -> None:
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
        raise ValueError(f"Intervention episode must have category='correction': {episode_dir}")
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
        raise ValueError(f"Unsupported/missing timeline schema in {episode_dir}: {schema!r}")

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
    intervention_future_tolerance_ns = int(round(intervention_action_future_tolerance_ms * 1e6))
    configured_action_max_age_ns = int(
        round(float(manifest.get("metadata", {}).get("vr_target_max_age_sec", 0.2)) * 1e9)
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
        intervention_flag, action_source = _validate_source_labels(entry, source, where=where)
        segment_value = entry.get("intervention_segment_index")
        if source == "intervention":
            if segment_value is None:
                raise ValueError(f"intervention frame missing intervention_segment_index at {where}")
            intervention_segment_index = int(segment_value)
            if intervention_segment_index < 0:
                raise ValueError(f"Negative intervention_segment_index at {where}")
        else:
            if segment_value is not None:
                raise ValueError(f"POLICY frame must not carry intervention_segment_index at {where}")
            intervention_segment_index = None

        source_file = str(Path(str(entry.get("source_file", ""))).as_posix())
        source_frame_index = int(entry.get("source_frame_index", -1))
        key = _source_key(source_file, source_frame_index)
        if key in used_refs:
            raise ValueError(f"Source frame referenced more than once in timeline: {episode_dir}:{key}")
        if key not in sources:
            raise ValueError(f"Timeline references missing source frame: {episode_dir}:{key}")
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
                raise ValueError(f"Timeline/source intervention_segment_index mismatch at {where}")
        elif source_segment_value is not None:
            raise ValueError(f"POLICY source frame unexpectedly has intervention_segment_index at {where}")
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
                raise ValueError(f"Non-increasing logical control_tick_index at {where}")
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
                transition_counts[transition_type] = transition_counts.get(transition_type, 0) + 1
                if transition_type not in {"policy_to_intervention", "intervention_to_policy"}:
                    raise ValueError(f"Unsupported source transition {transition_type} at {where}")
                if previous_generation is None or generation != previous_generation + 1:
                    raise ValueError(
                        f"Controller source transition must advance control_generation exactly by one at {where}: "
                        f"{previous_generation}->{generation}"
                    )
                current_source_segment_index += 1
                transition_real_gap_ns = int(dt_ns)
                transition_compressed_wait_ns = int(max(0, dt_ns - nominal_period_ns * tick_delta))
                prev_action = np.asarray(merged[-1]["_behavior_action20"], dtype=np.float64)
                cur_action = np.asarray(source_frame["_behavior_action20"], dtype=np.float64)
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
                        "compressed_wait_ms": float(transition_compressed_wait_ns / 1e6),
                        "action_jump_l2": action_jump_l2,
                        "action_jump_linf": action_jump_linf,
                        "action_jump_mean_abs": action_jump_mean_abs,
                    }
                )
            else:
                if previous_generation is not None and generation != previous_generation:
                    raise ValueError(
                        f"control_generation changed without recorded controller-source transition at {where}: "
                        f"{previous_generation}->{generation}"
                    )
                expected_dt_ns = nominal_period_ns * tick_delta
                jitter_ns = dt_ns - expected_dt_ns
                same_source_dt_values_ns.append(int(dt_ns))
                same_source_abs_jitter_ns.append(int(abs(jitter_ns)))
                if abs(jitter_ns) > max_jitter_ns:
                    raise ValueError(
                        f"15 Hz segment jitter exceeded at {where}: dt={dt_ns / 1e6:.3f} ms, "
                        f"expected={expected_dt_ns / 1e6:.3f} ms, "
                        f"jitter={jitter_ns / 1e6:.3f} ms, limit={temporal_max_jitter_ms:.3f} ms"
                    )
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

    intervention_positions = [i for i, frame in enumerate(merged) if frame["control_source"] == "intervention"]
    first_intervention_index = intervention_positions[0] if intervention_positions else None
    last_intervention_index = intervention_positions[-1] if intervention_positions else None
    has_policy_before_first_intervention = bool(
        first_intervention_index is not None
        and any(frame["control_source"] == "policy" for frame in merged[:first_intervention_index])
    )
    has_policy_after_last_intervention = bool(
        last_intervention_index is not None
        and any(frame["control_source"] == "policy" for frame in merged[last_intervention_index + 1 :])
    )

    transition_waits_ns = [int(item["compressed_wait_ms"] * 1e6) for item in transition_audits]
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
        "policy_to_intervention_transitions": int(transition_counts.get("policy_to_intervention", 0)),
        "intervention_to_policy_transitions": int(transition_counts.get("intervention_to_policy", 0)),
        "intervention_segments": int(intervention_block_count),
        "has_policy_before_first_intervention": has_policy_before_first_intervention,
        "has_policy_after_last_intervention": has_policy_after_last_intervention,
        "first_control_tick": int(merged[0]["_control_tick_index"]),
        "last_control_tick": int(merged[-1]["_control_tick_index"]),
        "missing_control_ticks": int(missing_tick_count),
        "nominal_fps": int(fps),
        "nominal_period_ms": nominal_period_ns / 1e6,
        "same_source_max_abs_jitter_ms": (
            0.0 if not same_source_abs_jitter_ns else max(same_source_abs_jitter_ns) / 1e6
        ),
        "same_source_p95_abs_jitter_ms": (
            0.0
            if not same_source_abs_jitter_ns
            else float(np.percentile(np.asarray(same_source_abs_jitter_ns, dtype=np.float64), 95)) / 1e6
        ),
        "same_source_mean_dt_ms": (
            None
            if not same_source_dt_values_ns
            else float(np.mean(np.asarray(same_source_dt_values_ns, dtype=np.float64))) / 1e6
        ),
        "same_source_std_dt_ms": (
            None
            if not same_source_dt_values_ns
            else float(np.std(np.asarray(same_source_dt_values_ns, dtype=np.float64))) / 1e6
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


def _annotate_action_chunk_boundaries(frames: list[dict], action_horizon: int) -> dict[str, Any]:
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
        raise ValueError(f"Incomplete R1 Pro action layout metadata at {episode_dir}: missing {sorted(missing)}")

    layout = canonical_layout(metadata["policy_action_layout"])
    dim = metadata["policy_action_dim"]
    if type(dim) is not int or dim != physical_dim(layout):
        raise ValueError(f"policy_action_dim does not match {layout} at {episode_dir}: {dim!r}")
    if canonical_layout(metadata["raw_action_layout"]) != LAYOUT_20D:
        raise ValueError(f"Staging must use the raw robot-facing 20D layout: {episode_dir}")
    if metadata["policy_torso_commanded"] is not (layout == LAYOUT_20D):
        raise ValueError(f"policy_torso_commanded does not match {layout} at {episode_dir}")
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
            raise ValueError(f"intervention audit is missing action layout at {episode_dir}")
        # Historical native-policy episodes could still capture all 20 VR targets.
        return LAYOUT_20D
    layout = canonical_layout(metadata[layout_key])
    if layout != _source_policy_layout(manifest, episode_dir):
        raise ValueError(f"intervention action layout must match policy layout at {episode_dir}")
    if layout == LAYOUT_16D:
        if metadata.get(audit_key) != "feedback_only":
            raise ValueError(f"Native intervention torso audit must be feedback_only at {episode_dir}")
    elif audit_key in metadata:
        raise ValueError(f"20D intervention cannot use torso audit instead of targets at {episode_dir}")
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
    )
    summary.update(_annotate_action_chunk_boundaries(merged, action_horizon))
    manifest = {**manifest, "_temporal_stitch_summary": summary}
    return manifest, merged


def read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"Cannot decode staging image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def infer_image_shapes(frame: dict) -> dict[str, tuple[int, ...]]:
    root = Path(frame["_frame_root"])
    return {camera: read_rgb(root / frame["images"][camera]).shape for camera in CAMERA_FEATURES}


def build_features(
    image_shapes: dict[str, tuple[int, ...]], action_layout: str = "20d", image_storage: str = "image"
) -> dict:
    layout = canonical_layout(action_layout)
    dim = physical_dim(layout)
    state_names = STATE_NAMES[8:16] + STATE_NAMES[:8] if layout == LAYOUT_16D else STATE_NAMES
    action_names = [f"target_{name}" for name in state_names]
    features = {
        feature: {
            "dtype": image_storage,
            "shape": (3, *image_shapes[camera][:2]) if image_storage == "video" else image_shapes[camera],
            "names": ["channels", "height", "width"] if image_storage == "video" else ["height", "width", "channel"],
        }
        for camera, feature in CAMERA_FEATURES.items()
    }
    features.update(
        {
            "observation.state": {"dtype": "float32", "shape": (dim,), "names": state_names},
            "action": {"dtype": "float32", "shape": (dim,), "names": action_names},
            "intervention_flag": {"dtype": "bool", "shape": (1,), "names": None},
            # 0=POLICY, 1=VR/intervention.  Kept explicitly for later action-curve coloring.
            "action_source": {"dtype": "int64", "shape": (1,), "names": ["source_id"]},
            # Increments at every POLICY<->VR boundary within one episode.
            "source_segment_index": {"dtype": "int64", "shape": (1,), "names": ["segment_index"]},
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
        "intervention_action_layout": _source_intervention_layout(manifest, episode_dir),
        "intervention_torso_audit": manifest.get("metadata", {}).get("intervention_torso_audit"),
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
        "chunk_crosses_control_boundary": bool(frame["_chunk_crosses_control_boundary"]),
        "chunk_truncated_by_episode_end": bool(frame["_chunk_truncated_by_episode_end"]),
    }
    stream.write(json.dumps(record, ensure_ascii=False) + "\n")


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
    temporal_max_jitter_ms: float = 35.0,
    policy_publish_max_latency_ms: float = 80.0,
    intervention_action_future_tolerance_ms: float = 25.0,
    allow_temporal_gaps: bool = False,
    allow_dry_run: bool = False,
) -> tuple[int, int]:
    """Validate active 15 Hz segments, compress switch waits, and emit fixed-rate LeRobot."""
    input_root = input_root.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    if output_root.exists():
        raise FileExistsError(f"Output already exists; refusing to overwrite it: {output_root}")
    if fps <= 0:
        raise ValueError("fps must be positive")
    if action_horizon <= 0:
        raise ValueError("action_horizon must be positive")
    if temporal_max_jitter_ms < 0:
        raise ValueError("temporal_max_jitter_ms must be non-negative")
    if policy_publish_max_latency_ms <= 0 or intervention_action_future_tolerance_ms < 0:
        raise ValueError("Temporal action tolerances are invalid")
    if CODEBASE_VERSION != "v2.1":
        raise RuntimeError(f"R1 Pro RECAP export requires LeRobot v2.1 support, got {CODEBASE_VERSION}")
    if image_storage not in ("image", "video"):
        raise ValueError(f"image_storage must be 'image' or 'video', got {image_storage!r}")
    if image_storage == "video":
        import av

        # LeRobot v2.1 uses PyAV's encoder, not the system ffmpeg executable.
        # Fail before creating output; never silently fall back to another codec.
        try:
            av.Codec("libsvtav1", "w")
        except (ValueError, av.error.FFmpegError) as error:
            raise RuntimeError("AV1 encoder libsvtav1 is unavailable in the current LeRobot/PyAV environment") from error

    layout = canonical_layout(action_layout)
    episode_dirs = discover_episodes(input_root)
    source_layouts = []
    source_intervention_layouts = []
    for episode_dir in episode_dirs:
        manifest = _read_manifest(episode_dir)
        source_layout = _source_policy_layout(manifest, episode_dir)
        source_intervention_layouts.append(_source_intervention_layout(manifest, episode_dir))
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
    first_manifest, first_frames = load_episode(episode_dirs[0], **load_kwargs)
    del first_manifest
    image_shapes = infer_image_shapes(first_frames[0])
    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        root=output_root,
        robot_type="r1pro_16d" if layout == LAYOUT_16D else "r1pro",
        fps=fps,
        features=build_features(image_shapes, layout, image_storage),
        use_videos=image_storage == "video",
        image_writer_threads=image_writer_threads,
    )

    temporal_sidecar_path = output_root / "meta" / "recap_temporal_stitch.jsonl"

    round_ids: set[int] = set()
    policy_ids: set[str] = set()
    total_frames = 0
    correction_episodes = 0
    intervention_frames_total = 0
    policy_frames_total = 0
    temporal_summaries: list[dict[str, Any]] = []

    with contextlib.ExitStack() as resources:
        resources.callback(dataset.stop_image_writer)
        temporal_stream = resources.enter_context(open(temporal_sidecar_path, "w", encoding="utf-8"))
        for episode_index, (episode_dir, source_layout) in enumerate(
            zip(episode_dirs, source_layouts, strict=True)
        ):
            manifest, frames = load_episode(episode_dir, **load_kwargs)
            if _source_policy_layout(manifest, episode_dir) != source_layout:
                raise ValueError(f"Staging layout changed during conversion: {episode_dir}")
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
                    feature: read_rgb(root / frame["images"][camera])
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
                        "observation.state": robot20_to_policy(frame["state20"], layout),
                        "action": robot20_to_policy(frame["_behavior_action20"], layout),
                        "intervention_flag": np.asarray([intervention_flag], dtype=np.bool_),
                        "action_source": np.asarray([action_source], dtype=np.int64),
                        "source_segment_index": np.asarray([source_segment_index], dtype=np.int64),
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
            if image_storage == "video":
                # The upstream image writer can swallow a PNG write failure.
                # Never accept a shorter video that shifts observation/action alignment.
                for feature in CAMERA_FEATURES.values():
                    video_path = output_root / dataset.meta.get_video_file_path(episode_index, feature)
                    with av.open(str(video_path)) as video:
                        actual_frames = video.streams.video[0].frames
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
        "episodes": len(episode_dirs),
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
        "intervention_action_future_tolerance_ms": float(intervention_action_future_tolerance_ms),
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
        "source_policy_action_layouts": sorted(set(source_layouts)),
        "source_intervention_action_layouts": sorted(set(source_intervention_layouts)),
        "action_source_semantics": {"0": "policy", "1": "intervention"},
        "source_segment_index_semantics": "increments_at_each_policy_intervention_boundary",
    }
    provenance_path = output_root / "meta" / "recap_provenance.json"
    provenance_path.write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")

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
        "global_missing_control_ticks": sum(int(summary["missing_control_ticks"]) for summary in temporal_summaries),
        "global_same_source_max_abs_jitter_ms": max(
            (float(summary["same_source_max_abs_jitter_ms"]) for summary in temporal_summaries),
            default=0.0,
        ),
        "global_transition_compressed_wait_total_ms": sum(
            float(summary["transition_compressed_wait_total_ms"]) for summary in temporal_summaries
        ),
        "global_transition_compressed_wait_max_ms": max(
            (float(summary["transition_compressed_wait_max_ms"]) for summary in temporal_summaries),
            default=0.0,
        ),
        "global_chunk_boundary_crossing_anchors": sum(
            int(summary["chunk_boundary_crossing_anchors"]) for summary in temporal_summaries
        ),
        "global_policy_chunk_boundary_crossing_anchors": sum(
            int(summary["policy_chunk_boundary_crossing_anchors"]) for summary in temporal_summaries
        ),
        "global_intervention_chunk_boundary_crossing_anchors": sum(
            int(summary["intervention_chunk_boundary_crossing_anchors"]) for summary in temporal_summaries
        ),
        "global_chunk_truncated_by_episode_end_anchors": sum(
            int(summary["chunk_truncated_by_episode_end_anchors"]) for summary in temporal_summaries
        ),
    }
    report_path = output_root / "meta" / "recap_temporal_stitch_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(episode_dirs), total_frames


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
        temporal_max_jitter_ms=args.temporal_max_jitter_ms,
        policy_publish_max_latency_ms=args.policy_publish_max_latency_ms,
        intervention_action_future_tolerance_ms=args.intervention_action_future_tolerance_ms,
        allow_temporal_gaps=args.allow_temporal_gaps,
        allow_dry_run=args.allow_dry_run,
    )
    print(f"Converted episodes={episodes}, frames={frames}, output={args.output}")


if __name__ == "__main__":
    main()
