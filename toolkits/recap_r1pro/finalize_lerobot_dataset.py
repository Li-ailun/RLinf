#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Strictly stitch accepted R1 Pro RECAP episodes onto an exact 15 Hz LeRobot timeline.

Raw POLICY and intervention frames are intentionally stored separately.  The
append-only ``timeline.jsonl`` written during collection is authoritative.  A
formal conversion succeeds only when every raw behavior frame is referenced
exactly once and the merged behavior stream passes control-tick, monotonic-time,
controller-generation, source-transition, and action-timestamp checks.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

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
ACTION_NAMES = [f"target_{name}" for name in STATE_NAMES]
TIMELINE_SCHEMA = "recap_r1pro_behavior_timeline_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--fps", type=int, default=15)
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


def _load_raw_sources(episode_dir: Path, manifest: dict) -> tuple[dict[tuple[str, int], dict], set[tuple[str, int]]]:
    """Load every POLICY/intervention source frame and return one reference map."""
    sources: dict[tuple[str, int], dict] = {}
    all_refs: set[tuple[str, int]] = set()

    policy_frames = _load_jsonl(episode_dir / "frames.jsonl")
    expected_policy_count = int(manifest.get("policy_frame_count", len(policy_frames)))
    if len(policy_frames) != expected_policy_count:
        raise ValueError(f"Policy frame count mismatch: {episode_dir}")
    for expected_index, frame in enumerate(policy_frames):
        if int(frame.get("frame_index", -1)) != expected_index:
            raise ValueError(f"Non-contiguous policy frame indices: {episode_dir}")
        _validate_vector20(frame, "state20", where=f"{episode_dir}:policy:{expected_index}")
        action = _validate_vector20(frame, "action20", where=f"{episode_dir}:policy:{expected_index}")
        _validate_images(frame, episode_dir, where=f"{episode_dir}:policy:{expected_index}")
        if frame.get("control_source") != "policy" or bool(frame.get("intervention_flag", False)):
            raise ValueError(f"Invalid POLICY source labels at {episode_dir}:policy:{expected_index}")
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
    if has_intervention and not segments:
        raise ValueError(f"Correction episode has no intervention_segments: {episode_dir}")
    for segment_meta in segments:
        relative_path = segment_meta.get("relative_path")
        if not relative_path:
            raise ValueError(f"Intervention segment missing relative_path: {episode_dir}")
        segment_dir = episode_dir / str(relative_path)
        source_file = f"{Path(str(relative_path)).as_posix()}/frames.jsonl"
        frames = _load_jsonl(segment_dir / "frames.jsonl")
        expected_count = int(segment_meta.get("frame_count", -1))
        if len(frames) != expected_count:
            raise ValueError(f"Intervention frame count mismatch: {segment_dir}")
        expected_generation = int(segment_meta.get("control_generation", -1))
        expected_segment_index = int(segment_meta.get("segment_index", -1))
        for expected_index, frame in enumerate(frames):
            if int(frame.get("frame_index", -1)) != expected_index:
                raise ValueError(f"Non-contiguous intervention frame indices: {segment_dir}")
            if frame.get("control_source") != "intervention" or frame.get("intervention_flag") is not True:
                raise ValueError(f"Invalid intervention source labels at {segment_dir}:{expected_index}")
            if int(frame.get("control_generation", -1)) != expected_generation:
                raise ValueError(f"Intervention generation mismatch at {segment_dir}:{expected_index}")
            if int(frame.get("intervention_segment_index", -1)) != expected_segment_index:
                raise ValueError(f"Intervention segment label mismatch at {segment_dir}:{expected_index}")
            _validate_vector20(frame, "state20", where=f"{segment_dir}:{expected_index}")
            intervention_action = _validate_vector20(
                frame,
                "intervention_action20",
                where=f"{segment_dir}:{expected_index}",
            )
            _validate_images(frame, segment_dir, where=f"{segment_dir}:{expected_index}")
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
        raise ValueError(f"Missing/empty strict behavior timeline: {timeline_path}")
    if manifest.get("timeline_schema") != TIMELINE_SCHEMA:
        raise ValueError(
            f"Unsupported/missing timeline schema in {episode_dir}: {manifest.get('timeline_schema')!r}"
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
    max_abs_jitter_ns = 0
    min_dt_ns: int | None = None
    max_dt_ns: int | None = None
    missing_tick_count = 0
    transition_count = 0
    intervention_frame_count = 0

    for expected_timeline_index, entry in enumerate(timeline):
        if int(entry.get("timeline_index", -1)) != expected_timeline_index:
            raise ValueError(f"Non-contiguous timeline_index at {episode_dir}:{expected_timeline_index}")

        source = str(entry.get("control_source", ""))
        intervention_flag = bool(entry.get("intervention_flag", False))
        if source not in {"policy", "intervention"}:
            raise ValueError(f"Unknown control_source={source!r} at {episode_dir}:{expected_timeline_index}")
        if intervention_flag != (source == "intervention"):
            raise ValueError(f"control_source/intervention_flag mismatch at {episode_dir}:{expected_timeline_index}")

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
            raise ValueError(f"Negative/missing temporal field at {episode_dir}:{expected_timeline_index}")

        # Source record and timeline must describe the exact same physical sample.
        for field, expected in (
            ("control_tick_index", tick),
            ("monotonic_timestamp_ns", mono),
            ("timestamp_ns", wall),
            ("control_generation", generation),
        ):
            if int(source_frame.get(field, -1)) != expected:
                raise ValueError(
                    f"Timeline/source {field} mismatch at {episode_dir}:{expected_timeline_index}: "
                    f"timeline={expected}, source={source_frame.get(field)!r}"
                )
        if str(source_frame.get("control_source")) != source:
            raise ValueError(f"Timeline/source control_source mismatch at {episode_dir}:{expected_timeline_index}")
        if bool(source_frame.get("intervention_flag")) != intervention_flag:
            raise ValueError(f"Timeline/source intervention_flag mismatch at {episode_dir}:{expected_timeline_index}")
        if int(source_frame.get("_action_timestamp_ns", -1)) != action_timestamp_ns:
            raise ValueError(f"Timeline/source action timestamp mismatch at {episode_dir}:{expected_timeline_index}")

        source_transition = previous_source is not None and source != previous_source
        transition_type = "none"
        tick_delta = None
        dt_ns = None
        jitter_ns = None
        if previous_tick is not None and previous_mono is not None:
            tick_delta = tick - previous_tick
            if tick_delta <= 0:
                raise ValueError(f"Non-increasing control_tick_index at {episode_dir}:{expected_timeline_index}")
            if not allow_temporal_gaps and tick_delta != 1:
                raise ValueError(
                    f"Missing behavior control tick at {episode_dir}:{expected_timeline_index}: "
                    f"previous={previous_tick}, current={tick}. Formal 15 Hz stitching requires delta=1."
                )
            missing_tick_count += max(0, tick_delta - 1)

            dt_ns = mono - previous_mono
            if dt_ns <= 0:
                raise ValueError(f"Non-increasing monotonic time at {episode_dir}:{expected_timeline_index}")
            expected_dt_ns = nominal_period_ns * tick_delta
            jitter_ns = dt_ns - expected_dt_ns
            max_abs_jitter_ns = max(max_abs_jitter_ns, abs(jitter_ns))
            min_dt_ns = dt_ns if min_dt_ns is None else min(min_dt_ns, dt_ns)
            max_dt_ns = dt_ns if max_dt_ns is None else max(max_dt_ns, dt_ns)
            if abs(jitter_ns) > max_jitter_ns:
                raise ValueError(
                    f"15 Hz temporal jitter exceeded at {episode_dir}:{expected_timeline_index}: "
                    f"dt={dt_ns / 1e6:.3f} ms, expected={expected_dt_ns / 1e6:.3f} ms, "
                    f"jitter={jitter_ns / 1e6:.3f} ms, limit={temporal_max_jitter_ms:.3f} ms"
                )

            if source_transition:
                transition_count += 1
                transition_type = f"{previous_source}_to_{source}"
                if previous_generation is None or generation <= previous_generation:
                    raise ValueError(
                        f"Controller source changed without generation advance at "
                        f"{episode_dir}:{expected_timeline_index}"
                    )
            elif previous_generation is not None and generation != previous_generation:
                raise ValueError(
                    f"control_generation changed without controller-source transition at "
                    f"{episode_dir}:{expected_timeline_index}: {previous_generation}->{generation}"
                )

        # Action/source temporal integrity.
        if source == "policy":
            publish_latency_ns = action_timestamp_ns - mono
            if publish_latency_ns < 0:
                raise ValueError(f"POLICY publish predates control tick at {episode_dir}:{expected_timeline_index}")
            if publish_latency_ns > max_policy_latency_ns:
                raise ValueError(
                    f"POLICY publish latency too large at {episode_dir}:{expected_timeline_index}: "
                    f"{publish_latency_ns / 1e6:.3f} ms > {policy_publish_max_latency_ms:.3f} ms"
                )
            intervention_action_age_ns = None
        else:
            intervention_frame_count += 1
            intervention_action_age_ns = mono - action_timestamp_ns
            if intervention_action_age_ns < -intervention_future_tolerance_ns:
                raise ValueError(
                    f"intervention_action timestamp is too far after control tick at "
                    f"{episode_dir}:{expected_timeline_index}: "
                    f"{-intervention_action_age_ns / 1e6:.3f} ms"
                )
            if intervention_action_age_ns > configured_action_max_age_ns:
                raise ValueError(
                    f"intervention_action too stale at {episode_dir}:{expected_timeline_index}: "
                    f"age={intervention_action_age_ns / 1e6:.3f} ms > "
                    f"configured={configured_action_max_age_ns / 1e6:.3f} ms"
                )
            publish_latency_ns = None

        merged.append(
            {
                **source_frame,
                "_merged_index": expected_timeline_index,
                "_timeline_index": expected_timeline_index,
                "_control_tick_index": tick,
                "_monotonic_timestamp_ns": mono,
                "_wall_timestamp_ns": wall,
                "_control_generation": generation,
                "_source_transition": source_transition,
                "_transition_type": transition_type,
                "_tick_delta": tick_delta,
                "_dt_ns": dt_ns,
                "_jitter_ns": jitter_ns,
                "_action_timestamp_ns": action_timestamp_ns,
                "_policy_publish_latency_ns": publish_latency_ns,
                "_intervention_action_age_ns": intervention_action_age_ns,
                "intervention_flag": intervention_flag,
                "control_source": source,
            }
        )
        previous_tick = tick
        previous_mono = mono
        previous_source = source
        previous_generation = generation

    if used_refs != all_source_refs:
        missing = sorted(all_source_refs - used_refs)
        extra = sorted(used_refs - all_source_refs)
        raise ValueError(
            f"Timeline does not cover raw behavior frames exactly once in {episode_dir}: "
            f"unreferenced={missing[:5]}, unexpected={extra[:5]}"
        )

    first_tick = int(merged[0]["_control_tick_index"])
    last_tick = int(merged[-1]["_control_tick_index"])
    observed_span_ns = int(merged[-1]["_monotonic_timestamp_ns"] - merged[0]["_monotonic_timestamp_ns"])
    expected_span_ns = nominal_period_ns * max(0, last_tick - first_tick)
    summary = {
        "episode_path": str(episode_dir),
        "frames": len(merged),
        "policy_frames": len(merged) - intervention_frame_count,
        "intervention_frames": intervention_frame_count,
        "source_transitions": transition_count,
        "first_control_tick": first_tick,
        "last_control_tick": last_tick,
        "missing_control_ticks": missing_tick_count,
        "nominal_fps": int(fps),
        "nominal_period_ms": nominal_period_ns / 1e6,
        "observed_span_ms": observed_span_ns / 1e6,
        "expected_span_ms": expected_span_ns / 1e6,
        "max_abs_jitter_ms": max_abs_jitter_ns / 1e6,
        "min_dt_ms": None if min_dt_ns is None else min_dt_ns / 1e6,
        "max_dt_ms": None if max_dt_ns is None else max_dt_ns / 1e6,
        "strict_contiguous_control_ticks": not allow_temporal_gaps,
        "temporal_max_jitter_ms": float(temporal_max_jitter_ms),
    }
    return merged, summary


def load_episode(
    episode_dir: Path,
    *,
    fps: int = 15,
    temporal_max_jitter_ms: float = 35.0,
    policy_publish_max_latency_ms: float = 80.0,
    intervention_action_future_tolerance_ms: float = 25.0,
    allow_temporal_gaps: bool = False,
    allow_dry_run: bool = False,
) -> tuple[dict, list[dict]]:
    """Load, fully audit, and stitch one complete accepted behavior trajectory."""
    manifest_path = episode_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {episode_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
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


def build_features(image_shapes: dict[str, tuple[int, ...]]) -> dict:
    features = {
        feature: {
            "dtype": "image",
            "shape": image_shapes[camera],
            "names": ["height", "width", "channel"],
        }
        for camera, feature in CAMERA_FEATURES.items()
    }
    features.update(
        {
            "observation.state": {"dtype": "float32", "shape": (20,), "names": STATE_NAMES},
            "action": {"dtype": "float32", "shape": (20,), "names": ACTION_NAMES},
            # This is the RECAP correction label used later to force expert intervention frames positive.
            "intervention_flag": {"dtype": "bool", "shape": (1,), "names": None},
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
) -> None:
    record = {
        "episode_index": int(episode_index),
        "frame_index": int(output_frame_index),
        "raw_episode_path": str(episode_dir),
        "category": manifest.get("category"),
        "outcome": manifest.get("outcome"),
        "timeline_index": int(frame["_timeline_index"]),
        "control_tick_index": int(frame["_control_tick_index"]),
        "monotonic_timestamp_ns": int(frame["_monotonic_timestamp_ns"]),
        "timestamp_ns": int(frame["_wall_timestamp_ns"]),
        "control_source": str(frame["control_source"]),
        "intervention_flag": bool(frame["intervention_flag"]),
        "control_generation": int(frame["_control_generation"]),
        "source_transition": bool(frame["_source_transition"]),
        "transition_type": str(frame["_transition_type"]),
        "tick_delta": frame["_tick_delta"],
        "dt_ns": frame["_dt_ns"],
        "jitter_ns": frame["_jitter_ns"],
        "action_timestamp_ns": int(frame["_action_timestamp_ns"]),
        "policy_publish_latency_ns": frame["_policy_publish_latency_ns"],
        "intervention_action_age_ns": frame["_intervention_action_age_ns"],
    }
    stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def convert_dataset(
    input_root: Path,
    output_root: Path,
    repo_id: str,
    *,
    fps: int = 15,
    image_writer_threads: int = 8,
    temporal_max_jitter_ms: float = 35.0,
    policy_publish_max_latency_ms: float = 80.0,
    intervention_action_future_tolerance_ms: float = 25.0,
    allow_temporal_gaps: bool = False,
    allow_dry_run: bool = False,
) -> tuple[int, int]:
    """Strictly validate raw timing, then emit an exact fixed-rate LeRobot dataset."""
    input_root = input_root.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    if output_root.exists():
        raise FileExistsError(f"Output already exists; refusing to overwrite it: {output_root}")
    if fps <= 0:
        raise ValueError("fps must be positive")
    if temporal_max_jitter_ms < 0:
        raise ValueError("temporal_max_jitter_ms must be non-negative")
    if policy_publish_max_latency_ms <= 0 or intervention_action_future_tolerance_ms < 0:
        raise ValueError("Temporal action tolerances are invalid")

    episode_dirs = discover_episodes(input_root)
    load_kwargs = dict(
        fps=fps,
        temporal_max_jitter_ms=temporal_max_jitter_ms,
        policy_publish_max_latency_ms=policy_publish_max_latency_ms,
        intervention_action_future_tolerance_ms=intervention_action_future_tolerance_ms,
        allow_temporal_gaps=allow_temporal_gaps,
        allow_dry_run=allow_dry_run,
    )
    first_manifest, first_frames = load_episode(episode_dirs[0], **load_kwargs)
    del first_manifest
    image_shapes = infer_image_shapes(first_frames[0])
    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        root=output_root,
        robot_type="r1pro",
        fps=fps,
        features=build_features(image_shapes),
        use_videos=False,
        image_writer_threads=image_writer_threads,
    )

    temporal_sidecar_path = output_root / "meta" / "recap_temporal_stitch.jsonl"
    temporal_sidecar_path.parent.mkdir(parents=True, exist_ok=True)

    round_ids: set[int] = set()
    policy_ids: set[str] = set()
    total_frames = 0
    correction_episodes = 0
    intervention_frames_total = 0
    temporal_summaries: list[dict[str, Any]] = []

    with open(temporal_sidecar_path, "w", encoding="utf-8") as temporal_stream:
        for episode_index, episode_dir in enumerate(episode_dirs):
            manifest, frames = load_episode(episode_dir, **load_kwargs)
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
                intervention_frames_total += int(intervention_flag)
                dataset.add_frame(
                    {
                        **images,
                        "observation.state": np.asarray(frame["state20"], dtype=np.float32),
                        "action": np.asarray(frame["_behavior_action20"], dtype=np.float32),
                        "intervention_flag": np.asarray([intervention_flag], dtype=np.bool_),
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
                )
            dataset.save_episode()
            total_frames += len(frames)

    if len(round_ids) > 1:
        raise ValueError(f"Mixed round IDs in one conversion: {sorted(round_ids)}")
    if len(policy_ids) > 1:
        raise ValueError(f"Mixed policy IDs in one conversion: {sorted(policy_ids)}")

    provenance = {
        "source_input": str(input_root),
        "round_id": next(iter(round_ids), None),
        "policy_id": next(iter(policy_ids), None),
        "episodes": len(episode_dirs),
        "correction_episodes": correction_episodes,
        "frames": total_frames,
        "intervention_frames": intervention_frames_total,
        "fps": int(fps),
        "allow_dry_run": bool(allow_dry_run),
        "allow_temporal_gaps": bool(allow_temporal_gaps),
        "temporal_max_jitter_ms": float(temporal_max_jitter_ms),
        "policy_publish_max_latency_ms": float(policy_publish_max_latency_ms),
        "intervention_action_future_tolerance_ms": float(intervention_action_future_tolerance_ms),
        "temporal_stitch_sidecar": temporal_sidecar_path.name,
        "intervention_action_semantics": "absolute_robot_facing_target20",
    }
    provenance_path = output_root / "meta" / "recap_provenance.json"
    provenance_path.write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")

    report = {
        "schema": "recap_r1pro_temporal_stitch_report_v1",
        "formal_conversion_passed": True,
        "fps": int(fps),
        "nominal_period_ms": 1000.0 / fps,
        "strict_contiguous_control_ticks": not allow_temporal_gaps,
        "temporal_max_jitter_ms": float(temporal_max_jitter_ms),
        "episodes": temporal_summaries,
        "global_max_abs_jitter_ms": max(
            (float(summary["max_abs_jitter_ms"]) for summary in temporal_summaries),
            default=0.0,
        ),
        "global_missing_control_ticks": sum(
            int(summary["missing_control_ticks"]) for summary in temporal_summaries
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
