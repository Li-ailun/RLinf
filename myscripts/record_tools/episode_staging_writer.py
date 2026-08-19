#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Crash-recoverable staging writer for R1 Pro RECAP mixed episodes.

The writer keeps POLICY and intervention frames in separate append-only files and
writes one authoritative ``timeline.jsonl``.  Controller-switch waiting intervals
are deliberately not recorded.  The timeline therefore indexes only active
15 Hz behavior samples; conversion concatenates those active-control segments
onto the final logical 15 Hz LeRobot timeline while retaining raw monotonic time
for transition-gap audits.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np

CAMERA_NAMES = ("cam_high", "cam_left_wrist", "cam_right_wrist")
_EPISODE_RE = re.compile(r"episode(\d+)$")
TIMELINE_SCHEMA = "recap_r1pro_active_control_timeline_v2"


def ensure_round_manifest(root: Path | str, *, round_id: int, policy_id: str, prompt: str) -> Path:
    """Create or validate immutable provenance for one rollout round."""
    root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    if round_id <= 0:
        raise ValueError("round_id must be positive")
    if not policy_id.strip():
        raise ValueError("policy_id must be non-empty")
    if not prompt.strip():
        raise ValueError("prompt must be non-empty")
    path = root / "round_manifest.json"
    expected = {"round_id": int(round_id), "policy_id": policy_id.strip(), "prompt": prompt.strip()}
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        for key, value in expected.items():
            if existing.get(key) != value:
                raise RuntimeError(
                    f"Round provenance mismatch for {path}: {key}={existing.get(key)!r}, requested={value!r}. "
                    "Use a new --round-id when changing policy or prompt."
                )
        return path
    payload = {**expected, "created_at_ns": time.time_ns()}
    tmp = root / f".round_manifest.{uuid.uuid4().hex}.tmp"
    with open(tmp, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    return path


def _next_episode_path(directory: Path) -> Path:
    """Return the next independent episodeNNN path for one leaf category."""
    directory.mkdir(parents=True, exist_ok=True)
    used = []
    for path in directory.iterdir():
        if not path.is_dir():
            continue
        match = _EPISODE_RE.fullmatch(path.name)
        if match:
            used.append(int(match.group(1)))
    next_index = max(used, default=-1) + 1
    return directory / f"episode{next_index:03d}"


class EpisodeStagingWriter:
    """Stage one complete behavior attempt and route it after S/F + A/D/Q."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve()
        self.partial_root = self.root / ".partial"
        self.accepted_root = self.root / "accepted"
        self.discarded_root = self.root / "discarded"
        for directory in (
            self.partial_root,
            self.accepted_root / "success",
            self.accepted_root / "failure",
            self.accepted_root / "correction" / "success",
            self.accepted_root / "correction" / "failure",
            self.discarded_root,
        ):
            directory.mkdir(parents=True, exist_ok=True)

        self.episode_id: str | None = None
        self.episode_dir: Path | None = None
        self._frames_file = None
        self._timeline_file = None
        self._frame_count = 0
        self._intervention_requested = False
        self._timeline_count = 0
        self._last_timeline_control_tick: int | None = None
        self._last_timeline_monotonic_ns: int | None = None
        self._manifest: dict[str, Any] = {}
        self._has_intervention = False
        self._intervention_segments: list[dict[str, Any]] = []
        self._active_intervention: dict[str, Any] | None = None
        self._intervention_file = None
        self._recording_paused = False

    @property
    def active(self) -> bool:
        return self.episode_dir is not None

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def intervention_requested(self) -> bool:
        return self._intervention_requested

    @property
    def timeline_frame_count(self) -> int:
        return self._timeline_count

    @property
    def has_intervention(self) -> bool:
        return self._has_intervention

    @property
    def recording_paused(self) -> bool:
        return bool(self._recording_paused)

    @property
    def last_timeline_control_tick(self) -> int | None:
        return self._last_timeline_control_tick

    @property
    def intervention_frame_count(self) -> int:
        return sum(int(segment.get("frame_count", 0)) for segment in self._intervention_segments) + (
            0 if self._active_intervention is None else int(self._active_intervention.get("frame_count", 0))
        )

    def start(self, *, prompt: str, metadata: dict[str, Any] | None = None) -> str:
        if self.active:
            raise RuntimeError("Cannot start an episode while another is active")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("A non-empty prompt is required")

        episode_id = f"attempt_{time.time_ns()}_{uuid.uuid4().hex[:8]}"
        episode_dir = self.partial_root / episode_id
        episode_dir.mkdir(parents=False, exist_ok=False)
        for camera in CAMERA_NAMES:
            (episode_dir / "images" / camera).mkdir(parents=True)

        self._frames_file = open(episode_dir / "frames.jsonl", "a", encoding="utf-8")  # noqa: SIM115
        self._timeline_file = open(episode_dir / "timeline.jsonl", "a", encoding="utf-8")  # noqa: SIM115
        self.episode_id = episode_id
        self.episode_dir = episode_dir
        self._frame_count = 0
        self._intervention_requested = False
        self._timeline_count = 0
        self._last_timeline_control_tick = None
        self._last_timeline_monotonic_ns = None
        self._manifest = {
            "staging_episode_id": episode_id,
            "prompt": prompt,
            "started_at_ns": time.time_ns(),
            "started_monotonic_ns": time.monotonic_ns(),
            "timeline_schema": TIMELINE_SCHEMA,
            "metadata": metadata or {},
        }
        self._has_intervention = False
        self._intervention_segments = []
        self._active_intervention = None
        self._intervention_file = None
        self._recording_paused = False
        return episode_id

    def append_frame(
        self,
        *,
        images: dict[str, np.ndarray],
        state20: np.ndarray,
        action20: np.ndarray,
        raw_action20: np.ndarray,
        timestamp_ns: int,
        monotonic_timestamp_ns: int,
        control_tick_index: int,
        control_generation: int,
        policy_publish_monotonic_ns: int,
        safety: str,
        action_chunk_index: int,
        policy_query_id: int,
        requested_control_mode: int | None = None,
        control_phase: str = "policy_active",
    ) -> int:
        """Append one POLICY frame and atomically index it in the behavior timeline."""
        self._require_recording_open()
        state = self._vector20(state20, "state20")
        action = self._vector20(action20, "action20")
        raw_action = self._vector20(raw_action20, "raw_action20")
        frame_index = self._frame_count
        image_paths = self._write_images(images, self.episode_dir / "images", frame_index, self.episode_dir)
        record = {
            "frame_index": frame_index,
            "timestamp_ns": int(timestamp_ns),
            "monotonic_timestamp_ns": int(monotonic_timestamp_ns),
            "control_tick_index": int(control_tick_index),
            "control_generation": int(control_generation),
            "images": image_paths,
            "state20": state.tolist(),
            "action20": action.tolist(),
            "raw_action20": raw_action.tolist(),
            "safety": str(safety),
            "action_chunk_index": int(action_chunk_index),
            "policy_query_id": int(policy_query_id),
            "policy_publish_monotonic_ns": int(policy_publish_monotonic_ns),
            "control_source": "policy",
            "action_source": 0,
            "intervention_flag": False,
            "requested_control_mode": requested_control_mode,
            "control_phase": str(control_phase),
        }
        self._write_jsonl(self._frames_file, record)
        self._append_timeline(
            control_tick_index=control_tick_index,
            monotonic_timestamp_ns=monotonic_timestamp_ns,
            timestamp_ns=timestamp_ns,
            control_generation=control_generation,
            control_source="policy",
            intervention_flag=False,
            source_file="frames.jsonl",
            source_frame_index=frame_index,
            action_timestamp_ns=policy_publish_monotonic_ns,
            intervention_segment_index=None,
            requested_control_mode=requested_control_mode,
            control_phase=control_phase,
        )
        self._frame_count += 1
        return frame_index

    def note_intervention_request(self) -> None:
        self._require_recording_open()
        self._intervention_requested = True

    def start_intervention_segment(
        self,
        *,
        control_generation: int,
        started_at_ns: int | None = None,
        started_monotonic_ns: int | None = None,
    ) -> int:
        """Mark one VR takeover and create an independent intervention source segment."""
        self._require_recording_open()
        if self._active_intervention is not None:
            if int(self._active_intervention["control_generation"]) == int(control_generation):
                return int(self._active_intervention["segment_index"])
            self.end_intervention_segment(reason="control_generation_changed")

        self._intervention_requested = True
        self._has_intervention = True
        segment_index = len(self._intervention_segments)
        segment_dir = self.episode_dir / "interventions" / f"segment_{segment_index:03d}"
        for camera in CAMERA_NAMES:
            (segment_dir / "images" / camera).mkdir(parents=True, exist_ok=True)
        self._intervention_file = open(segment_dir / "frames.jsonl", "a", encoding="utf-8")  # noqa: SIM115
        self._active_intervention = {
            "segment_index": segment_index,
            "control_generation": int(control_generation),
            "started_at_ns": int(time.time_ns() if started_at_ns is None else started_at_ns),
            "started_monotonic_ns": int(
                time.monotonic_ns() if started_monotonic_ns is None else started_monotonic_ns
            ),
            "frame_count": 0,
            "invalid_intervention_action_count": 0,
            "relative_path": str(segment_dir.relative_to(self.episode_dir)),
        }
        return segment_index

    def note_invalid_intervention_action(self) -> None:
        if self._active_intervention is not None:
            self._active_intervention["invalid_intervention_action_count"] = int(
                self._active_intervention.get("invalid_intervention_action_count", 0)
            ) + 1

    def append_intervention_frame(
        self,
        *,
        images: dict[str, np.ndarray],
        state20: np.ndarray,
        intervention_action20: np.ndarray,
        timestamp_ns: int,
        monotonic_timestamp_ns: int,
        control_tick_index: int,
        control_generation: int,
        intervention_action_timestamp_ns: int,
        requested_control_mode: int | None = 0,
        control_phase: str = "intervention_active",
    ) -> int:
        """Append one intervention frame and index it on the same behavior timeline."""
        self._require_recording_open()
        if self._active_intervention is None or self._intervention_file is None:
            raise RuntimeError("No active intervention segment")
        if int(control_generation) != int(self._active_intervention["control_generation"]):
            raise RuntimeError("Intervention control_generation changed without a segment boundary")

        state = self._vector20(state20, "state20")
        intervention_action = self._vector20(intervention_action20, "intervention_action20")
        frame_index = int(self._active_intervention["frame_count"])
        segment_index = int(self._active_intervention["segment_index"])
        segment_dir = self.episode_dir / self._active_intervention["relative_path"]
        image_paths = self._write_images(images, segment_dir / "images", frame_index, segment_dir)
        record = {
            "frame_index": frame_index,
            "timestamp_ns": int(timestamp_ns),
            "monotonic_timestamp_ns": int(monotonic_timestamp_ns),
            "control_tick_index": int(control_tick_index),
            "control_generation": int(control_generation),
            "images": image_paths,
            "state20": state.tolist(),
            "intervention_action20": intervention_action.tolist(),
            "control_source": "intervention",
            "action_source": 1,
            "intervention_flag": True,
            "requested_control_mode": requested_control_mode,
            "control_phase": str(control_phase),
            "intervention_segment_index": segment_index,
            "intervention_action_timestamp_ns": int(intervention_action_timestamp_ns),
        }
        self._write_jsonl(self._intervention_file, record)
        self._append_timeline(
            control_tick_index=control_tick_index,
            monotonic_timestamp_ns=monotonic_timestamp_ns,
            timestamp_ns=timestamp_ns,
            control_generation=control_generation,
            control_source="intervention",
            intervention_flag=True,
            source_file=f"{self._active_intervention['relative_path']}/frames.jsonl",
            source_frame_index=frame_index,
            action_timestamp_ns=intervention_action_timestamp_ns,
            intervention_segment_index=segment_index,
            requested_control_mode=requested_control_mode,
            control_phase=control_phase,
        )
        self._active_intervention["frame_count"] = frame_index + 1
        return frame_index

    def end_intervention_segment(
        self,
        *,
        reason: str = "vr_released",
        finished_at_ns: int | None = None,
        finished_monotonic_ns: int | None = None,
    ) -> None:
        if self._active_intervention is None:
            return
        if self._intervention_file is not None:
            self._sync_and_close(self._intervention_file)
            self._intervention_file = None
        segment = dict(self._active_intervention)
        segment["finished_at_ns"] = int(time.time_ns() if finished_at_ns is None else finished_at_ns)
        segment["finished_monotonic_ns"] = int(
            time.monotonic_ns() if finished_monotonic_ns is None else finished_monotonic_ns
        )
        segment["end_reason"] = str(reason)
        self._intervention_segments.append(segment)
        self._active_intervention = None

    def pause_recording(
        self,
        *,
        outcome: str | None,
        reason: str,
        paused_at_ns: int | None = None,
        paused_monotonic_ns: int | None = None,
    ) -> None:
        """Seal the episode behavior boundary without routing the attempt yet.

        S/F uses this immediately.  The raw files remain open for crash recovery
        and later A/D/Q disposition, but every behavior append API becomes
        fail-closed so reset/post-outcome commands can never enter the episode.
        Emergency stop may use ``outcome=None`` because it cannot be accepted.
        """
        self._require_active()
        normalized_outcome = None if outcome is None else str(outcome).strip().lower()
        if normalized_outcome not in {None, "success", "failure"}:
            raise ValueError(f"Unsupported episode outcome: {outcome!r}")
        if self._recording_paused:
            existing = self._manifest.get("operator_outcome")
            if normalized_outcome is not None and existing not in {None, normalized_outcome}:
                raise RuntimeError(
                    f"Episode already paused with outcome={existing!r}, cannot change to {normalized_outcome!r}"
                )
            return

        pause_wall_ns = time.time_ns() if paused_at_ns is None else int(paused_at_ns)
        pause_mono_ns = time.monotonic_ns() if paused_monotonic_ns is None else int(paused_monotonic_ns)
        self.end_intervention_segment(
            reason=str(reason),
            finished_at_ns=pause_wall_ns,
            finished_monotonic_ns=pause_mono_ns,
        )
        self._recording_paused = True
        self._manifest.update(
            {
                "recording_paused": True,
                "recording_pause_reason": str(reason),
                "operator_outcome": normalized_outcome,
                "recording_paused_at_ns": pause_wall_ns,
                "recording_paused_monotonic_ns": pause_mono_ns,
                "episode_end_control_tick_index": self._last_timeline_control_tick,
                "timeline_frame_count_at_pause": int(self._timeline_count),
                "policy_frame_count_at_pause": int(self._frame_count),
                "intervention_frame_count_at_pause": int(self.intervention_frame_count),
            }
        )

    def finalize_accept(self, *, outcome: str | None) -> Path:
        """Accept one S/F-sealed attempt after reset and operator review."""
        self._require_active()
        if not self._recording_paused:
            raise RuntimeError("Refusing to accept an episode before S/F sealed its recording boundary")
        if self._timeline_count <= 0:
            raise RuntimeError("Refusing to accept an episode with zero recorded behavior frames")
        self.end_intervention_segment(reason="episode_accepted")
        if outcome not in {"success", "failure"}:
            raise ValueError("Accepted episodes require outcome='success' or 'failure'")
        normalized_outcome = str(outcome)
        recorded_outcome = self._manifest.get("operator_outcome")
        if recorded_outcome != normalized_outcome:
            raise RuntimeError(
                f"Outcome changed after episode pause: recorded={recorded_outcome!r}, finalize={normalized_outcome!r}"
            )
        if self._intervention_requested and not self._has_intervention:
            raise RuntimeError(
                "Intervention was requested but no strict intervention_action frame was recorded; "
                "this attempt must be discarded."
            )
        if self._has_intervention:
            category = "correction"
            destination_root = self.accepted_root / "correction" / normalized_outcome
        else:
            category = normalized_outcome
            destination_root = self.accepted_root / normalized_outcome
        return self._finalize(
            accepted=True,
            category=category,
            outcome=normalized_outcome,
            discard_reason=None,
            destination_root=destination_root,
        )

    def finalize_discard(self, *, reason: str = "operator_discard") -> Path:
        self._require_active()
        self.end_intervention_segment(reason="episode_discarded")
        return self._finalize(
            accepted=False,
            category="discarded",
            outcome=None,
            discard_reason=str(reason),
            destination_root=self.discarded_root,
        )

    def abort_to_discarded(self, reason: str) -> Path | None:
        if not self.active:
            return None
        self._manifest["abort_reason"] = str(reason)
        return self.finalize_discard(reason=reason)

    def close(self) -> None:
        if self.active:
            self.abort_to_discarded("writer_closed")

    def _append_timeline(
        self,
        *,
        control_tick_index: int,
        monotonic_timestamp_ns: int,
        timestamp_ns: int,
        control_generation: int,
        control_source: str,
        intervention_flag: bool,
        source_file: str,
        source_frame_index: int,
        action_timestamp_ns: int,
        intervention_segment_index: int | None,
        requested_control_mode: int | None,
        control_phase: str,
    ) -> None:
        if self._timeline_file is None:
            raise RuntimeError("Timeline is not open")
        tick = int(control_tick_index)
        mono = int(monotonic_timestamp_ns)
        if tick < 0 or mono < 0:
            raise ValueError("control_tick_index and monotonic_timestamp_ns must be non-negative")
        if self._last_timeline_control_tick is not None and tick != self._last_timeline_control_tick + 1:
            raise RuntimeError(
                f"Non-contiguous logical behavior tick: previous={self._last_timeline_control_tick}, current={tick}"
            )
        if self._last_timeline_monotonic_ns is not None and mono <= self._last_timeline_monotonic_ns:
            raise RuntimeError(
                f"Non-increasing behavior monotonic timestamp: {mono} <= {self._last_timeline_monotonic_ns}"
            )
        record = {
            "timeline_index": int(self._timeline_count),
            "control_tick_index": tick,
            "monotonic_timestamp_ns": mono,
            "timestamp_ns": int(timestamp_ns),
            "control_generation": int(control_generation),
            "control_source": str(control_source),
            "action_source": 1 if bool(intervention_flag) else 0,
            "intervention_flag": bool(intervention_flag),
            "requested_control_mode": requested_control_mode,
            "control_phase": str(control_phase),
            "source_file": str(source_file),
            "source_frame_index": int(source_frame_index),
            "action_timestamp_ns": int(action_timestamp_ns),
            "intervention_segment_index": (
                None if intervention_segment_index is None else int(intervention_segment_index)
            ),
        }
        self._write_jsonl(self._timeline_file, record)
        self._timeline_count += 1
        self._last_timeline_control_tick = tick
        self._last_timeline_monotonic_ns = mono

    def _finalize(
        self,
        *,
        accepted: bool,
        category: str,
        outcome: str | None,
        discard_reason: str | None,
        destination_root: Path,
    ) -> Path:
        self._close_files()
        destination = _next_episode_path(destination_root)
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite finalized episode: {destination}")
        total_intervention_frames = sum(
            int(segment.get("frame_count", 0)) for segment in self._intervention_segments
        )
        if self._timeline_count != self._frame_count + total_intervention_frames:
            raise RuntimeError(
                "Timeline/source count mismatch before finalization: "
                f"timeline={self._timeline_count}, policy={self._frame_count}, "
                f"intervention={total_intervention_frames}"
            )
        manifest = {
            **self._manifest,
            "finished_at_ns": time.time_ns(),
            "finished_monotonic_ns": time.monotonic_ns(),
            "final_episode_name": destination.name,
            "accepted": bool(accepted),
            "category": category,
            "outcome": outcome,
            "is_success": True if outcome == "success" else False if outcome == "failure" else None,
            "intervention_requested": bool(self._intervention_requested),
            "has_intervention": bool(self._has_intervention),
            "policy_frame_count": int(self._frame_count),
            "intervention_frame_count": int(total_intervention_frames),
            "timeline_frame_count": int(self._timeline_count),
            "intervention_count": len(self._intervention_segments),
            "intervention_segments": self._intervention_segments,
            "discard_reason": discard_reason,
            "temporal_stitch_contract": {
                "schema": TIMELINE_SCHEMA,
                "primary_order_key": "control_tick_index",
                "validation_clock": "monotonic_timestamp_ns",
                "wall_clock_field": "timestamp_ns",
                "formal_output_rate_hz": float(self._manifest.get("metadata", {}).get("rate_hz", 15.0)),
                "timeline_semantics": "active_control_segments_concat",
                "transition_wait_recording": "excluded",
                "require_unique_source_reference": True,
                "require_contiguous_control_ticks": True,
                "require_15hz_within_each_control_source_segment": True,
            },
        }
        manifest_path = self.episode_dir / "manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.rename(self.episode_dir, destination)
        self._reset()
        return destination

    def _write_images(
        self,
        images: dict[str, np.ndarray],
        image_root: Path,
        frame_index: int,
        relative_root: Path,
    ) -> dict[str, str]:
        if set(images) != set(CAMERA_NAMES):
            raise ValueError(f"Expected cameras {CAMERA_NAMES}, got {tuple(images)}")
        paths = {}
        for camera in CAMERA_NAMES:
            rgb = np.asarray(images[camera])
            if rgb.ndim != 3 or rgb.shape[-1] != 3:
                raise ValueError(f"{camera} must be RGB HWC, got {rgb.shape}")
            destination = image_root / camera / f"{frame_index:06d}.jpg"
            ok = cv2.imwrite(
                str(destination),
                cv2.cvtColor(rgb.astype(np.uint8, copy=False), cv2.COLOR_RGB2BGR),
            )
            if not ok:
                raise OSError(f"Failed to write image: {destination}")
            paths[camera] = str(destination.relative_to(relative_root))
        return paths

    @staticmethod
    def _write_jsonl(stream, record: dict[str, Any]) -> None:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()

    @staticmethod
    def _sync_and_close(stream) -> None:
        stream.flush()
        os.fsync(stream.fileno())
        stream.close()

    @staticmethod
    def _vector20(value: np.ndarray, name: str) -> np.ndarray:
        array = np.asarray(value, dtype=np.float32).reshape(-1)
        if array.shape != (20,):
            raise ValueError(f"{name} must have shape (20,), got {array.shape}")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} contains NaN or Inf")
        return array.copy()

    def _require_active(self) -> None:
        if (
            not self.active
            or self.episode_dir is None
            or self._frames_file is None
            or self._timeline_file is None
        ):
            raise RuntimeError("No active episode")

    def _require_recording_open(self) -> None:
        self._require_active()
        if self._recording_paused:
            raise RuntimeError("Episode recording is paused; behavior appends are forbidden")

    def _close_files(self) -> None:
        if self._intervention_file is not None:
            self._sync_and_close(self._intervention_file)
            self._intervention_file = None
        if self._frames_file is not None:
            self._sync_and_close(self._frames_file)
            self._frames_file = None
        if self._timeline_file is not None:
            self._sync_and_close(self._timeline_file)
            self._timeline_file = None

    def _reset(self) -> None:
        self.episode_id = None
        self.episode_dir = None
        self._frames_file = None
        self._timeline_file = None
        self._frame_count = 0
        self._intervention_requested = False
        self._timeline_count = 0
        self._last_timeline_control_tick = None
        self._last_timeline_monotonic_ns = None
        self._manifest = {}
        self._has_intervention = False
        self._intervention_segments = []
        self._active_intervention = None
        self._intervention_file = None
        self._recording_paused = False


def recover_partial_episodes(root: Path | str) -> list[Path]:
    """Move process-crash leftovers into discarded without deleting them."""
    root = Path(root).expanduser().resolve()
    partial_root = root / ".partial"
    discarded_root = root / "discarded"
    discarded_root.mkdir(parents=True, exist_ok=True)
    recovered = []
    if not partial_root.exists():
        return recovered
    for partial in sorted(partial_root.iterdir()):
        if not partial.is_dir():
            continue
        destination = _next_episode_path(discarded_root)
        shutil.move(str(partial), str(destination))
        recovered.append(destination)
    return recovered
