#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Crash-recoverable staging writer for classified R1 Pro rollout episodes."""

from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from keyboard_episode_controller import EpisodeDecision

CAMERA_NAMES = (
    "cam_high",
    "cam_left_wrist",
    "cam_right_wrist",
)


def ensure_round_manifest(
    root: Path | str,
    *,
    round_id: int,
    policy_id: str,
    prompt: str,
) -> Path:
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
    expected = {
        "round_id": int(round_id),
        "policy_id": policy_id.strip(),
        "prompt": prompt.strip(),
    }
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        for key, value in expected.items():
            if existing.get(key) != value:
                raise RuntimeError(
                    f"Round provenance mismatch for {path}: "
                    f"{key}={existing.get(key)!r}, requested={value!r}. "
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


class EpisodeStagingWriter:
    """Write one episode under ``.partial`` and atomically classify it."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve()
        self.partial_root = self.root / ".partial"
        self.accepted_root = self.root / "accepted"
        self.discarded_root = self.root / "discarded"
        for directory in (
            self.partial_root,
            self.accepted_root / "success",
            self.accepted_root / "failure",
            self.discarded_root,
        ):
            directory.mkdir(parents=True, exist_ok=True)

        self.episode_id: str | None = None
        self.episode_dir: Path | None = None
        self._frames_file = None
        self._frame_count = 0
        self._manifest: dict[str, Any] = {}

    @property
    def active(self) -> bool:
        """Whether an episode is currently accepting frames."""
        return self.episode_dir is not None

    @property
    def frame_count(self) -> int:
        """Number of successfully committed staging frames."""
        return self._frame_count

    def start(self, *, prompt: str, metadata: dict[str, Any] | None = None) -> str:
        """Start a new partial episode and return its stable UUID."""
        if self.active:
            raise RuntimeError("Cannot start an episode while another is active")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("A non-empty prompt is required")

        episode_id = f"episode_{time.time_ns()}_{uuid.uuid4().hex[:8]}"
        episode_dir = self.partial_root / episode_id
        episode_dir.mkdir(parents=False, exist_ok=False)
        for camera in CAMERA_NAMES:
            (episode_dir / "images" / camera).mkdir(parents=True)
        self._frames_file = open(  # noqa: SIM115
            episode_dir / "frames.jsonl",
            "a",
            encoding="utf-8",
        )
        self.episode_id = episode_id
        self.episode_dir = episode_dir
        self._frame_count = 0
        self._manifest = {
            "episode_id": episode_id,
            "prompt": prompt,
            "started_at_ns": time.time_ns(),
            "metadata": metadata or {},
        }
        return episode_id

    def append_frame(
        self,
        *,
        images: dict[str, np.ndarray],
        state20: np.ndarray,
        action20: np.ndarray,
        raw_action20: np.ndarray,
        timestamp_ns: int,
        safety: str,
        action_chunk_index: int,
        policy_query_id: int,
    ) -> int:
        """Append one 15 Hz observation and the action actually published."""
        if not self.active or self.episode_dir is None or self._frames_file is None:
            raise RuntimeError("No active episode")
        if set(images) != set(CAMERA_NAMES):
            raise ValueError(f"Expected cameras {CAMERA_NAMES}, got {tuple(images)}")
        state = self._vector20(state20, "state20")
        action = self._vector20(action20, "action20")
        raw_action = self._vector20(raw_action20, "raw_action20")

        frame_index = self._frame_count
        image_paths = {}
        for camera in CAMERA_NAMES:
            rgb = np.asarray(images[camera])
            if rgb.ndim != 3 or rgb.shape[-1] != 3:
                raise ValueError(f"{camera} must be RGB HWC, got {rgb.shape}")
            relative = Path("images") / camera / f"{frame_index:06d}.jpg"
            destination = self.episode_dir / relative
            ok = cv2.imwrite(
                str(destination),
                cv2.cvtColor(rgb.astype(np.uint8, copy=False), cv2.COLOR_RGB2BGR),
            )
            if not ok:
                raise OSError(f"Failed to write image: {destination}")
            image_paths[camera] = str(relative)

        record = {
            "frame_index": frame_index,
            "timestamp_ns": int(timestamp_ns),
            "images": image_paths,
            "state20": state.tolist(),
            "action20": action.tolist(),
            "raw_action20": raw_action.tolist(),
            "safety": str(safety),
            "action_chunk_index": int(action_chunk_index),
            "policy_query_id": int(policy_query_id),
        }
        self._frames_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._frames_file.flush()
        self._frame_count += 1
        return frame_index

    def finalize(self, decision: EpisodeDecision) -> Path:
        """Atomically move an episode into success, failure, or discarded."""
        if not self.active or self.episode_dir is None or self.episode_id is None:
            raise RuntimeError("No active episode")
        if self._frame_count == 0:
            decision = EpisodeDecision.DISCARD

        self._close_frames_file()
        manifest = {
            **self._manifest,
            "finished_at_ns": time.time_ns(),
            "frame_count": self._frame_count,
            "decision": decision.value,
            "is_success": (
                True
                if decision == EpisodeDecision.SUCCESS
                else False
                if decision == EpisodeDecision.FAILURE
                else None
            ),
        }
        manifest_path = self.episode_dir / "manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())

        if decision == EpisodeDecision.SUCCESS:
            destination = self.accepted_root / "success" / self.episode_id
        elif decision == EpisodeDecision.FAILURE:
            destination = self.accepted_root / "failure" / self.episode_id
        else:
            destination = self.discarded_root / self.episode_id
        os.replace(self.episode_dir, destination)
        self._reset()
        return destination

    def abort_to_discarded(self, reason: str) -> Path | None:
        """Preserve an interrupted partial episode as recoverable discarded data."""
        if not self.active:
            return None
        self._manifest["abort_reason"] = str(reason)
        return self.finalize(EpisodeDecision.DISCARD)

    def close(self) -> None:
        """Preserve any active episode rather than deleting data on shutdown."""
        if self.active:
            self.abort_to_discarded("writer_closed")

    @staticmethod
    def _vector20(value: np.ndarray, name: str) -> np.ndarray:
        array = np.asarray(value, dtype=np.float32).reshape(-1)
        if array.shape != (20,):
            raise ValueError(f"{name} must have shape (20,), got {array.shape}")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} contains NaN or Inf")
        return array.copy()

    def _close_frames_file(self) -> None:
        if self._frames_file is not None:
            self._frames_file.flush()
            os.fsync(self._frames_file.fileno())
            self._frames_file.close()
            self._frames_file = None

    def _reset(self) -> None:
        self.episode_id = None
        self.episode_dir = None
        self._frames_file = None
        self._frame_count = 0
        self._manifest = {}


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
        destination = discarded_root / partial.name
        if destination.exists():
            destination = discarded_root / f"{partial.name}_{uuid.uuid4().hex[:8]}"
        shutil.move(str(partial), str(destination))
        recovered.append(destination)
    return recovered
