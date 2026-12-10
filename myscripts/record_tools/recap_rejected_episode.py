# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Narrow, audited deletion of explicitly rejected, unexported source episodes."""

import json
import os
import shutil
from pathlib import Path

from myscripts.record_tools.recap_export_transaction import fingerprint_tree


class TemporalJitterError(ValueError):
    """A same-controller sampling interval exceeds the configured tolerance."""

    def __init__(
        self, episode: Path, index: int, dt_ns: int, expected_ns: int, limit_ms: float
    ):
        self.episode = episode
        self.index = index
        self.dt_ns = dt_ns
        self.expected_ns = expected_ns
        self.limit_ms = limit_ms
        self.frames = None
        self.manifest = None
        # Tightening validation must never silently expand destructive cleanup.
        self.deletable = dt_ns - expected_ns > 35_000_000
        super().__init__(
            f"15 Hz segment jitter exceeded at {episode}:{index}: dt={dt_ns / 1e6:.3f} ms, "
            f"expected={expected_ns / 1e6:.3f} ms, "
            f"jitter={(dt_ns - expected_ns) / 1e6:.3f} ms, limit={limit_ms:.3f} ms"
        )

    def audit_record(self) -> dict:
        return {
            "reason": "excessive_same_source_interval",
            "timeline_index": self.index,
            "dt_ms": self.dt_ns / 1e6,
            "expected_ms": self.expected_ns / 1e6,
            "jitter_ms": (self.dt_ns - self.expected_ns) / 1e6,
            "limit_ms": self.limit_ms,
        }


def _append_audit(audit: Path, record: dict) -> None:
    # A durable intent must exist before any original byte is removed.
    descriptor = os.open(
        audit, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600
    )
    with os.fdopen(descriptor, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    directory = os.open(audit.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def validate_rejected_episode(input_root: Path, episode: Path, record: dict) -> None:
    """Validate exactly one approved leaf, without changing any source bytes."""
    if input_root.name != "accepted" or input_root.resolve() != input_root:
        raise ValueError("Automatic deletion requires a canonical accepted input root")
    if not episode.is_relative_to(input_root) or episode.resolve() != episode:
        raise ValueError(
            "Rejected source must not be a symlink or escape accepted root"
        )
    parts = episode.relative_to(input_root).parts
    if parts[:-1] not in {
        ("success",),
        ("failure",),
        ("correction", "success"),
        ("correction", "failure"),
    }:
        raise ValueError(
            "Refusing to delete anything other than one accepted leaf episode"
        )
    manifest = json.loads((episode / "manifest.json").read_text(encoding="utf-8"))
    stat = episode.stat()
    category = "correction" if len(parts) == 3 else parts[0]
    if (
        manifest.get("accepted") is not True
        or manifest.get("category") != category
        or manifest.get("outcome") != parts[-2]
        or manifest.get("staging_episode_id") != record["staging_episode_id"]
        or not record["staging_episode_id"]
        or manifest.get("metadata", {}).get("execute") is not True
        or manifest.get("metadata", {}).get("rate_hz") != 15
        or (stat.st_dev, stat.st_ino) != tuple(record["source_inode"])
        or fingerprint_tree(episode) != record["sha256"]
    ):
        raise ValueError(
            f"Rejected source identity/category/rate changed; not deleting: {episode}"
        )


def delete_rejected_episode(
    input_root: Path, episode: Path, audit: Path, record: dict
) -> None:
    """Permanently remove one validated leaf; never renumber any other source."""
    validate_rejected_episode(input_root, episode, record)
    _append_audit(audit, {**record, "event": "delete_intent"})
    # Audit fsync may block. Recheck identity afterwards, not only before it.
    # The recorder/other external writers must still be stopped during export.
    validate_rejected_episode(input_root, episode, record)
    try:
        shutil.rmtree(episode)
    except OSError as error:
        _append_audit(audit, {**record, "event": "delete_failed", "error": str(error)})
        raise
    _append_audit(audit, {**record, "event": "deleted"})
    print(
        f"[REJECTED] Permanently deleted {episode}: {record['reason']}; audit={audit}",
        flush=True,
    )
