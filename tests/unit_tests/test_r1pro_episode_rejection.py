# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Destructive export behavior is tested only against pytest temporary sources."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from datasets import config as hf_config
from myscripts.record_tools import finalize_lerobot_dataset as finalizer
from myscripts.record_tools import recap_rejected_episode as rejected
from myscripts.record_tools.episode_staging_writer import EpisodeStagingWriter


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(hf_config, "HF_DATASETS_CACHE", tmp_path / "arrow")


def _episode(root, interval_ns=66_666_667):
    writer = EpisodeStagingWriter(root)
    writer.start(prompt="test task", metadata={"execute": True, "rate_hz": 15})
    for tick, mono in enumerate((1_000_000_000, 1_000_000_000 + interval_ns)):
        writer.append_frame(
            images={
                key: np.zeros((36 if key == "cam_high" else 48, 64, 3), dtype=np.uint8)
                for key in finalizer.CAMERA_FEATURES
            },
            state20=np.zeros(20, dtype=np.float32),
            action20=np.ones(20, dtype=np.float32),
            raw_action20=np.ones(20, dtype=np.float32),
            timestamp_ns=mono + 10_000_000_000,
            monotonic_timestamp_ns=mono,
            control_tick_index=tick,
            control_generation=0,
            policy_publish_monotonic_ns=mono + 1_000_000,
            safety="ok",
            action_chunk_index=0,
            policy_query_id=1,
        )
    writer.pause_recording(outcome="success", reason="test")
    return writer.finalize_accept(outcome="success")


def _convert(root, output, **kwargs):
    return finalizer.convert_dataset(
        root / "accepted", output, "test/rejection", image_writer_threads=0, **kwargs
    )


def test_delete_only_overlong_source_and_keep_dense_output_indices(tmp_path):
    root, output = tmp_path / "raw", tmp_path / "output"
    good0 = _episode(root)
    bad = _episode(root, 196_627_364)
    good2 = _episode(root)
    assert _convert(root, output) == (2, 4)
    assert good0.is_dir() and good2.is_dir() and not bad.exists()
    assert good2.name == "episode002"  # No source renaming or gap filling.
    index = json.loads((output / "meta/recap_export_index.json").read_text())
    assert [e["raw_episode_path"] for e in index["episodes"]] == [
        str(good0),
        str(good2),
    ]
    assert [e["episode_index"] for e in index["episodes"]] == [0, 1]
    assert pq.read_table(output / "data/chunk-000/episode_000001.parquet")[
        "index"
    ].to_pylist() == [2, 3]
    assert len(LeRobotDataset("test/rejection", root=output)) == 4
    audit = output.parent / ".output.rejected_episodes.jsonl"
    rows = [json.loads(line) for line in audit.read_text().splitlines()]
    assert [r["event"] for r in rows] == ["delete_intent", "deleted"]
    assert rows[0]["raw_episode_path"] == str(bad)
    assert rows[0]["dt_ms"] == pytest.approx(196.627364)
    assert _convert(root, output) == (2, 4)


def test_error_mode_does_not_delete_or_publish(tmp_path):
    root, output = tmp_path / "raw", tmp_path / "output"
    bad = _episode(root, 196_627_364)
    with pytest.raises(ValueError, match="jitter"):
        _convert(root, output, on_temporal_jitter="error")
    assert bad.is_dir() and not output.exists()


def test_all_rejected_sources_leave_audit_and_no_fake_dataset(tmp_path):
    root, output = tmp_path / "raw", tmp_path / "output"
    bad = _episode(root, 196_627_364)
    assert _convert(root, output) == (0, 0)
    assert not bad.exists() and not output.exists()
    assert (tmp_path / ".output.rejected_episodes.jsonl").is_file()


@pytest.mark.parametrize(
    "fault", ["bad_image", "late_publish", "unaccepted", "wrong_rate"]
)
def test_jitter_with_other_fault_does_not_delete_source(tmp_path, fault):
    root, output = tmp_path / "raw", tmp_path / "output"
    bad = _episode(root, 196_627_364)
    if fault == "bad_image":
        next(bad.rglob("*.jpg")).write_bytes(b"not a JPEG")
    elif fault == "late_publish":
        path = bad / "frames.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[1]["policy_publish_monotonic_ns"] += 100_000_000
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        path = bad / "timeline.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[1]["action_timestamp_ns"] += 100_000_000
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    else:
        path = bad / "manifest.json"
        manifest = json.loads(path.read_text())
        if fault == "unaccepted":
            manifest["accepted"] = False
        else:
            manifest["metadata"]["rate_hz"] = 30
        path.write_text(json.dumps(manifest))
    with pytest.raises((ValueError, OSError)):
        _convert(root, output)
    assert bad.is_dir() and not output.exists()


def test_short_interval_is_not_authorized_for_deletion(tmp_path):
    root, output = tmp_path / "raw", tmp_path / "output"
    bad = _episode(root, 10_000_000)
    with pytest.raises(ValueError, match="jitter"):
        _convert(root, output)
    assert bad.is_dir()


def test_audit_write_failure_preserves_raw_episode(tmp_path, monkeypatch):
    root, output = tmp_path / "raw", tmp_path / "output"
    bad = _episode(root, 196_627_364)

    def fail_audit(*args):
        raise OSError("audit disk full")

    monkeypatch.setattr(rejected, "_append_audit", fail_audit)
    with pytest.raises(OSError, match="audit disk full"):
        _convert(root, output)
    assert bad.is_dir() and not output.exists()


def test_source_change_after_preflight_refuses_deletion(tmp_path, monkeypatch):
    root, output = tmp_path / "raw", tmp_path / "output"
    bad = _episode(root, 196_627_364)
    real_delete = finalizer.delete_rejected_episode

    def changed(input_root, episode, audit, record):
        (episode / "new_file.txt").write_text("changed after preflight")
        return real_delete(input_root, episode, audit, record)

    monkeypatch.setattr(finalizer, "delete_rejected_episode", changed)
    with pytest.raises(ValueError, match="changed"):
        _convert(root, output)
    assert bad.is_dir()
    assert not (tmp_path / ".output.rejected_episodes.jsonl").exists()


def test_symlinked_source_root_cannot_trigger_deletion(tmp_path):
    root, output = tmp_path / "raw", tmp_path / "output"
    bad = _episode(root, 196_627_364)
    alias = tmp_path / "alias"
    alias.symlink_to(root, target_is_directory=True)
    with pytest.raises(ValueError, match="canonical|symlink"):
        _convert(alias, output)
    assert bad.exists()


def test_frozen_export_blocks_new_source_deletion(tmp_path):
    root, output = tmp_path / "raw", tmp_path / "output"
    _episode(root)
    assert _convert(root, output) == (1, 2)
    bad = _episode(root, 196_627_364)
    sidecar = output / "meta/returns_round1.parquet"
    sidecar.write_bytes(b"frozen sidecar marker")
    with pytest.raises(ValueError, match="frozen|derived"):
        _convert(root, output)
    assert bad.exists() and sidecar.read_bytes() == b"frozen sidecar marker"


def test_all_sources_are_preflighted_before_a_bad_source_is_deleted(tmp_path):
    root, output = tmp_path / "raw", tmp_path / "output"
    bad = _episode(root, 196_627_364)
    corrupted = _episode(root)
    next(corrupted.rglob("*.jpg")).write_bytes(b"broken JPEG")
    with pytest.raises(OSError, match="decode"):
        _convert(root, output)
    assert bad.is_dir() and corrupted.is_dir() and not output.exists()


@pytest.mark.parametrize("fault", ["missing_prompt", "null_round"])
def test_incomplete_manifest_cannot_authorize_deletion(tmp_path, fault):
    root, output = tmp_path / "raw", tmp_path / "output"
    bad = _episode(root, 196_627_364)
    path = bad / "manifest.json"
    manifest = json.loads(path.read_text())
    if fault == "missing_prompt":
        manifest.pop("prompt")
    else:
        manifest["metadata"]["round_id"] = None
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        _convert(root, output)
    assert bad.exists() and not output.exists()


@pytest.mark.parametrize(
    "options",
    [
        {"action_layout": "typo"},
        {"intervention_action_future_tolerance_ms": -1},
        {"image_queue_size": 1.5},
    ],
)
def test_invalid_export_options_cannot_authorize_deletion(tmp_path, options):
    root, output = tmp_path / "raw", tmp_path / "output"
    bad = _episode(root, 196_627_364)
    with pytest.raises(ValueError):
        _convert(root, output, **options)
    assert bad.exists()


def test_all_rejected_identities_checked_before_any_delete(tmp_path):
    root, output = tmp_path / "raw", tmp_path / "output"
    first, second = _episode(root, 196_627_364), _episode(root, 196_627_364)
    path = second / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest.pop("staging_episode_id")
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        _convert(root, output)
    assert first.exists() and second.exists()


def test_damaged_committed_video_blocks_source_deletion(tmp_path):
    root, output = tmp_path / "raw", tmp_path / "output"
    _episode(root)
    _convert(root, output, image_storage="video")
    next((output / "videos").rglob("*.mp4")).write_bytes(b"broken MP4")
    bad = _episode(root, 196_627_364)
    with pytest.raises((ValueError, OSError)):
        _convert(root, output, image_storage="video")
    assert bad.exists()


def test_valid_committed_video_allows_rejection_and_dense_append(tmp_path):
    root, output = tmp_path / "raw", tmp_path / "output"
    _episode(root)
    assert _convert(root, output, image_storage="video") == (1, 2)
    old_videos = {path: path.read_bytes() for path in output.rglob("*.mp4")}
    bad, good = _episode(root, 196_627_364), _episode(root)
    assert _convert(root, output, image_storage="video") == (2, 4)
    assert not bad.exists() and good.exists()
    assert all(path.read_bytes() == data for path, data in old_videos.items())
    assert pq.read_table(output / "data/chunk-000/episode_000001.parquet")[
        "index"
    ].to_pylist() == [2, 3]


def test_audit_time_directory_replacement_is_not_deleted(tmp_path, monkeypatch):
    root, output = tmp_path / "raw", tmp_path / "output"
    bad = _episode(root, 196_627_364)
    replacement = _episode(tmp_path / "different")
    real_append = rejected._append_audit

    def replace_after_intent(audit, record):
        real_append(audit, record)
        if record["event"] == "delete_intent":
            bad.rename(tmp_path / "preserved-bad")
            replacement.rename(bad)

    monkeypatch.setattr(rejected, "_append_audit", replace_after_intent)
    with pytest.raises(ValueError, match="changed"):
        _convert(root, output)
    assert bad.is_dir() and (tmp_path / "preserved-bad").is_dir()


def test_stricter_validation_does_not_lower_destructive_interval_floor(tmp_path):
    root, output = tmp_path / "raw", tmp_path / "output"
    slight_jitter = _episode(root, 70_000_000)
    with pytest.raises(ValueError, match="jitter"):
        _convert(root, output, temporal_max_jitter_ms=1)
    assert slight_jitter.exists()


def test_truncated_jpeg_with_valid_header_prevents_source_deletion(tmp_path):
    root, output = tmp_path / "raw", tmp_path / "output"
    bad = _episode(root, 196_627_364)
    image = next(bad.rglob("*.jpg"))
    image.write_bytes(image.read_bytes()[:-12])
    with pytest.raises(OSError):
        _convert(root, output)
    assert bad.exists()


def test_second_episode_encoding_failure_keeps_first_and_retry_skips_it(
    tmp_path, monkeypatch
):
    root, output = tmp_path / "raw", tmp_path / "output"
    first, second = _episode(root), _episode(root)
    encode = LeRobotDataset.encode_episode_videos

    def failing(self, episode_index):
        if episode_index == 1:
            raise OSError("encoder failed")
        return encode(self, episode_index)

    with monkeypatch.context() as patch:
        patch.setattr(LeRobotDataset, "encode_episode_videos", failing)
        with pytest.raises(OSError, match="encoder failed"):
            _convert(root, output, image_storage="video")
    assert first.exists() and second.exists()
    assert json.loads((output / "meta/info.json").read_text())["total_episodes"] == 1
    original = (output / "data/chunk-000/episode_000000.parquet").stat().st_mtime_ns
    assert _convert(root, output, image_storage="video") == (2, 4)
    assert (
        output / "data/chunk-000/episode_000000.parquet"
    ).stat().st_mtime_ns == original


def test_production_cli_rejects_bad_source_and_commits_isolated_good_episode(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cli-arrow"))
    root, output = tmp_path / "raw", tmp_path / "output"
    bad = _episode(root, 196_627_364)
    good = _episode(root)
    repository = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [
            sys.executable,
            str(repository / "myscripts/record_tools/finalize_lerobot_dataset.py"),
            "--input",
            str(root / "accepted"),
            "--output",
            str(output),
            "--repo-id",
            "test/cli",
            "--action-layout",
            "16d",
            "--image-storage",
            "video",
            "--image-writer-threads",
            "2",
            "--image-queue-size",
            "2",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert not bad.exists() and good.exists()
    assert "[COMMITTED] episode_index=0" in result.stdout
    assert "peak RSS=" in result.stdout and "rejected_deleted=1" in result.stdout
    info = json.loads((output / "meta/info.json").read_text())
    assert (info["total_episodes"], info["total_frames"], info["total_videos"]) == (
        1,
        2,
        3,
    )
    assert pq.read_table(output / "data/chunk-000/episode_000000.parquet")[
        "episode_index"
    ].to_pylist() == [0, 0]
