# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Real AV1 exports must preserve behavior rows and remain trainable."""

import hashlib
import json
import sys

import av
import cv2
import numpy as np
import pyarrow.parquet as pq
import pytest
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from test_r1pro_dual_interface_data import (
    _identity_stats,
    _offline_sft_tokenizer,  # noqa: F401 -- pytest fixture
    _sft_config,
    _stage,
)

from datasets import config as hf_datasets_config
from examples.offline_rl.advantage_labeling.recap.process import compute_returns
from myscripts.record_tools import finalize_lerobot_dataset as finalizer
from rlinf.data.datasets.openpi_rlinf import build_openpi_rlinf_sft_dataloader
from rlinf.data.datasets.recap.value_dataset import ValueDataset


def _digest_tree(path):
    return {
        str(p.relative_to(path)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in path.rglob("*")
        if p.is_file()
    }


@pytest.fixture
def staged(tmp_path, monkeypatch):
    monkeypatch.setattr(hf_datasets_config, "HF_DATASETS_CACHE", tmp_path / "arrow")
    root = _stage(tmp_path / "raw", native=False)
    # Rectangular, frame-dependent images expose CHW/HWC swaps and seek errors.
    for episode in finalizer.discover_episodes(root):
        _, frames = finalizer.load_episode(episode)
        for index, frame in enumerate(frames):
            for camera_index, camera in enumerate(finalizer.CAMERA_FEATURES):
                value = 40 + camera_index * 60 + index * 15
                # cv2 writes BGR; distinct channels catch accidental BGR training images.
                source_height = 36 if camera == "cam_high" else 48
                pixels = np.broadcast_to(
                    np.array([value + 20, value, value - 20], np.uint8),
                    (source_height, 64, 3),
                ).copy()
                assert cv2.imwrite(
                    str(frame["_frame_root"] / frame["images"][camera]), pixels
                )
    return root


@pytest.mark.parametrize("layout", ["16d", "20d"])
def test_video_export_preserves_numeric_labels_audit_and_source(
    staged, tmp_path, layout
):
    before = _digest_tree(staged)
    image_dir, video_dir = tmp_path / "image", tmp_path / "video"
    for storage, directory in (("image", image_dir), ("video", video_dir)):
        assert finalizer.convert_dataset(
            staged,
            directory,
            "test/video",
            action_layout=layout,
            image_storage=storage,
            image_writer_threads=2,
        ) == (2, 4)
    assert _digest_tree(staged) == before
    info = json.loads((video_dir / "meta/info.json").read_text())
    assert info["codebase_version"] == "v2.1"
    assert info["total_videos"] == 6 and info["total_frames"] == 4 and info["fps"] == 15
    for camera_name, camera in finalizer.CAMERA_FEATURES.items():
        feature = info["features"][camera]
        height = 360 if camera_name == "cam_high" else 480
        assert feature["dtype"] == "video"
        assert feature["shape"] == [3, height, 640]
        assert feature["names"] == ["channels", "height", "width"]
        assert feature["info"]["video.codec"] == "av1"
        assert feature["info"]["video.pix_fmt"] == "yuv420p"
        for episode, count in ((0, 3), (1, 1)):
            path = video_dir / f"videos/chunk-000/{camera}/episode_{episode:06d}.mp4"
            with av.open(str(path)) as stream:
                frames = list(stream.decode(video=0))
                assert len(frames) == count
                assert [
                    float(frame.pts * frame.time_base) for frame in frames
                ] == pytest.approx([i / 15 for i in range(count)], abs=1e-6)
    # Numeric/action/RECAP fields must be bit-identical, not just same shapes.
    for episode in range(2):
        relative = f"data/chunk-000/episode_{episode:06d}.parquet"
        image_rows, video_rows = (
            pq.read_table(image_dir / relative),
            pq.read_table(video_dir / relative),
        )
        assert not set(finalizer.CAMERA_FEATURES.values()) & set(
            video_rows.column_names
        )
        assert video_rows.equals(
            image_rows.drop(list(finalizer.CAMERA_FEATURES.values()))
        )
    for name in ("recap_temporal_stitch.jsonl", "recap_temporal_stitch_report.json"):
        assert (image_dir / "meta" / name).read_bytes() == (
            video_dir / "meta" / name
        ).read_bytes()
    assert not list((video_dir / "images").rglob("*.png"))
    # Use the installed default decoder used by training, not only direct PyAV.
    reader = LeRobotDataset("test/video", root=video_dir, download_videos=False)
    for i in range(4):
        row = reader[i]
        for camera_index, (camera_name, camera) in enumerate(
            finalizer.CAMERA_FEATURES.items()
        ):
            shape = (3, 360 if camera_name == "cam_high" else 480, 640)
            assert row[camera].shape == shape
            expected = 40 + camera_index * 60 + (i % 3) * 15
            expected_rgb = np.broadcast_to(
                np.array([expected - 20, expected, expected + 20])[:, None, None],
                shape,
            )
            np.testing.assert_allclose(row[camera].numpy() * 255, expected_rgb, atol=3)
        assert row["is_success"].item() is (i < 3)
        assert row["intervention_flag"].item() is (i == 1)


@pytest.mark.usefixtures("_offline_sft_tokenizer")
def test_video_export_can_feed_value_and_actual_sft_loader(staged, tmp_path):
    output = tmp_path / "video"
    finalizer.convert_dataset(
        staged, output, "test/video", action_layout="16d", image_storage="video"
    )
    compute_returns.process_dataset(
        output, None, "rollout", gamma=1.0, failure_reward=-300, num_workers=1
    )
    values = ValueDataset(str(output), "r1pro_16d", "pi05", action_horizon=50)
    assert [values[i]["target_values"] for i in range(4)] == [-2, -1, 0, -300]
    assert set(values[0]["images"]) == {
        "base_0_rgb",
        "left_wrist_0_rgb",
        "right_wrist_0_rgb",
    }
    cfg = _sft_config(tmp_path, "pi05_r1pro_16d_delta", _identity_stats(16))
    loader, _ = build_openpi_rlinf_sft_dataloader(cfg, 1, 0, output, eval_dataset=True)
    observation, actions = next(iter(loader))
    assert observation.state.shape == (1, 32) and actions.shape == (1, 50, 32)
    np.testing.assert_allclose(
        actions[0, 0, :16], [100] * 7 + [115] + [100] * 7 + [107], atol=2e-4
    )
    assert all(mask.item() for mask in observation.image_masks.values())


def test_cli_supports_explicit_video_without_changing_legacy_default(monkeypatch):
    args = ["convert", "--input", "raw", "--output", "new", "--repo-id", "test/video"]
    monkeypatch.setattr(sys, "argv", args)
    assert finalizer.parse_args().image_storage == "image"
    monkeypatch.setattr(sys, "argv", [*args, "--image-storage", "video"])
    assert finalizer.parse_args().image_storage == "video"


def test_invalid_storage_does_not_create_output(staged, tmp_path):
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="image_storage"):
        finalizer.convert_dataset(staged, output, "test/video", image_storage="bad")
    assert not output.exists()


def test_missing_av1_encoder_fails_before_creating_dataset(
    staged, tmp_path, monkeypatch
):
    def unavailable(*args, **kwargs):
        raise ValueError("unknown codec")

    monkeypatch.setattr(av, "Codec", unavailable)
    output = tmp_path / "missing_codec"
    with pytest.raises(RuntimeError, match="AV1"):
        finalizer.convert_dataset(staged, output, "test/video", image_storage="video")
    assert not output.exists()


def test_encoding_failure_stops_image_writer_and_preserves_staging(
    staged, tmp_path, monkeypatch
):
    # Force a genuine external-encoder failure after dataset+writer creation.
    before = _digest_tree(staged)
    instances = []

    def broken(self, episode_index):
        instances.append(self)
        raise RuntimeError("synthetic encoder failure")

    monkeypatch.setattr(LeRobotDataset, "encode_episode_videos", broken)
    with pytest.raises(RuntimeError, match="synthetic encoder failure"):
        finalizer.convert_dataset(
            staged,
            tmp_path / "failed",
            "test/video",
            image_storage="video",
            image_writer_threads=2,
        )
    assert instances and instances[0].image_writer is None
    assert _digest_tree(staged) == before


def test_short_encoded_video_cannot_be_reported_as_complete(
    staged, tmp_path, monkeypatch
):
    original_encode = LeRobotDataset.encode_episode_videos

    def shortened(self, episode_index):
        original_encode(self, episode_index)
        path = self.root / self.meta.get_video_file_path(
            episode_index, self.meta.video_keys[0]
        )
        with av.open(str(path)) as container:
            first = next(container.decode(video=0)).to_ndarray(format="rgb24")
        # Emulate an encoder/image-writer silently dropping later frames.
        with av.open(str(path), "w") as container:
            stream = container.add_stream("libsvtav1", rate=15)
            stream.height, stream.width = first.shape[:2]
            stream.pix_fmt = "yuv420p"
            for packet in stream.encode(
                av.VideoFrame.from_ndarray(first, format="rgb24")
            ):
                container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)

    monkeypatch.setattr(LeRobotDataset, "encode_episode_videos", shortened)
    output = tmp_path / "short"
    with pytest.raises(RuntimeError, match="video.*frames"):
        finalizer.convert_dataset(staged, output, "test/video", image_storage="video")
    assert not (output / "meta/recap_temporal_stitch_report.json").exists()


def test_mid_episode_wrong_aspect_ratio_is_rejected(staged, tmp_path):
    episode = finalizer.discover_episodes(staged)[0]
    _, frames = finalizer.load_episode(episode)
    second = frames[1]
    path = second["_frame_root"] / second["images"]["cam_high"]
    assert cv2.imwrite(str(path), np.full((36, 66, 3), 90, np.uint8))
    before = _digest_tree(staged)
    output = tmp_path / "changed_shape"
    with pytest.raises(ValueError, match="aspect ratio"):
        finalizer.convert_dataset(staged, output, "test/video", image_storage="video")
    assert not (output / "meta/recap_temporal_stitch_report.json").exists()
    assert _digest_tree(staged) == before
