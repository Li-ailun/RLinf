# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Fixed camera geometry is an export contract, not a mutation of raw data."""

import hashlib
import io
import json

import av
import numpy as np
import pyarrow.parquet as pq
import pytest
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from PIL import Image

from datasets import config as hf_config
from myscripts.record_tools import finalize_lerobot_dataset as finalizer
from myscripts.record_tools.episode_staging_writer import EpisodeStagingWriter

TARGETS = {
    "cam_high": (360, 640, 3),
    "cam_left_wrist": (480, 640, 3),
    "cam_right_wrist": (480, 640, 3),
}


def _digest(root):
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
    }


def _episode(root, *, interval=66_666_667, head_size=(128, 72)):
    writer = EpisodeStagingWriter(root)
    writer.start(prompt="resolution test", metadata={"execute": True, "rate_hz": 15})
    for index in range(2):
        mono = 1_000_000_000 + index * interval
        writer.append_frame(
            images={
                key: np.full(
                    (
                        (head_size[1], head_size[0], 3)
                        if key == "cam_high"
                        else (96, 128, 3)
                    ),
                    [32, 96, 160],
                    np.uint8,
                )
                for key in TARGETS
            },
            state20=np.zeros(20, np.float32),
            action20=np.ones(20, np.float32),
            raw_action20=np.ones(20, np.float32),
            timestamp_ns=mono + 10_000_000_000,
            monotonic_timestamp_ns=mono,
            control_tick_index=index,
            control_generation=0,
            policy_publish_monotonic_ns=mono + 1_000_000,
            safety="ok",
            action_chunk_index=0,
            policy_query_id=1,
        )
    writer.pause_recording(outcome="success", reason="test")
    return writer.finalize_accept(outcome="success")


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(hf_config, "HF_DATASETS_CACHE", tmp_path / "arrow")


def test_1080p_downsample_matches_openpi_and_preserves_scene_positions(tmp_path):
    pixels = np.zeros((1080, 1920, 3), np.uint8)
    pixels[:540, :960] = [220, 20, 40]
    pixels[:540, 960:] = [30, 230, 50]
    pixels[540:, :960] = [40, 60, 240]
    pixels[540:, 960:] = [210, 180, 90]
    path = tmp_path / "head.png"
    Image.fromarray(pixels).save(path)
    before = path.read_bytes()
    result = finalizer.read_rgb(path, (360, 640, 3))
    expected = np.asarray(
        Image.fromarray(pixels).resize((640, 360), Image.Resampling.LANCZOS)
    )
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(result[90, 160], pixels[270, 480])
    np.testing.assert_array_equal(result[270, 480], pixels[810, 1440])
    assert path.read_bytes() == before


@pytest.mark.parametrize("shape", [(360, 640, 3), (480, 640, 3)])
def test_matching_size_skips_resampling_and_keeps_rgb_pixels(
    tmp_path, monkeypatch, shape
):
    pixels = np.random.default_rng(123).integers(0, 256, shape, dtype=np.uint8)
    path = tmp_path / "matching.png"
    Image.fromarray(pixels).save(path)

    def forbidden_resize(*args, **kwargs):
        raise AssertionError("Already matching image must not be resampled")

    monkeypatch.setattr(Image.Image, "resize", forbidden_resize)
    np.testing.assert_array_equal(finalizer.read_rgb(path, shape), pixels)


@pytest.mark.parametrize("layout", ["16d", "20d"])
@pytest.mark.parametrize("storage", ["image", "video"])
def test_export_has_fixed_metadata_and_actual_camera_sizes(tmp_path, layout, storage):
    raw, output = tmp_path / "raw", tmp_path / "export"
    episode = _episode(raw, head_size=(1920, 1080))
    # A valid same-camera size change must normalize, not restore raw-shape locking.
    second = json.loads((episode / "frames.jsonl").read_text().splitlines()[1])
    Image.new("RGB", (640, 360), (32, 96, 160)).save(
        episode / second["images"]["cam_high"]
    )
    original = _digest(raw / "accepted")
    assert finalizer.convert_dataset(
        raw / "accepted",
        output,
        "test/resolution",
        action_layout=layout,
        image_storage=storage,
        image_writer_threads=2,
    ) == (1, 2)
    assert _digest(raw / "accepted") == original
    info = json.loads((output / "meta/info.json").read_text())
    rows = pq.read_table(output / "data/chunk-000/episode_000000.parquet")
    for camera, (height, width, channels) in TARGETS.items():
        key = f"observation.images.{camera}"
        assert info["features"][key]["shape"] == (
            [channels, height, width]
            if storage == "video"
            else [height, width, channels]
        )
        if storage == "video":
            with av.open(
                str(output / f"videos/chunk-000/{key}/episode_000000.mp4")
            ) as video:
                frames = list(video.decode(video=0))
                assert len(frames) == 2
                assert all(
                    (frame.width, frame.height) == (width, height) for frame in frames
                )
        else:
            with Image.open(io.BytesIO(rows[key][0].as_py()["bytes"])) as image:
                assert image.size == (width, height)


def test_wrong_aspect_ratio_cannot_trigger_source_deletion(tmp_path):
    raw, output = tmp_path / "raw", tmp_path / "export"
    bad = _episode(raw, interval=196_627_364, head_size=(128, 96))
    original = _digest(raw / "accepted")
    with pytest.raises(ValueError, match="aspect ratio"):
        finalizer.convert_dataset(raw / "accepted", output, "test/resolution")
    assert bad.exists() and _digest(raw / "accepted") == original
    assert not output.exists()


def test_wrong_encoded_dimensions_are_not_committed(tmp_path, monkeypatch):
    raw, output = tmp_path / "raw", tmp_path / "export"
    _episode(raw)
    original_encode = LeRobotDataset.encode_episode_videos

    def wrong_size(self, episode_index):
        original_encode(self, episode_index)
        path = self.root / self.meta.get_video_file_path(
            episode_index, "observation.images.cam_high"
        )
        with av.open(str(path), "w") as container:
            stream = container.add_stream("libsvtav1", 15)
            stream.width, stream.height, stream.pix_fmt = 320, 180, "yuv420p"
            for _ in range(2):
                container.mux(
                    stream.encode(
                        av.VideoFrame.from_ndarray(
                            np.zeros((180, 320, 3), np.uint8), format="rgb24"
                        )
                    )
                )
            container.mux(stream.encode())

    monkeypatch.setattr(LeRobotDataset, "encode_episode_videos", wrong_size)
    with pytest.raises(RuntimeError, match="resolution"):
        finalizer.convert_dataset(
            raw / "accepted", output, "test/resolution", image_storage="video"
        )
    assert not output.exists()


@pytest.mark.parametrize("storage", ["image", "video"])
def test_existing_nonconforming_resolution_is_rejected_without_changes(
    tmp_path, storage
):
    raw, output = tmp_path / "raw", tmp_path / "export"
    _episode(raw)
    options = {"image_storage": storage, "image_writer_threads": 0}
    finalizer.convert_dataset(raw / "accepted", output, "test/resolution", **options)
    info_path = output / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["features"]["observation.images.cam_high"]["shape"] = (
        [3, 1080, 1920] if storage == "video" else [1080, 1920, 3]
    )
    info_path.write_text(json.dumps(info))
    before = _digest(output)
    with pytest.raises(ValueError, match="resolution.*new.*output"):
        finalizer.convert_dataset(
            raw / "accepted", output, "test/resolution", **options
        )
    bad = _episode(raw, interval=196_627_364)
    with pytest.raises(ValueError, match="resolution.*new.*output"):
        finalizer.convert_dataset(
            raw / "accepted", output, "test/resolution", **options
        )
    assert bad.exists() and _digest(output) == before
