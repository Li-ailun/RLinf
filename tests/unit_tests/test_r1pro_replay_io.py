# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Offline replay must preserve frame/source alignment for both media layouts."""

import json

import av
import cv2
import numpy as np
import pandas as pd
import pytest

CAMERAS = [f"observation.images.cam_{s}" for s in ("high", "left_wrist", "right_wrist")]


def make_dataset(root, *, dim=16, storage="image", n=3, episode_index=0):
    root.mkdir(parents=True, exist_ok=True)
    (root / "meta").mkdir(exist_ok=True)
    names = [f"left_arm_j{i}" for i in range(7)] + ["left_gripper"]
    names += [f"right_arm_j{i}" for i in range(7)] + ["right_gripper"]
    if dim == 20:
        names = names[8:] + names[:8] + [f"torso_j{i}" for i in range(4)]
    info = {
        "codebase_version": "v2.1",
        "fps": 15,
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.state": {"shape": [dim], "names": names},
            "action": {"shape": [dim], "names": [f"target_{x}" for x in names]},
            **{cam: {"dtype": storage, "shape": [3, 32, 48]} for cam in CAMERAS},
        },
    }
    (root / "meta/info.json").write_text(json.dumps(info))
    (root / "meta/tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": "test task"}) + "\n"
    )
    rows = []
    for i in range(n):
        row = {
            "episode_index": episode_index,
            "frame_index": i,
            "timestamp": i / 15,
            "observation.state": np.arange(dim, dtype=np.float32) + i,
            "action": np.arange(dim, dtype=np.float32) + i + 100,
            "action_source": int(i == 1),
            "intervention_flag": i == 1,
            "is_success": False,
            "task_index": 0,
        }
        if storage == "image":
            for j, cam in enumerate(CAMERAS):
                image = np.full(
                    (32, 48, 3), ((10 + i * 30) % 256, 40 + j * 40, 180), np.uint8
                )
                ok, encoded = cv2.imencode(".png", image)
                assert ok
                row[cam] = {"bytes": encoded.tobytes(), "path": None}
        rows.append(row)
    parquet = root / info["data_path"].format(
        episode_index=episode_index, episode_chunk=episode_index // 1000
    )
    parquet.parent.mkdir(parents=True, exist_ok=True)
    # Scrambled disk order catches image-vs-sorted-numeric row mismatches.
    pd.DataFrame(rows[::-1]).to_parquet(parquet, index=False, row_group_size=2)
    if storage == "video":
        for j, cam in enumerate(CAMERAS):
            path = root / info["video_path"].format(
                episode_index=episode_index,
                episode_chunk=episode_index // 1000,
                video_key=cam,
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            with av.open(str(path), "w") as container:
                stream = container.add_stream("libsvtav1", rate=15)
                stream.width, stream.height, stream.pix_fmt = 48, 32, "yuv420p"
                stream.options = {"preset": "12", "crf": "20"}
                stream.thread_count = 1
                stream.gop_size = 2
                for i in range(n):
                    image = np.full(
                        (32, 48, 3), ((10 + i * 30) % 256, 40 + j * 40, 180), np.uint8
                    )
                    for packet in stream.encode(
                        av.VideoFrame.from_ndarray(image, format="bgr24")
                    ):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
    return info, parquet


def replay_module():
    from myscripts.lerobots_tools import r1pro_replay_io

    return r1pro_replay_io


@pytest.mark.parametrize("dim", [16, 20])
def test_local_episode_keeps_sorted_numeric_source_and_task(tmp_path, dim):
    make_dataset(tmp_path, dim=dim)
    dataset = replay_module().ReplayDataset(tmp_path)
    assert dataset.episodes == [0]
    episode = dataset.load_episode(0)
    assert episode.frame_index.tolist() == [0, 1, 2]
    assert episode.actions[:, 0].tolist() == [100, 101, 102]
    assert episode.states[:, 0].tolist() == [0, 1, 2]
    assert episode.sources.tolist() == [0, 1, 0]
    assert episode.outcome == "failure"
    assert episode.prompt == "test task"
    assert dataset.cameras == CAMERAS


@pytest.mark.parametrize("storage", ["image", "video"])
def test_real_media_random_access_keeps_camera_frame_alignment(tmp_path, storage):
    make_dataset(tmp_path, storage=storage, episode_index=1001)
    module = replay_module()
    dataset = module.ReplayDataset(tmp_path)
    episode = dataset.load_episode(1001)
    with module.EpisodeMedia(dataset, episode) as media:
        for i in (0, 2, 2, 1, 0):
            frames = media.read(i)
            for j, cam in enumerate(CAMERAS):
                assert frames[cam].shape == (32, 48, 3)
                np.testing.assert_allclose(
                    frames[cam][16, 24], [10 + 30 * i, 40 + 40 * j, 180], atol=4
                )
    with pytest.raises(RuntimeError, match="closed"):
        media.read(0)


@pytest.mark.parametrize(
    "column,values",
    [
        ("frame_index", [0, 0, 2]),
        ("frame_index", [0, 2, 3]),
        ("timestamp", [0.0, 0.2, 0.3]),
        ("action_source", [0, 2, 0]),
    ],
)
def test_invalid_frame_or_source_alignment_is_rejected(tmp_path, column, values):
    _, path = make_dataset(tmp_path)
    df = pd.read_parquet(path).sort_values("frame_index")
    df[column] = values
    df.to_parquet(path, index=False)
    with pytest.raises(ValueError):
        replay_module().ReplayDataset(tmp_path).load_episode(0)


def test_missing_local_dataset_fails_without_hub_fallback(tmp_path):
    with pytest.raises(FileNotFoundError, match="info.json"):
        replay_module().ReplayDataset(tmp_path)


def test_missing_video_errors_instead_of_blank_or_previous_camera(tmp_path):
    info, _ = make_dataset(tmp_path, storage="image")
    info["features"][CAMERAS[0]]["dtype"] = "video"
    (tmp_path / "meta/info.json").write_text(json.dumps(info))
    module = replay_module()
    dataset = module.ReplayDataset(tmp_path)
    with pytest.raises(FileNotFoundError):
        with module.EpisodeMedia(dataset, dataset.load_episode(0)) as media:
            media.read(0)


@pytest.mark.parametrize("index", [pd.RangeIndex(2, -1, -1), pd.RangeIndex(10, 13)])
def test_pandas_rangeindex_does_not_change_physical_image_row(tmp_path, index):
    _, path = make_dataset(tmp_path)
    df = pd.read_parquet(path).sort_values("frame_index")
    df.index = index
    df.to_parquet(path)
    module = replay_module()
    dataset = module.ReplayDataset(tmp_path)
    with module.EpisodeMedia(dataset, dataset.load_episode(0)) as media:
        for position in (0, 1, 2):
            assert media.read(position)[CAMERAS[0]][0, 0, 0] == 10 + 30 * position


def test_video_reverse_step_seeks_instead_of_decoding_from_start(tmp_path, monkeypatch):
    make_dataset(tmp_path, storage="video", n=30)
    module = replay_module()
    actual_open = av.open
    decoded = []

    class ObservedContainer:
        def __init__(self, *args, **kwargs):
            self.inner = actual_open(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def decode(self, **kwargs):
            for frame in self.inner.decode(**kwargs):
                decoded.append(frame.pts)
                yield frame

    monkeypatch.setattr(module.av, "open", ObservedContainer)
    dataset = module.ReplayDataset(tmp_path)
    with module.EpisodeMedia(dataset, dataset.load_episode(0)) as media:
        media.read(29)
        decoded.clear()
        frames = media.read(28)
        np.testing.assert_allclose(
            frames[CAMERAS[0]][16, 24], [(10 + 30 * 28) % 256, 40, 180], atol=4
        )
        assert len(decoded) <= 12


def test_embedded_image_backstep_reuses_bounded_batch_cache(tmp_path, monkeypatch):
    _, path = make_dataset(tmp_path, n=30)
    df = pd.read_parquet(path).sort_values("frame_index").reset_index(drop=True)
    df.to_parquet(path, index=False, row_group_size=4)
    module = replay_module()
    actual_parquet = module.pq.ParquetFile
    decoded_rows = []

    class ObservedParquet:
        def __init__(self, *args, **kwargs):
            self.inner = actual_parquet(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def iter_batches(self, **kwargs):
            for batch in self.inner.iter_batches(**kwargs):
                decoded_rows.append(batch.num_rows)
                yield batch

    dataset = module.ReplayDataset(tmp_path)
    episode = dataset.load_episode(0)
    monkeypatch.setattr(module.pq, "ParquetFile", ObservedParquet)
    with module.EpisodeMedia(dataset, episode) as media:
        media.read(29)
        decoded_rows.clear()
        for position in (28, 27, 23, 22):
            assert (
                media.read(position)[CAMERAS[0]][0, 0, 0] == (10 + 30 * position) % 256
            )
        assert sum(decoded_rows) <= 8


@pytest.mark.parametrize("bad_pts,corrupt", [(None, False), (0, True)])
def test_untrustworthy_decoded_frame_is_rejected(
    tmp_path, monkeypatch, bad_pts, corrupt
):
    from fractions import Fraction
    from types import SimpleNamespace

    module = replay_module()

    class BrokenContainer:
        streams = SimpleNamespace(
            video=[SimpleNamespace(thread_count=0, time_base=Fraction(1, 15))]
        )

        def decode(self, **kwargs):
            yield SimpleNamespace(
                pts=bad_pts,
                time_base=Fraction(1, 15),
                is_corrupt=corrupt,
                to_ndarray=lambda **kw: np.zeros((32, 48, 3), np.uint8),
            )

        def close(self):
            pass

    monkeypatch.setattr(module.av, "open", lambda *_: BrokenContainer())
    stream = module._VideoStream(tmp_path / "bad.mp4", fps=15)
    try:
        with pytest.raises(ValueError, match="timestamp|corrupt"):
            stream.read(0)
    finally:
        stream.close()
