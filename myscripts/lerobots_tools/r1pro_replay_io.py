# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Local-only LeRobot v2.1 reader for keyboard replay (no ROS or HF imports).

Like OpenPI's keyboard_video_io, videos are streamed rather than materialized.
PyAV handles AV1 independently of OpenCV's video backend. Embedded Parquet images
are read in small batches; numeric trajectories alone are loaded eagerly.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow.parquet as pq

CAMERAS = tuple(
    f"observation.images.cam_{suffix}"
    for suffix in ("high", "left_wrist", "right_wrist")
)


def scalar(value):
    """Unwrap scalar and length-one LeRobot feature representations."""
    array = np.asarray(value)
    if array.size != 1:
        raise ValueError(f"Expected scalar feature, got shape {array.shape}")
    return array.reshape(-1)[0].item()


@dataclass
class ReplayEpisode:
    episode_index: int
    parquet: Path
    row_positions: np.ndarray
    frame_index: np.ndarray
    timestamps: np.ndarray
    states: np.ndarray
    actions: np.ndarray
    sources: np.ndarray
    outcome: str
    prompt: str

    def __len__(self):
        return len(self.frame_index)


class ReplayDataset:
    """Discover local episodes without loading images or downloading anything."""

    def __init__(self, root: Path | str):
        self.root = Path(root).expanduser().resolve()
        with (self.root / "meta/info.json").open() as stream:
            self.info = json.load(stream)
        if self.info.get("codebase_version") != "v2.1":
            raise ValueError("This viewer expects a LeRobot v2.1 dataset")
        self.fps = float(self.info["fps"])
        if not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("Dataset fps must be finite and positive")
        features = self.info["features"]
        shape = features["action"]["shape"]
        if shape not in ([16], [20]) or features["observation.state"]["shape"] != shape:
            raise ValueError(
                "R1 Pro state/action must have matching [16] or [20] shapes"
            )
        self.dimension = int(shape[0])
        self.cameras = list(CAMERAS)
        for camera in self.cameras:
            if features.get(camera, {}).get("dtype") not in ("image", "video"):
                raise ValueError(f"Missing/unsupported R1 Pro camera: {camera}")
        self._paths = {}
        for path in sorted((self.root / "data").rglob("*.parquet")):
            indices = (
                pq.read_table(path, columns=["episode_index"]).column(0).to_pylist()
            )
            for index in sorted({int(scalar(v)) for v in indices}):
                if index in self._paths:
                    raise ValueError(
                        f"Episode {index} occurs in multiple Parquet files"
                    )
                self._paths[index] = path
        self.episodes = sorted(self._paths)
        if not self.episodes:
            raise FileNotFoundError(
                f"No episode Parquet files under {self.root / 'data'}"
            )
        self.tasks = {}
        tasks_path = self.root / "meta/tasks.jsonl"
        if tasks_path.exists():
            for line in tasks_path.read_text().splitlines():
                row = json.loads(line)
                self.tasks[int(row["task_index"])] = row["task"]

    def load_episode(self, episode_index: int) -> ReplayEpisode:
        if episode_index not in self._paths:
            raise ValueError(
                f"Episode {episode_index} not found; available: {self.episodes}"
            )
        path = self._paths[episode_index]
        required = [
            "episode_index",
            "frame_index",
            "timestamp",
            "observation.state",
            "action",
        ]
        optional = ["action_source", "intervention_flag", "is_success", "task_index"]
        with pq.ParquetFile(path) as parquet:
            names = parquet.schema_arrow.names
            columns = required + [key for key in optional if key in names]
            # A persisted pandas RangeIndex is not the physical Parquet row ordinal.
            df = parquet.read(columns=columns).to_pandas().reset_index(drop=True)
        df = df[df["episode_index"].map(scalar) == episode_index].sort_values(
            "frame_index"
        )
        n = len(df)
        frame_index = np.array([scalar(v) for v in df["frame_index"]])
        if not n or not np.array_equal(frame_index, np.arange(n)):
            raise ValueError(
                f"Episode {episode_index}: frame_index must be unique and contiguous from 0"
            )
        timestamps = np.array([scalar(v) for v in df["timestamp"]], dtype=np.float64)
        if not np.isfinite(timestamps).all() or not np.allclose(
            timestamps, np.arange(n) / self.fps, atol=1e-3, rtol=0
        ):
            raise ValueError(
                f"Episode {episode_index}: timestamp/frame_index/fps mismatch"
            )
        states, actions = (
            np.stack(df[key]).astype(np.float32)
            for key in ("observation.state", "action")
        )
        if any(
            a.shape != (n, self.dimension) or not np.isfinite(a).all()
            for a in (states, actions)
        ):
            raise ValueError(
                f"Episode {episode_index}: non-finite or incorrectly shaped state/action"
            )
        sources = np.full(n, -1, dtype=np.int8)
        for key in ("intervention_flag", "action_source"):
            if key in df:
                values = np.array([scalar(v) for v in df[key]])
                if not np.isin(values, [0, 1]).all():
                    raise ValueError(f"Invalid {key}; expected 0/1")
                if (
                    key == "action_source"
                    and "intervention_flag" in df
                    and not np.array_equal(values, sources)
                ):
                    raise ValueError("action_source and intervention_flag disagree")
                sources = values.astype(np.int8)
        outcome = "unknown"
        if "is_success" in df:
            results = [scalar(v) for v in df["is_success"]]
            if all(v in (False, True) for v in results) and len(set(results)) == 1:
                outcome = "success" if results[0] else "failure"
        prompt = "unknown"
        if "task_index" in df:
            prompt = self.tasks.get(int(scalar(df["task_index"].iloc[0])), "unknown")
        return ReplayEpisode(
            episode_index,
            path,
            df.index.to_numpy(),
            frame_index.astype(int),
            timestamps,
            states,
            actions,
            sources,
            outcome,
            prompt,
        )

    def video_path(self, camera: str, episode_index: int) -> Path:
        template = self.info.get("video_path")
        if not template:
            raise ValueError("Video camera requires info.json video_path")
        chunk_size = int(self.info.get("chunks_size", 1000))
        if chunk_size <= 0:
            raise ValueError("chunks_size must be positive")
        path = self.root / template.format(
            episode_chunk=episode_index // chunk_size,
            episode_index=episode_index,
            video_key=camera,
        )
        if not path.is_file():
            raise FileNotFoundError(f"Missing camera video: {path}")
        return path


def decode_image(value, root: Path) -> np.ndarray:
    """Decode embedded bytes/path/RGB arrays into OpenCV BGR."""
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return decode_image(value["bytes"], root)
        if value.get("path"):
            return decode_image(value["path"], root)
        for key in ("array", "data", "image"):
            if value.get(key) is not None:
                return decode_image(value[key], root)
    image = None
    if isinstance(value, (bytes, bytearray, memoryview)):
        image = cv2.imdecode(np.frombuffer(value, dtype=np.uint8), cv2.IMREAD_COLOR)
    elif isinstance(value, str):
        path = Path(value)
        path = path if path.is_absolute() else root / path
        if not path.is_file():
            raise FileNotFoundError(path)
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    elif isinstance(value, np.ndarray):
        array = value
        if (
            array.ndim == 3
            and array.shape[0] in (1, 3, 4)
            and array.shape[-1] not in (1, 3, 4)
        ):
            array = array.transpose(1, 2, 0)
        if array.dtype != np.uint8:
            array = np.clip(array * (255 if array.max() <= 1 else 1), 0, 255).astype(
                np.uint8
            )
        if array.ndim == 3 and array.shape[-1] == 3:
            image = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
    if image is None:
        raise ValueError("Missing or undecodable Parquet image")
    return image


class _ImageBatches:
    """Seek by row group; retain at most eight small batches for nearby backsteps."""

    def __init__(self, path: Path, columns: list[str]):
        self.parquet = pq.ParquetFile(path)
        self.columns = columns
        self.offsets = np.r_[
            0,
            np.cumsum([
                self.parquet.metadata.row_group(i).num_rows
                for i in range(self.parquet.metadata.num_row_groups)
            ]),
        ]
        self.iterator = iter(())
        self.group = None
        self.cursor = 0
        self.cache = OrderedDict()

    def read(self, position: int):
        for start, rows in list(self.cache.items()):
            if start <= position < start + len(rows):
                self.cache.move_to_end(start)
                return rows[position - start]
        group = int(np.searchsorted(self.offsets, position, side="right") - 1)
        if not 0 <= position < self.offsets[-1]:
            raise IndexError(position)
        if group != self.group or position < self.cursor:
            self.iterator = self.parquet.iter_batches(
                batch_size=8, columns=self.columns, row_groups=[group]
            )
            self.group = group
            self.cursor = int(self.offsets[group])
        while True:
            rows = next(self.iterator).to_pylist()
            start = self.cursor
            self.cursor += len(rows)
            self.cache[start] = rows
            if len(self.cache) > 8:
                self.cache.popitem(last=False)
            if start <= position < self.cursor:
                return rows[position - start]

    def close(self):
        self.iterator = iter(())
        self.cache.clear()
        self.parquet.close()


class _VideoStream:
    def __init__(self, path: Path, fps: float):
        self.path, self.fps = path, fps
        self.container = None
        self.position = -1
        self.image = None
        try:
            self.container = av.open(str(self.path))
            self.stream = self.container.streams.video[0]
            self.stream.thread_count = 2
            self.iterator = self.container.decode(video=0)
        except Exception:
            self.close()
            raise

    def read(self, position: int):
        if self.container is None:
            raise RuntimeError(f"Video stream is closed: {self.path}")
        if position == self.position:
            return self.image
        if position != self.position + 1:
            # Seek to the nearest preceding keyframe, then validate PTS exactly.
            # Do not decode from episode start on each ',' key near its end.
            offset = int(round(position / self.fps / self.stream.time_base))
            self.container.seek(
                offset, stream=self.stream, backward=True, any_frame=False
            )
            self.iterator = self.container.decode(video=0)
        while True:
            try:
                frame = next(self.iterator)
            except StopIteration as exc:
                raise EOFError(
                    f"Video ended before frame {position}: {self.path}"
                ) from exc
            if frame.is_corrupt:
                raise ValueError(f"Decoder marked frame corrupt: {self.path}")
            if frame.pts is None or frame.time_base is None:
                raise ValueError(f"Missing video timestamp: {self.path}")
            timestamp = float(frame.pts * frame.time_base)
            frame_position = round(timestamp * self.fps)
            if (
                abs(timestamp - frame_position / self.fps) > 1e-3
                or frame_position > position
            ):
                raise ValueError(
                    f"Video timestamp mismatch at frame {position}: {self.path}"
                )
            if frame_position == position:
                self.image = frame.to_ndarray(format="bgr24")
                self.position = position
                return self.image

    def close(self):
        if self.container is not None:
            self.container.close()
            self.container = None
        self.image = None


class EpisodeMedia:
    """Read all cameras at one numeric-row position and release resources on exit."""

    def __init__(self, dataset: ReplayDataset, episode: ReplayEpisode):
        self.dataset, self.episode = dataset, episode
        self.videos = {}
        self.images = None
        self.closed = False
        try:
            image_columns = []
            for camera in dataset.cameras:
                if dataset.info["features"][camera]["dtype"] == "video":
                    self.videos[camera] = _VideoStream(
                        dataset.video_path(camera, episode.episode_index), dataset.fps
                    )
                else:
                    image_columns.append(camera)
            if image_columns:
                self.images = _ImageBatches(episode.parquet, image_columns)
        except Exception:
            self.close()
            raise

    def read(self, position: int) -> dict[str, np.ndarray]:
        if self.closed:
            raise RuntimeError("Episode media is closed")
        if not 0 <= position < len(self.episode):
            raise IndexError(position)
        frames = {camera: video.read(position) for camera, video in self.videos.items()}
        if self.images is not None:
            row = self.images.read(int(self.episode.row_positions[position]))
            frames.update({
                camera: decode_image(value, self.dataset.root)
                for camera, value in row.items()
            })
        return frames

    def close(self):
        for video in self.videos.values():
            video.close()
        self.videos.clear()
        if self.images is not None:
            self.images.close()
            self.images = None
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
