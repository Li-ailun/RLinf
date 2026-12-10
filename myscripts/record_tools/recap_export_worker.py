# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Bounded media writing and process isolation for one staged R1 Pro episode."""

from __future__ import annotations

import json
import os
import queue
import resource
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
from PIL import Image
from torch import Tensor


def _write_image(image: np.ndarray | Image.Image, fpath: Path) -> None:
    if isinstance(image, np.ndarray):
        if image.ndim != 3:
            raise ValueError(
                f"Expected a three-dimensional RGB image, got {image.shape}"
            )
        if image.shape[-1] != 3 and image.shape[0] == 3:
            image = image.transpose(1, 2, 0)
        if image.shape[-1] != 3:
            raise ValueError(f"Expected three RGB channels, got {image.shape}")
        if image.dtype != np.uint8:
            if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
                raise ValueError("Non-uint8 RGB image values must be in [0, 1]")
            image = (image * 255).astype(np.uint8)
        image = Image.fromarray(image)
    if not isinstance(image, Image.Image):
        raise TypeError(f"Unsupported image type: {type(image)}")
    image.save(fpath, format="PNG")


class BoundedImageWriter:
    """LeRobot image writer with bounded pending work and visible write errors."""

    def __init__(self, num_threads: int = 8, max_queue_size: int = 16) -> None:
        if num_threads < 0 or max_queue_size <= 0:
            raise ValueError(
                "Image writer needs non-negative threads and a positive queue size"
            )
        self._queue: queue.Queue[tuple[np.ndarray | Image.Image, Path] | None] = (
            queue.Queue(maxsize=max_queue_size)
        )
        self._submission_lock = threading.Lock()
        self._error_lock = threading.Lock()
        self._error: tuple[Path, Exception] | None = None
        self._stopped = False
        self._threads: list[threading.Thread] = []
        try:
            for _ in range(num_threads):
                thread = threading.Thread(target=self._run, daemon=True)
                thread.start()
                self._threads.append(thread)
        except BaseException:
            self.stop()
            raise

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            try:
                if job is None:
                    return
                with self._error_lock:
                    failed = self._error is not None
                if not failed:
                    _write_image(*job)
            except Exception as error:
                with self._error_lock:
                    if self._error is None:
                        self._error = (job[1], error.with_traceback(None))
            finally:
                self._queue.task_done()
                # Don't retain an image on a worker that is idle at the next get().
                del job

    def _raise_if_failed(self) -> None:
        with self._error_lock:
            failure = self._error
        if failure is not None:
            fpath, error = failure
            raise RuntimeError(f"Image write failed for {fpath}: {error}") from error

    def save_image(self, image: Tensor | np.ndarray | Image.Image, fpath: Path) -> None:
        """Write directly with zero threads; otherwise queue one PNG with backpressure."""
        with self._submission_lock:
            self._raise_if_failed()
            if self._stopped:
                raise RuntimeError("Image writer is stopped")
            if isinstance(image, Tensor):
                image = image.cpu().numpy()
            if not self._threads:
                _write_image(image, fpath)
                return
            self._queue.put((image, fpath))
            self._raise_if_failed()

    def wait_until_done(self) -> None:
        """Wait for pending writes and surface any asynchronous error."""
        self._queue.join()
        self._raise_if_failed()

    def stop(self) -> None:
        """Drain the queue, join every thread, and surface any write error."""
        with self._submission_lock:
            if self._stopped:
                return
            self._stopped = True
            for _ in self._threads:
                self._queue.put(None)
            for thread in self._threads:
                thread.join()
        self._raise_if_failed()


def _encode_av1_frames(
    imgs_dir: Path, video_path: Path, fps: int, *, overwrite: bool = False
) -> None:
    """Encode LeRobot's PNG sequence without SVT-AV1's default parallelism."""
    import av

    pattern = "frame_" + "[0-9]" * 6 + ".png"
    paths = sorted(imgs_dir.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No images found in {imgs_dir}")
    if video_path.exists() and not overwrite:
        raise FileExistsError(video_path)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(paths[0]) as first:
        width, height = first.size

    with av.open(str(video_path), "w") as output:
        stream = output.add_stream(
            "libsvtav1",
            fps,
            options={"g": "2", "crf": "30", "svtav1-params": "lp=2"},
        )
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        for path in paths:
            with Image.open(path) as image:
                frame = av.VideoFrame.from_image(image.convert("RGB"))
            output.mux(stream.encode(frame))
        output.mux(stream.encode())


def configure_bounded_encoder() -> None:
    """In an isolated exporter process, use the resource-limited AV1 encoder."""
    from lerobot.datasets import lerobot_dataset

    lerobot_dataset.encode_video_frames = _encode_av1_frames


def write_episode_isolated(
    input_root: Path,
    output_root: Path,
    repo_id: str,
    episode_dir: Path,
    options: dict,
    previous: dict | None,
) -> tuple[int, int]:
    """Write exactly one episode in a fresh process; never publish its staging tree."""
    output_root = output_root.resolve()
    episode_dir = episode_dir.resolve()
    request = {
        "input_root": str(input_root.resolve()),
        "output_root": str(output_root),
        "repo_id": repo_id,
        "episode_dir": str(episode_dir),
        "options": options,
        "previous": previous is not None,
    }
    env = os.environ.copy()
    datasets_config = sys.modules.get("datasets.config")
    if datasets_config is not None:
        env.setdefault(
            "HF_DATASETS_CACHE", str(Path(datasets_config.HF_DATASETS_CACHE).resolve())
        )
    repository_root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(
        prefix=".episode-worker-", dir=output_root.parent
    ) as temporary:
        request_path = Path(temporary) / "request.json"
        request_path.write_text(json.dumps(request), encoding="utf-8")
        args = [
            sys.executable,
            "-m",
            "myscripts.record_tools.recap_export_worker",
            str(request_path),
        ]
        with (Path(temporary) / "stderr.log").open("w+b") as log:
            try:
                subprocess.run(
                    args,
                    cwd=repository_root,
                    env=env,
                    stderr=log,
                    check=True,
                    close_fds=True,
                )
            except subprocess.CalledProcessError as error:
                length = log.seek(0, os.SEEK_END)
                log.seek(max(0, length - 8192))
                diagnostic = log.read().decode("utf-8", errors="replace").strip()
                raise RuntimeError(
                    f"Episode worker failed for {episode_dir} (exit status {error.returncode}): "
                    f"{diagnostic or 'no diagnostic output'}"
                ) from error
            except OSError as error:
                raise RuntimeError(
                    f"Cannot launch episode worker for {episode_dir}"
                ) from error

        try:
            episodes, frames = json.loads(
                request_path.with_name("result.json").read_text(encoding="utf-8")
            )
            if (
                type(episodes) is not int
                or type(frames) is not int
                or not 0 < episodes <= frames
            ):
                raise ValueError("Expected positive episode and frame counts")
        except (OSError, ValueError, TypeError) as error:
            raise RuntimeError(
                f"Invalid result from episode worker for {episode_dir}"
            ) from error
        return episodes, frames


def _run_request(request_path: Path) -> None:
    from myscripts.record_tools import finalize_lerobot_dataset as finalizer

    request = json.loads(request_path.read_text(encoding="utf-8"))
    input_root, output_root = Path(request["input_root"]), Path(request["output_root"])
    repo_id, options = request["repo_id"], request["options"]
    if options["image_storage"] == "video":
        configure_bounded_encoder()
    previous = (
        finalizer._existing_export(output_root, input_root, repo_id, options)
        if request["previous"]
        else None
    )
    result = finalizer._write_dataset(
        input_root,
        output_root,
        repo_id,
        episode_dirs=[Path(request["episode_dir"])],
        previous=previous,
        **options,
    )
    request_path.with_name("result.json").write_text(
        json.dumps(result), encoding="utf-8"
    )
    # Linux reports ru_maxrss in KiB. Report the isolated worker's peak, not a limit.
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"Episode worker pid={os.getpid()}: peak RSS={peak_rss:.1f} MiB", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(
            "Usage: python -m myscripts.record_tools.recap_export_worker REQUEST.json"
        )
    _run_request(Path(sys.argv[1]))
