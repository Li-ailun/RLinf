# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Resource and process boundaries of the local R1 Pro episode exporter."""

import json
import os
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
import pytest
from PIL import Image

from myscripts.record_tools.episode_staging_writer import EpisodeStagingWriter


def test_writer_blocks_when_pending_images_reach_queue_limit(tmp_path, monkeypatch):
    from myscripts.record_tools import recap_export_worker as worker

    started = threading.Event()
    release = threading.Event()
    producer_entered = threading.Event()
    real_write = worker._write_image

    def slow_first_write(image, fpath):
        if fpath.name == "first.png":
            started.set()
            assert release.wait(5)
        real_write(image, fpath)

    monkeypatch.setattr(worker, "_write_image", slow_first_write)
    writer = worker.BoundedImageWriter(num_threads=1, max_queue_size=1)
    image = np.full((4, 5, 3), [12, 143, 245], dtype=np.uint8)

    def submit_third():
        producer_entered.set()
        assert not threading.current_thread().daemon
        writer.save_image(image, tmp_path / "third.png")

    with ThreadPoolExecutor(max_workers=1) as executor:
        try:
            writer.save_image(image, tmp_path / "first.png")
            assert started.wait(5)
            writer.save_image(image, tmp_path / "second.png")
            third = executor.submit(submit_third)
            assert producer_entered.wait(5)
            with pytest.raises(TimeoutError):
                third.result(timeout=0.1)
        finally:
            release.set()
            writer.stop()
    third.result(timeout=1)
    with Image.open(tmp_path / "third.png") as saved:
        assert saved.format == "PNG"
        np.testing.assert_array_equal(saved, image)


def test_async_png_failure_surfaces_and_worker_joins(tmp_path, monkeypatch):
    from myscripts.record_tools import recap_export_worker as worker

    release = threading.Event()

    def fail_write(image, fpath):
        assert release.wait(5)
        raise OSError("synthetic disk full")

    monkeypatch.setattr(worker, "_write_image", fail_write)
    writer = worker.BoundedImageWriter(num_threads=1, max_queue_size=1)
    pixels = np.zeros((4, 5, 3), dtype=np.uint8)
    try:
        writer.save_image(pixels, tmp_path / "bad.png")
        writer.save_image(pixels, tmp_path / "queued.png")
        release.set()
        with pytest.raises(RuntimeError, match="bad.png.*synthetic disk full") as error:
            writer.wait_until_done()
        assert isinstance(error.value.__cause__, OSError)
        with pytest.raises(RuntimeError, match="synthetic disk full"):
            writer.save_image(pixels, tmp_path / "later.png")
    finally:
        release.set()
        with pytest.raises(RuntimeError, match="synthetic disk full"):
            writer.stop()
    assert not any(thread.is_alive() for thread in writer._threads)
    writer.stop()  # Once joined, cleanup may safely be repeated.


def test_zero_threads_writes_png_immediately_and_surfaces_real_io_failure(tmp_path):
    from myscripts.record_tools import recap_export_worker as worker

    writer = worker.BoundedImageWriter(num_threads=0)
    pixels = np.full((3, 4, 3), [15, 42, 81], np.uint8)
    try:
        destination = tmp_path / "now.png"
        writer.save_image(pixels, destination)
        with Image.open(destination) as saved:
            np.testing.assert_array_equal(saved, pixels)
        with pytest.raises(OSError, match="missing"):
            writer.save_image(pixels, tmp_path / "missing" / "never.png")
        writer.wait_until_done()
    finally:
        writer.stop()


def test_failed_worker_cleans_request_and_names_source(tmp_path, monkeypatch):
    from myscripts.record_tools import recap_export_worker as worker

    output = tmp_path / "transaction" / "dataset"
    output.mkdir(parents=True)
    episode = tmp_path / "raw" / "episode_1"
    options = {"image_storage": "video", "image_writer_threads": 3}

    def kill_after_request(argv, *, cwd, env, stderr, check, **kwargs):
        assert argv[:3] == [sys.executable, "-m", worker.__name__]
        request_path = Path(argv[3])
        assert request_path.is_relative_to(output.parent)
        assert not request_path.is_relative_to(output)
        request = json.loads(request_path.read_text())
        assert request["episode_dir"] == str(episode)
        assert request["options"] == options
        assert request["previous"] is True
        assert (cwd / "myscripts/record_tools/recap_export_worker.py").is_file()
        assert env["HF_DATASETS_CACHE"] == str(tmp_path / "arrow")
        stderr.write(b"synthetic signal diagnostic\n")
        assert check is True
        assert kwargs["close_fds"] is True
        raise subprocess.CalledProcessError(-9, argv)

    monkeypatch.setattr(worker.subprocess, "run", kill_after_request)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "arrow"))
    with pytest.raises(
        RuntimeError, match=r"episode_1.*-9.*synthetic signal diagnostic"
    ):
        worker.write_episode_isolated(
            episode.parent, output, "test/r1pro", episode, options, {"opaque": object()}
        )
    assert list(output.parent.iterdir()) == [output]


def test_isolated_video_worker_creates_then_appends_one_episode(
    tmp_path, monkeypatch, capfd
):
    from myscripts.record_tools import recap_export_worker as worker
    from myscripts.record_tools.recap_export_transaction import staged_export

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "arrow"))
    monkeypatch.chdir(tmp_path)
    staging = EpisodeStagingWriter(tmp_path / "raw")
    episodes = []
    for episode_index, length in enumerate((3, 1)):
        staging.start(
            prompt="stack the plates", metadata={"execute": True, "rate_hz": 15.0}
        )
        for index in range(length):
            mono = (episode_index + 1) * 1_000_000_000 + index * 66_666_667
            staging.append_frame(
                images={
                    key: np.full(
                        (36 if key == "cam_high" else 48, 64, 3),
                        30 + index * 20,
                        np.uint8,
                    )
                    for key in ("cam_high", "cam_left_wrist", "cam_right_wrist")
                },
                state20=np.arange(20, dtype=np.float32),
                action20=np.arange(20, dtype=np.float32) + 100,
                raw_action20=np.arange(20, dtype=np.float32) + 100,
                timestamp_ns=mono + 10_000_000_000,
                monotonic_timestamp_ns=mono,
                control_tick_index=index,
                control_generation=0,
                policy_publish_monotonic_ns=mono + 1_000_000,
                safety="ok",
                action_chunk_index=index,
                policy_query_id=1,
            )
        staging.pause_recording(outcome="success", reason="test")
        episodes.append(staging.finalize_accept(outcome="success"))

    source = tmp_path / "raw" / "accepted"
    output = tmp_path / "export"
    options = {
        "fps": 15,
        "action_layout": "16d",
        "image_storage": "video",
        "action_horizon": 50,
        "image_writer_threads": 2,
        "temporal_max_jitter_ms": 35.0,
        "policy_publish_max_latency_ms": 80.0,
        "intervention_action_future_tolerance_ms": 25.0,
        "allow_temporal_gaps": False,
        "allow_dry_run": False,
    }
    with staged_export(output) as working:
        assert worker.write_episode_isolated(
            source, working, "test/isolated", episodes[0], options, None
        ) == (1, 3)
    first = output / "videos/chunk-000/observation.images.cam_high/episode_000000.mp4"
    before_append = first.read_bytes()
    with staged_export(output) as working:
        assert worker.write_episode_isolated(
            source, working, "test/isolated", episodes[1], options, {"exists": object()}
        ) == (2, 4)
    assert first.read_bytes() == before_append
    assert len(list((output / "videos").rglob("*.mp4"))) == 6
    assert not list(output.rglob("request.json"))
    assert not list(output.rglob("result.json"))
    assert not (output / "meta/recap_export_index.json").exists()
    measurements = re.findall(
        r"Episode worker pid=(\d+): peak RSS=([\d.]+) MiB", capfd.readouterr().out
    )
    assert len(measurements) == 2
    assert len({os.getpid(), *(int(pid) for pid, _ in measurements)}) == 3
    assert all(float(rss) > 0 for _, rss in measurements)
    with av.open(str(first)) as video:
        stream = video.streams.video[0]
        assert stream.codec.canonical_name == "av1"
        assert stream.codec_context.pix_fmt == "yuv420p"
        assert (stream.width, stream.height, stream.average_rate) == (640, 360, 15)
        decoded = list(video.decode(video=0))
        assert [
            float(frame.pts * frame.time_base) for frame in decoded
        ] == pytest.approx([0, 1 / 15, 2 / 15])
        assert [bool(frame.key_frame) for frame in decoded] == [True, False, True]
