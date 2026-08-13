# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Tests for R1 Pro keyboard classification and staging persistence."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq

_TOOLKIT = Path(__file__).resolve().parents[2] / "toolkits/recap_r1pro"
sys.path.insert(0, str(_TOOLKIT))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _TOOLKIT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


keyboard = _load("keyboard_episode_controller")
writer_module = _load("episode_staging_writer")
finalizer = _load("finalize_lerobot_dataset")
rollout = _load("r1pro_recap_rollout_node")


def test_keyboard_requires_legal_episode_transitions():
    """Labels are accepted only while an episode is running."""
    controller = keyboard.EpisodeKeyboardController()
    assert controller.handle_key("s") is None

    start = controller.handle_key("\n")
    assert start.action == keyboard.ControlAction.START
    assert controller.phase == keyboard.EpisodePhase.RUNNING

    finish = controller.handle_key("f")
    assert finish.action == keyboard.ControlAction.FINALIZE
    assert finish.decision == keyboard.EpisodeDecision.FAILURE
    assert controller.phase == keyboard.EpisodePhase.FINALIZING

    controller.complete_finalize()
    assert controller.phase == keyboard.EpisodePhase.RESET_REQUIRED

    reset = controller.handle_key("r")
    assert reset.action == keyboard.ControlAction.RESET
    assert controller.phase == keyboard.EpisodePhase.RESETTING

    controller.complete_reset()
    assert controller.phase == keyboard.EpisodePhase.READY

    next_episode = controller.handle_key(" ")
    assert next_episode.action == keyboard.ControlAction.START
    assert controller.phase == keyboard.EpisodePhase.RUNNING


def test_keyboard_reset_is_required_after_emergency_stop():
    """Emergency stop requires R before a physical reset may start."""
    controller = keyboard.EpisodeKeyboardController()
    stop = controller.handle_key("\x1b")
    assert stop.action == keyboard.ControlAction.EMERGENCY_STOP
    assert controller.phase == keyboard.EpisodePhase.EMERGENCY_STOP

    reset = controller.handle_key("r")
    assert reset.action == keyboard.ControlAction.RESET
    assert controller.phase == keyboard.EpisodePhase.RESETTING

    interrupted = controller.handle_key("\x1b")
    assert interrupted.action == keyboard.ControlAction.EMERGENCY_STOP
    assert controller.phase == keyboard.EpisodePhase.EMERGENCY_STOP


def test_completed_physical_reset_waits_for_operator_start(monkeypatch):
    """A completed reset must return to READY without creating an episode."""

    class FakeBaseClient:
        pass

    client_class = rollout._make_rollout_client_class(  # noqa: SLF001
        SimpleNamespace(R1ProRosOpenPIClient=FakeBaseClient)
    )
    client = client_class.__new__(client_class)
    client._reset_deadline = 1.0  # noqa: SLF001
    client._reset_status_logged = False  # noqa: SLF001
    client._ready = lambda: True  # noqa: SLF001
    client.episode_controller = keyboard.EpisodeKeyboardController()
    client.episode_controller.phase = keyboard.EpisodePhase.RESETTING
    client.get_logger = lambda: SimpleNamespace(info=lambda _message: None)
    started = []
    client._start_episode = lambda: started.append(True)  # noqa: SLF001
    monkeypatch.setattr(rollout.time, "monotonic", lambda: 2.0)

    client._maybe_complete_reset()  # noqa: SLF001

    assert client.episode_controller.phase == keyboard.EpisodePhase.READY
    assert started == []


def test_episode_writer_atomically_classifies_success(tmp_path):
    """A retained episode must leave .partial with a complete manifest."""
    writer = writer_module.EpisodeStagingWriter(tmp_path)
    episode_id = writer.start(prompt="hang the wire stripper")
    images = {
        name: np.zeros((8, 8, 3), dtype=np.uint8) for name in writer_module.CAMERA_NAMES
    }
    writer.append_frame(
        images=images,
        state20=np.arange(20, dtype=np.float32),
        action20=np.arange(20, dtype=np.float32),
        raw_action20=np.arange(20, dtype=np.float32),
        timestamp_ns=123,
        safety="ok",
        action_chunk_index=0,
        policy_query_id=1,
    )
    output = writer.finalize(keyboard.EpisodeDecision.SUCCESS)

    assert output.name == episode_id
    assert output.parent.name == "success"
    assert not (tmp_path / ".partial" / episode_id).exists()
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["is_success"] is True
    assert manifest["frame_count"] == 1
    assert (output / "frames.jsonl").is_file()


def test_empty_episode_is_recoverable_discard(tmp_path):
    """An accidental empty success label must never enter accepted data."""
    writer = writer_module.EpisodeStagingWriter(tmp_path)
    writer.start(prompt="hang the wire stripper")
    output = writer.finalize(keyboard.EpisodeDecision.SUCCESS)

    assert output.parent.name == "discarded"
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["decision"] == "discard"
    assert manifest["is_success"] is None


def test_finalize_lerobot_preserves_success_and_failure(tmp_path):
    """Accepted labels must become constant per-frame LeRobot columns."""
    staging = tmp_path / "staging"
    images = {
        name: np.zeros((8, 8, 3), dtype=np.uint8) for name in writer_module.CAMERA_NAMES
    }
    for decision in (
        keyboard.EpisodeDecision.SUCCESS,
        keyboard.EpisodeDecision.FAILURE,
    ):
        writer = writer_module.EpisodeStagingWriter(staging)
        writer.start(prompt="hang the wire stripper")
        writer.append_frame(
            images=images,
            state20=np.zeros(20, dtype=np.float32),
            action20=np.ones(20, dtype=np.float32),
            raw_action20=np.ones(20, dtype=np.float32),
            timestamp_ns=123,
            safety="ok",
            action_chunk_index=0,
            policy_query_id=1,
        )
        writer.finalize(decision)

    output = tmp_path / "lerobot"
    episodes, frames = finalizer.convert_dataset(
        staging / "accepted",
        output,
        "lixiang/r1pro_recap_test",
        image_writer_threads=0,
    )

    assert (episodes, frames) == (2, 2)
    parquet_files = sorted((output / "data").rglob("*.parquet"))
    assert len(parquet_files) == 2
    labels = []
    for parquet_file in parquet_files:
        table = pq.read_table(parquet_file, columns=["is_success", "done"])
        labels.append(table["is_success"][0].as_py())
        assert table["done"][0].as_py() is True
    assert sorted(labels) == [False, True]
