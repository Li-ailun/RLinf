# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Tests for the current R1 Pro RECAP episode lifecycle and staging contract."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import pytest


_TOOLKIT = Path(__file__).resolve().parents[2] / "myscripts/record_tools"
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


def _images():
    return {
        name: np.zeros((9 if name == "cam_high" else 12, 16, 3), dtype=np.uint8)
        for name in writer_module.CAMERA_NAMES
    }


def _append_policy_frame(
    writer,
    *,
    control_tick_index: int = 0,
    monotonic_timestamp_ns: int = 1_000_000_000,
):
    return writer.append_frame(
        images=_images(),
        state20=np.arange(20, dtype=np.float32),
        action20=np.arange(20, dtype=np.float32),
        raw_action20=np.arange(20, dtype=np.float32),
        timestamp_ns=2_000_000_000 + control_tick_index,
        monotonic_timestamp_ns=monotonic_timestamp_ns,
        control_tick_index=control_tick_index,
        control_generation=0,
        policy_publish_monotonic_ns=monotonic_timestamp_ns + 1_000_000,
        safety="ok",
        action_chunk_index=0,
        policy_query_id=1,
    )


def test_keyboard_requires_sf_reset_and_disposition_sequence():
    """Formal lifecycle is START -> S/F -> R -> A/D/Q."""
    controller = keyboard.EpisodeKeyboardController()

    # S/F is illegal before an episode has started.
    assert controller.handle_key("s") is None
    assert controller.phase == keyboard.EpisodePhase.READY

    start = controller.handle_key("\n")
    assert start.action == keyboard.ControlAction.START
    assert controller.phase == keyboard.EpisodePhase.RUNNING

    finish = controller.handle_key("f")
    assert finish.action == keyboard.ControlAction.SET_OUTCOME
    assert finish.outcome == keyboard.EpisodeOutcome.FAILURE
    assert controller.outcome == keyboard.EpisodeOutcome.FAILURE
    assert controller.phase == keyboard.EpisodePhase.PAUSED

    # A/D/Q are not legal before the physical reset completes.
    assert controller.handle_key("a") is None

    reset = controller.handle_key("r")
    assert reset.action == keyboard.ControlAction.REQUEST_RESET

    # The keyboard event requests reset; the rollout client owns the
    # physical reset transition itself.
    assert controller.phase == keyboard.EpisodePhase.PAUSED

    controller.begin_reset()
    assert controller.phase == keyboard.EpisodePhase.RESETTING

    controller.complete_reset()
    assert controller.phase == keyboard.EpisodePhase.AWAITING_DISPOSITION

    disposition = controller.handle_key("a")
    assert disposition.action == keyboard.ControlAction.DISPOSITION
    assert disposition.disposition == keyboard.EpisodeDisposition.ACCEPT

    controller.complete_disposition(quit_round=False)
    assert controller.phase == keyboard.EpisodePhase.READY
    assert controller.outcome is None

    next_episode = controller.handle_key(" ")
    assert next_episode.action == keyboard.ControlAction.START
    assert controller.phase == keyboard.EpisodePhase.RUNNING


def test_keyboard_emergency_stop_requires_running_and_reset_before_disposition():
    """ESC is an emergency stop only for a currently running episode."""
    controller = keyboard.EpisodeKeyboardController()

    # READY has no active behavior episode to emergency-stop.
    assert controller.handle_key("\x1b") is None
    assert controller.phase == keyboard.EpisodePhase.READY

    controller.handle_key("\n")
    assert controller.phase == keyboard.EpisodePhase.RUNNING

    stop = controller.handle_key("\x1b")
    assert stop.action == keyboard.ControlAction.EMERGENCY_STOP
    assert controller.phase == keyboard.EpisodePhase.EMERGENCY_STOP

    # Disposition cannot happen before reset.
    assert controller.handle_key("d") is None

    reset = controller.handle_key("r")
    assert reset.action == keyboard.ControlAction.REQUEST_RESET

    controller.begin_reset()
    assert controller.phase == keyboard.EpisodePhase.RESETTING

    controller.complete_reset()
    assert controller.phase == keyboard.EpisodePhase.AWAITING_DISPOSITION

    discard = controller.handle_key("d")
    assert discard.action == keyboard.ControlAction.DISPOSITION
    assert discard.disposition == keyboard.EpisodeDisposition.DISCARD

    controller.complete_disposition(quit_round=False)
    assert controller.phase == keyboard.EpisodePhase.READY


def test_completed_physical_reset_waits_for_operator_disposition():
    """Reset completion must wait at AWAITING_DISPOSITION, not auto-start."""
    class FakeBaseClient:
        pass

    client_class = rollout._make_rollout_client_class(  # noqa: SLF001
        SimpleNamespace(R1ProRosOpenPIClient=FakeBaseClient)
    )
    client = client_class.__new__(client_class)

    client._reset_done = SimpleNamespace(is_set=lambda: True)  # noqa: SLF001
    client._reset_thread = None  # noqa: SLF001
    client._reset_error = None  # noqa: SLF001

    client.episode_controller = keyboard.EpisodeKeyboardController()
    client.episode_controller.phase = keyboard.EpisodePhase.RESETTING

    messages = []
    client.get_logger = lambda: SimpleNamespace(  # noqa: E731
        info=lambda message: messages.append(message),
        error=lambda message: messages.append(message),
    )

    client._maybe_finish_reset()  # noqa: SLF001

    assert (
        client.episode_controller.phase
        == keyboard.EpisodePhase.AWAITING_DISPOSITION
    )
    assert any("A accept" in message for message in messages)


def test_episode_writer_accepts_only_sealed_nonempty_success(tmp_path):
    """Accepted data requires S/F sealing and at least one behavior frame."""
    writer = writer_module.EpisodeStagingWriter(tmp_path)

    episode_id = writer.start(
        prompt="hang the wire stripper",
        metadata={"rate_hz": 15.0},
    )

    _append_policy_frame(writer)

    assert writer.frame_count == 1
    assert writer.timeline_frame_count == 1
    assert writer.last_timeline_control_tick == 0

    writer.pause_recording(
        outcome="success",
        reason="operator_success",
        paused_at_ns=3_000_000_000,
        paused_monotonic_ns=2_000_000_000,
    )

    assert writer.recording_paused is True

    # S/F is an exact behavior boundary. No frame may be appended afterward.
    with pytest.raises(RuntimeError):
        _append_policy_frame(
            writer,
            control_tick_index=1,
            monotonic_timestamp_ns=3_000_000_000,
        )

    output = writer.finalize_accept(outcome="success")

    assert output.name == "episode000"
    assert output.parent.name == "success"
    assert not (tmp_path / ".partial" / episode_id).exists()

    manifest = json.loads((output / "manifest.json").read_text())

    assert manifest["accepted"] is True
    assert manifest["category"] == "success"
    assert manifest["outcome"] == "success"
    assert manifest["is_success"] is True

    assert manifest["policy_frame_count"] == 1
    assert manifest["intervention_frame_count"] == 0
    assert manifest["timeline_frame_count"] == 1

    assert manifest["recording_paused"] is True
    assert manifest["operator_outcome"] == "success"
    assert manifest["episode_end_control_tick_index"] == 0

    assert (
        manifest["temporal_stitch_contract"]["timeline_semantics"]
        == "active_control_segments_concat"
    )

    assert (output / "frames.jsonl").is_file()
    assert (output / "timeline.jsonl").is_file()


def test_empty_episode_cannot_be_accepted_but_can_be_discarded(tmp_path):
    """Zero-frame attempts must never enter accepted training data."""
    writer = writer_module.EpisodeStagingWriter(tmp_path)

    writer.start(prompt="hang the wire stripper")

    writer.pause_recording(
        outcome="success",
        reason="operator_success",
    )

    with pytest.raises(
        RuntimeError,
        match="zero recorded behavior frames",
    ):
        writer.finalize_accept(outcome="success")

    # Failed acceptance must leave the staging attempt recoverable.
    assert writer.active is True

    output = writer.finalize_discard(reason="empty_episode")

    assert output.parent.name == "discarded"

    manifest = json.loads((output / "manifest.json").read_text())

    assert manifest["accepted"] is False
    assert manifest["category"] == "discarded"
    assert manifest["outcome"] is None
    assert manifest["is_success"] is None
    assert manifest["discard_reason"] == "empty_episode"
    assert manifest["timeline_frame_count"] == 0


def test_finalize_lerobot_preserves_success_and_failure(tmp_path):
    """Accepted S/F labels must survive Raw -> mixed LeRobot conversion."""
    staging = tmp_path / "staging"

    for index, outcome in enumerate(
        (
            keyboard.EpisodeOutcome.SUCCESS,
            keyboard.EpisodeOutcome.FAILURE,
        )
    ):
        writer = writer_module.EpisodeStagingWriter(staging)

        writer.start(
            prompt="hang the wire stripper",
            metadata={
                "rate_hz": 15.0,
                "execute": True,
            },
        )

        _append_policy_frame(
            writer,
            control_tick_index=0,
            monotonic_timestamp_ns=1_000_000_000 + index,
        )

        writer.pause_recording(
            outcome=outcome.value,
            reason=f"operator_{outcome.value}",
            paused_at_ns=3_000_000_000 + index,
            paused_monotonic_ns=2_000_000_000 + index,
        )

        writer.finalize_accept(outcome=outcome.value)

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
        table = pq.read_table(
            parquet_file,
            columns=["is_success", "done"],
        )

        labels.append(table["is_success"][0].as_py())
        assert table["done"][0].as_py() is True

    assert sorted(labels) == [False, True]
