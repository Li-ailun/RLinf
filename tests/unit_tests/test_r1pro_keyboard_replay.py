# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Semantics, transport and actual offline rendering for the keyboard viewer."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from test_r1pro_replay_io import make_dataset

from myscripts.lerobots_tools.r1pro_replay_io import EpisodeMedia, ReplayDataset


def viewer():
    from myscripts.lerobots_tools import replay_r1pro_lerobot_keyboard

    return replay_r1pro_lerobot_keyboard


@pytest.mark.parametrize("dim,want", [(16, [7, 15, 0, 8]), (20, [15, 7, 8, 0, 16])])
@pytest.mark.parametrize("named", [True, False])
def test_plots_select_physical_sides_and_omit_16d_torso(tmp_path, dim, want, named):
    info, _ = make_dataset(tmp_path, dim=dim)
    if not named:
        for key in ("action", "observation.state"):
            info["features"][key].pop("names")
    channels = viewer().resolve_channels(info)
    assert [c.action_index for c in channels] == want
    assert [c.state_index for c in channels] == want
    assert [c.name for c in channels] == [
        "left_gripper",
        "right_gripper",
        "left_arm_joint0",
        "right_arm_joint0",
    ] + (["torso_joint0"] if dim == 20 else [])


def test_metadata_names_override_storage_order_independently(tmp_path):
    info, _ = make_dataset(tmp_path)
    info["features"]["action"]["names"] = info["features"]["action"]["names"][::-1]
    channels = viewer().resolve_channels(info)
    assert [c.action_index for c in channels] == [8, 0, 15, 7]
    assert [c.state_index for c in channels] == [7, 15, 0, 8]


def test_bad_named_metadata_does_not_silently_plot_other_joint(tmp_path):
    info, _ = make_dataset(tmp_path)
    info["features"]["action"]["names"][0] = "right_arm_j0"
    with pytest.raises(ValueError):
        viewer().resolve_channels(info)


def test_keyboard_pause_seek_step_and_episode_navigation_follow_displayed_frame():
    controls = viewer().ReplayControls([0, 5], episode_index=0, rate=1)
    controls.position = 2
    controls.command("p", length=6)
    controls.advance(6)
    assert (controls.position, controls.paused) == (2, True)
    controls.command(".", length=6)
    assert controls.position == 3 and controls.paused
    controls.command(",", length=6)
    assert controls.position == 2 and controls.paused
    controls.command("seek 5", length=6)
    assert controls.position == 5 and controls.paused
    controls.command("p", length=6)
    controls.advance(6)
    assert controls.position == 5 and controls.paused  # end holds last frame
    controls.command("n", length=6)
    assert (
        controls.episode_index == 5 and controls.position == 0 and not controls.paused
    )
    controls.command("g 0", length=6)
    controls.command("rate 0.5", length=6)
    assert (
        controls.episode_index == 0 and controls.position == 0 and controls.rate == 0.5
    )
    controls.command("s", length=6)
    assert controls.stopped
    controls.command("p", length=6)
    assert not controls.stopped and controls.position == 0
    for bad in ("seek -1", "seek 6", "rate nan", "rate 0", "g 100", "i 2"):
        with pytest.raises(ValueError):
            controls.command(bad, length=6)


@pytest.mark.parametrize("dim", [16, 20])
@pytest.mark.parametrize("n", [1, 3])
def test_headless_renderer_is_read_only_and_moves_cursor(tmp_path, dim, n):
    make_dataset(tmp_path, dim=dim, n=n)
    dataset = ReplayDataset(tmp_path)
    episode = dataset.load_episode(0)
    module = viewer()
    curves = module.CurvePanel(episode, module.resolve_channels(dataset.info))
    controls = module.ReplayControls(dataset.episodes, episode_index=0, rate=1)
    with EpisodeMedia(dataset, episode) as media:
        frames = media.read(0)
        copies = {k: v.copy() for k, v in frames.items()}
        first = module.compose_canvas(frames, dataset, episode, controls, curves)
        assert first.shape == (840, 1920, 3) and first.dtype == np.uint8
        for key in copies:
            np.testing.assert_array_equal(frames[key], copies[key])
        initial_curve = curves.render(0)
        changed = curves.render(n - 1)
        np.testing.assert_array_equal(curves.render(0), initial_curve)
        if n > 1:
            assert not np.array_equal(initial_curve, changed)


def test_cli_headless_needs_no_display_network_or_rerun(tmp_path):
    make_dataset(tmp_path)
    repo = Path(__file__).resolve().parents[2]
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1"}
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    result = subprocess.run(
        [
            sys.executable,
            str(repo / "myscripts/lerobots_tools/replay_r1pro_lerobot_keyboard.py"),
            "--root",
            str(tmp_path),
            "--headless",
            "--max-frames",
            "2",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report["frames_rendered"] == 2
    assert report["curve_channels"] == [
        "left_gripper",
        "right_gripper",
        "left_arm_joint0",
        "right_arm_joint0",
    ]
    assert report["canvas_shape"] == [840, 1920, 3]
