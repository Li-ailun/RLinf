# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

import importlib.util
from pathlib import Path

import numpy as np
from openpi import transforms as openpi_transforms

from rlinf.models.embodiment.openpi.policies.r1pro_policy import R1ProInputs


def _load_compute_advantages_module():
    repo = Path(__file__).resolve().parents[2]
    path = (
        repo
        / "examples/offline_rl/advantage_labeling/recap/process"
        / "compute_advantages.py"
    )

    spec = importlib.util.spec_from_file_location(
        "recap_compute_advantages_test_module",
        path,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_r1pro_build_obs_to_openpi_transform():
    mod = _load_compute_advantages_module()

    sample = {
        "observation.images.cam_high": np.zeros((32, 32, 3), dtype=np.uint8),
        "observation.images.cam_left_wrist": np.ones((32, 32, 3), dtype=np.uint8),
        "observation.images.cam_right_wrist": np.full((32, 32, 3), 2, dtype=np.uint8),
        "observation.state": np.arange(20, dtype=np.float32),
        "task": "hang_wire_stripper_on_wall_hook",
    }

    obs = mod.build_obs(
        sample=sample,
        robot_type="r1pro",
        tasks={},
    )

    assert set(obs["images"].keys()) == {
        "cam_high",
        "cam_left_wrist",
        "cam_right_wrist",
    }
    assert obs["state"].shape == (20,)
    assert obs["prompt"] == "hang_wire_stripper_on_wall_hook"

    transformed = R1ProInputs()(obs)

    assert transformed["state"].shape == (20,)
    assert set(transformed["image"].keys()) == {
        "base_0_rgb",
        "left_wrist_0_rgb",
        "right_wrist_0_rgb",
    }

    padded = openpi_transforms.PadStatesAndActions(32)(transformed)

    assert padded["state"].shape == (32,)
    np.testing.assert_allclose(
        padded["state"][:20],
        np.arange(20, dtype=np.float32),
    )
    np.testing.assert_allclose(
        padded["state"][20:],
        np.zeros(12, dtype=np.float32),
    )
