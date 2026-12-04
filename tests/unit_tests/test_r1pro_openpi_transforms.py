# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Tests for the real R1 Pro OpenPI data contract."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("openpi")
from openpi import transforms

_POLICY_PATH = (
    Path(__file__).resolve().parents[2]
    / "rlinf/models/embodiment/openpi/policies/r1pro_policy.py"
)
_SPEC = importlib.util.spec_from_file_location("r1pro_policy_under_test", _POLICY_PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
R1ProInputs = _MODULE.R1ProInputs
R1ProOutputs = _MODULE.R1ProOutputs


def test_r1pro_inputs_preserve_20d_order_and_map_three_cameras():
    """The transform must preserve physical order and expose OpenPI image keys."""
    state = np.arange(20, dtype=np.float32)
    actions = np.arange(50 * 20, dtype=np.float32).reshape(50, 20)
    sample = {
        "images": {
            "cam_high": np.zeros((360, 640, 3), dtype=np.uint8),
            "cam_left_wrist": np.zeros((3, 480, 640), dtype=np.float32),
            "cam_right_wrist": np.zeros((480, 640, 3), dtype=np.uint8),
        },
        "state": state,
        "actions": actions,
        "prompt": "hang the wire stripper on the wall hook",
    }

    transformed = R1ProInputs()(sample)

    assert tuple(transformed["image"]) == (
        "base_0_rgb",
        "left_wrist_0_rgb",
        "right_wrist_0_rgb",
    )
    assert all(transformed["image_mask"].values())
    np.testing.assert_array_equal(transformed["state"], state)
    np.testing.assert_array_equal(transformed["actions"], actions)
    assert transformed["actions"].shape == (50, 20)


def test_r1pro_outputs_trim_padded_openpi_actions():
    """Only the physical first 20 dimensions may reach the robot."""
    actions = np.arange(50 * 32, dtype=np.float32).reshape(50, 32)

    transformed = R1ProOutputs()({"actions": actions})

    np.testing.assert_array_equal(transformed["actions"], actions[:, :20])


def test_r1pro_actions_use_mixed_delta_mask_and_pad_to_model_dimension():
    """Arm/torso actions become deltas while grippers stay absolute."""
    state = np.arange(20, dtype=np.float32)
    actions = np.broadcast_to(state + 2, (50, 20)).copy()
    sample = {
        "images": {"cam_high": np.zeros((8, 8, 3), dtype=np.uint8)},
        "state": state,
        "actions": actions,
    }
    physical = R1ProInputs()(sample)
    mask = transforms.make_bool_mask(7, -1, 7, -1, 4)

    transformed = transforms.DeltaActions(mask)(physical)
    transformed = transforms.PadStatesAndActions(32)(transformed)

    assert transformed["state"].shape == (32,)
    assert transformed["actions"].shape == (50, 32)
    np.testing.assert_allclose(transformed["actions"][:, np.flatnonzero(mask)], 2.0)
    np.testing.assert_array_equal(
        transformed["actions"][:, [7, 15]], actions[:, [7, 15]]
    )


def test_r1pro_16d_config_matches_original_jax_training_contract():
    """The 16D registry must preserve left/right order and mixed delta actions."""
    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config

    config = get_openpi_config("pi05_r1pro_16d_delta")
    data_config = config.data.create(config.assets_dirs, config.model)
    state = np.arange(16, dtype=np.float32)
    actions = np.broadcast_to(state + 3, (50, 16)).copy()
    sample = {
        "images": {"cam_high": np.zeros((8, 8, 3), dtype=np.uint8)},
        "state": state,
        "actions": actions,
        "prompt": "stack the plates and cups",
    }

    transformed = sample
    for transform in data_config.data_transforms.inputs:
        transformed = transform(transformed)

    arm_indices = [*range(7), *range(8, 15)]
    assert config.model.action_horizon == 50
    assert config.model.dtype == "float32"
    assert data_config.asset_id == "lixiang/stack_plates_and_cups_16d"
    assert transformed["state"].shape == (16,)
    assert transformed["actions"].shape == (50, 16)
    np.testing.assert_allclose(transformed["actions"][:, arm_indices], 3.0)
    np.testing.assert_array_equal(
        transformed["actions"][:, [7, 15]], actions[:, [7, 15]]
    )
