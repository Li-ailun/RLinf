"""Boundary contracts between legacy robot20 and left-first model16."""

# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

import importlib

import numpy as np
import pytest


def _layout():
    return importlib.import_module("rlinf.utils.r1pro_layout")


def test_robot20_to16_reorders_both_arms_and_never_mutates_input():
    layout = _layout()
    robot = np.arange(40, dtype=np.float32).reshape(2, 20)
    actual = layout.robot20_to_policy(robot, "16d")
    np.testing.assert_array_equal(
        actual[0], [8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7]
    )
    actual[0, 0] = -100
    assert robot[0, 8] == 8
    assert actual.shape == (2, 16)


def test_model16_expands_with_explicit_audit_feedback_not_zero_waist():
    layout = _layout()
    actions = np.arange(16, dtype=np.float32)[None]
    expanded = layout.policy_to_robot20(actions, "16d", [40, 41, 42, 43])
    np.testing.assert_array_equal(
        expanded[0],
        [8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 40, 41, 42, 43],
    )
    with pytest.raises(ValueError):
        layout.policy_to_robot20(actions, "16d")


def test_legacy20_is_an_independent_copy():
    layout = _layout()
    actions = np.arange(20, dtype=np.float32)
    for result in (
        layout.robot20_to_policy(actions, "20d"),
        layout.policy_to_robot20(actions, "20d"),
    ):
        np.testing.assert_array_equal(result, actions)
        assert not np.shares_memory(result, actions)


@pytest.mark.parametrize(
    "value", [np.zeros(19), np.zeros((2, 16)), np.full(20, np.nan)]
)
def test_robot_projection_rejects_wrong_shape_or_nonfinite(value):
    with pytest.raises(ValueError):
        _layout().robot20_to_policy(value, "16d")


def test_metadata_allows_known_legacy_but_requires_exact_native_contract():
    layout = _layout()
    legacy = {
        "model_type": "cfg_model",
        "physical_action_dim": 20,
        "model_action_dim": 32,
        "action_horizon": 50,
    }
    layout.validate_policy_metadata(legacy, "20d")
    with pytest.raises(ValueError):
        layout.validate_policy_metadata(legacy, "16d")
    native = {
        **legacy,
        "model_type": "openpi_rlinf",
        "physical_action_dim": 16,
        "action_layout": "r1pro_16d_left_first",
        "dtype": "float32",
    }
    layout.validate_policy_metadata(native, "16d")
    for key, bad in (
        ("action_layout", "r1pro_20d_right_first"),
        ("dtype", "bfloat16"),
        ("action_horizon", 20),
        ("model_action_dim", 16),
    ):
        with pytest.raises(ValueError):
            layout.validate_policy_metadata({**native, key: bad}, "16d")
    for key in native:
        with pytest.raises(ValueError):
            layout.validate_policy_metadata(
                {k: v for k, v in native.items() if k != key}, "16d"
            )


def test_layout_aliases_are_explicit_and_unknown_layout_is_rejected():
    layout = _layout()
    assert layout.canonical_layout("16d") == "r1pro_16d_left_first"
    assert layout.physical_dim("r1pro_20d_right_first") == 20
    with pytest.raises(ValueError):
        layout.canonical_layout("auto")


def test_torso_feedback_requires_finite_broadcastable_four_vector():
    layout = _layout()
    for invalid in ([1, 2, 3], [1, 2, 3, np.inf], np.zeros((3, 4))):
        with pytest.raises(ValueError):
            layout.policy_to_robot20(np.zeros((2, 16)), "16d", invalid)
