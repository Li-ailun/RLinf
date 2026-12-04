# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""R1 Pro wire/training layouts, independent of Torch and the ROS runtime.

The raw robot layout is right arm/gripper, left arm/gripper, then four torso
coordinates. Native16 is left arm/gripper followed by right arm/gripper.
Torso feedback added to native16 below is audit-only, never a command.
"""

from collections.abc import Mapping

import numpy as np

LAYOUT_16D = "r1pro_16d_left_first"
LAYOUT_20D = "r1pro_20d_right_first"


def canonical_layout(layout: str) -> str:
    aliases = {
        "16d": LAYOUT_16D,
        "20d": LAYOUT_20D,
        LAYOUT_16D: LAYOUT_16D,
        LAYOUT_20D: LAYOUT_20D,
    }
    if not isinstance(layout, str) or layout not in aliases:
        raise ValueError(f"Unknown R1 Pro layout: {layout!r}")
    return aliases[layout]


def physical_dim(layout: str) -> int:
    return 16 if canonical_layout(layout) == LAYOUT_16D else 20


def _finite_array(values, width: int, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim < 1 or array.shape[-1] != width:
        raise ValueError(f"{name} must have last dimension {width}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def robot20_to_policy(values, layout: str) -> np.ndarray:
    selected = canonical_layout(layout)
    array = _finite_array(values, 20, "robot20")
    if selected == LAYOUT_20D:
        return array.copy()
    return np.concatenate((array[..., 8:16], array[..., :8]), axis=-1)


def policy_to_robot20(values, layout: str, torso_feedback=None) -> np.ndarray:
    selected = canonical_layout(layout)
    array = _finite_array(values, physical_dim(selected), "policy action")
    if selected == LAYOUT_20D:
        return array.copy()
    if torso_feedback is None:
        raise ValueError(
            "Native16 requires explicit torso feedback for audit-only robot20"
        )
    torso = _finite_array(torso_feedback, 4, "torso feedback")
    try:
        torso = np.broadcast_to(torso, (*array.shape[:-1], 4))
    except ValueError as error:
        raise ValueError(
            "Torso feedback cannot broadcast to policy action shape"
        ) from error
    return np.concatenate((array[..., 8:16], array[..., :8], torso), axis=-1)


def validate_policy_metadata(metadata, layout: str) -> None:
    """Fail closed before starting a collector against an incompatible server."""
    selected = canonical_layout(layout)
    if not isinstance(metadata, Mapping):
        raise ValueError("Policy metadata must be a mapping")
    expected = {
        "physical_action_dim": physical_dim(selected),
        "model_action_dim": 32,
        "action_horizon": 50,
        "model_type": "openpi_rlinf" if selected == LAYOUT_16D else "cfg_model",
    }
    for key, value in expected.items():
        actual = metadata.get(key)
        if actual != value or isinstance(actual, bool):
            raise ValueError(
                f"Policy metadata {key}: expected {value!r}, got {actual!r}"
            )
    if selected == LAYOUT_16D:
        if metadata.get("action_layout") != LAYOUT_16D:
            raise ValueError(f"Native16 metadata action_layout must be {LAYOUT_16D!r}")
        if metadata.get("dtype") != "float32":
            raise ValueError("Native16 metadata dtype must be float32")
    elif "action_layout" in metadata and metadata["action_layout"] != LAYOUT_20D:
        raise ValueError(f"Legacy20 metadata action_layout must be {LAYOUT_20D!r}")
