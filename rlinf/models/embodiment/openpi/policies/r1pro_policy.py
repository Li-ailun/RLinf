# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""OpenPI input and output transforms for the real Galaxea R1 Pro."""

import dataclasses
from collections.abc import Mapping
from typing import ClassVar

import numpy as np

from openpi import transforms


def validate_native_16d_norm_stats(
    norm_stats: Mapping[str, transforms.NormStats] | None,
    *,
    use_quantiles: bool,
    required_keys: tuple[str, ...] = (),
) -> None:
    """Validate provided 16D stats before OpenPI can skip or slice them."""
    if norm_stats is None:
        return
    missing = set(required_keys) - norm_stats.keys()
    if missing:
        raise ValueError(
            f"Native R1 Pro 16D norm stats are missing keys: {sorted(missing)}"
        )
    for key in ("state", "actions"):
        if key not in norm_stats:
            continue
        for field in ("mean", "std", "q01", "q99"):
            value = getattr(norm_stats[key], field)
            label = f"Native R1 Pro 16D norm stats for {key}.{field}"
            if value is None:
                if use_quantiles or field in ("mean", "std"):
                    raise ValueError(f"{label} are required")
                continue
            value = np.asarray(value)
            if value.shape != (16,):
                raise ValueError(f"{label} must have shape (16,), got {value.shape}")
            if value.dtype.kind not in "iuf" or not np.isfinite(value).all():
                raise ValueError(f"{label} must contain only finite numbers")


def _as_float32_vector(value: np.ndarray, dim: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32).reshape(-1)
    if array.shape != (dim,):
        raise ValueError(f"{name} must have shape ({dim},), got {array.shape}")
    return array


def _to_uint8_hwc_image(value, name: str) -> np.ndarray:
    if hasattr(value, "detach"):
        array = value.detach().cpu().numpy()
    else:
        array = np.asarray(value)

    if array.ndim != 3:
        raise ValueError(f"{name} image must be 3D, got shape {array.shape}")
    if array.shape[0] in (1, 3, 4) and array.shape[-1] not in (1, 3, 4):
        array = np.transpose(array, (1, 2, 0))
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    if array.shape[-1] == 4:
        array = array[..., :3]
    if array.shape[-1] != 3:
        raise ValueError(
            f"{name} image must have 3 channels after conversion, got {array.shape}"
        )
    if np.issubdtype(array.dtype, np.floating):
        if array.size and float(np.nanmax(array)) <= 1.5:
            array = array * 255.0
    return np.ascontiguousarray(np.clip(array, 0, 255).astype(np.uint8))


@dataclasses.dataclass(frozen=True)
class R1ProInputs(transforms.DataTransformFn):
    """Convert R1 Pro data to OpenPI keys without changing its physical order."""

    state_dim: int = 20
    action_dim: int = 20

    expected_cameras: ClassVar[tuple[str, ...]] = (
        "cam_high",
        "cam_low",
        "cam_left_wrist",
        "cam_right_wrist",
    )

    def __call__(self, data: dict) -> dict:
        input_images = data["images"]
        unexpected = set(input_images) - set(self.expected_cameras)
        if unexpected:
            raise ValueError(f"Unexpected R1 Pro camera keys: {sorted(unexpected)}")
        if "cam_high" not in input_images:
            raise ValueError("R1 Pro input must contain images['cam_high']")

        base_image = _to_uint8_hwc_image(input_images["cam_high"], "cam_high")
        images = {"base_0_rgb": base_image}
        image_masks = {"base_0_rgb": np.True_}
        for destination, source in (
            ("left_wrist_0_rgb", "cam_left_wrist"),
            ("right_wrist_0_rgb", "cam_right_wrist"),
        ):
            if source in input_images:
                images[destination] = _to_uint8_hwc_image(input_images[source], source)
                image_masks[destination] = np.True_
            else:
                images[destination] = np.zeros_like(base_image)
                image_masks[destination] = np.False_

        result = {
            "image": images,
            "image_mask": image_masks,
            "state": _as_float32_vector(data["state"], self.state_dim, "state"),
        }
        if "actions" in data:
            actions = np.asarray(data["actions"], dtype=np.float32)
            if actions.ndim != 2 or actions.shape[-1] != self.action_dim:
                raise ValueError(
                    f"actions must have shape [horizon, {self.action_dim}], "
                    f"got {actions.shape}"
                )
            result["actions"] = actions
        if "prompt" in data:
            result["prompt"] = data["prompt"]
        return result


@dataclasses.dataclass(frozen=True)
class R1ProOutputs(transforms.DataTransformFn):
    """Trim OpenPI's padded action output to the R1 Pro's physical 20D space."""

    action_dim: int = 20

    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"], dtype=np.float32)
        if actions.ndim != 2 or actions.shape[-1] < self.action_dim:
            raise ValueError(
                f"model actions must have shape [horizon, >= {self.action_dim}], "
                f"got {actions.shape}"
            )
        return {"actions": actions[:, : self.action_dim]}
