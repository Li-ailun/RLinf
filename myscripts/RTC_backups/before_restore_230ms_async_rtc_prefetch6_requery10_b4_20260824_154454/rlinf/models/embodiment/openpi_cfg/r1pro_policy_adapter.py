# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""WebSocket policy adapter for R1 Pro CFG checkpoints."""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
import torch
from torch.utils._pytree import tree_map

from rlinf.models.embodiment.openpi_cfg.cfg_rtc_sampler import (
    CfgRtcRequest,
    sample_actions_cfg_rtc,
)
from rlinf.models.embodiment.openpi_cfg.openpi_cfg_action_model import Observation

_PHYSICAL_ACTION_DIM = 20
_MODEL_ACTION_DIM = 32
_ACTION_HORIZON = 50
_CAMERA_NAMES = (
    "cam_high",
    "cam_left_wrist",
    "cam_right_wrist",
)


class R1ProCfgPolicy:
    """Expose an RLinf CFG model through OpenPI's policy inference contract."""

    def __init__(self, model, *, device: str = "cuda:0") -> None:
        self._model = model.to(device)
        self._model.eval()
        self._model.requires_grad_(False)
        self._device = torch.device(device)
        self._metadata = {
            "robot": "r1pro",
            "model_type": "cfg_model",
            "action_horizon": _ACTION_HORIZON,
            "physical_action_dim": _PHYSICAL_ACTION_DIM,
            "model_action_dim": _MODEL_ACTION_DIM,
            "num_images": len(_CAMERA_NAMES),
        }

    @property
    def metadata(self) -> dict[str, Any]:
        """Return the metadata sent when a WebSocket client connects."""
        return dict(self._metadata)

    def infer(self, observation: dict, *, noise: np.ndarray | None = None) -> dict:
        """Infer a full physical ``[50, 20]`` action chunk."""
        sample, rtc_payload = self._validate_and_split_observation(observation)
        transformed = self._transform_sample(sample)
        model_observation = Observation.from_dict(
            tree_map(self._to_batched_device_tensor, transformed)
        )
        rtc_request = self._build_rtc_request(sample, rtc_payload)
        noise_tensor = None
        if noise is not None:
            noise_array = np.asarray(noise, dtype=np.float32)
            expected = (_ACTION_HORIZON, _MODEL_ACTION_DIM)
            if noise_array.shape != expected:
                raise ValueError(
                    f"noise must have shape {expected}, got {noise_array.shape}"
                )
            noise_tensor = torch.from_numpy(noise_array.copy()).unsqueeze(0)
            noise_tensor = noise_tensor.to(self._device)

        started = time.monotonic()
        outputs = sample_actions_cfg_rtc(
            self._model,
            model_observation,
            rtc_request,
            noise=noise_tensor,
        )
        inference_ms = (time.monotonic() - started) * 1000.0
        physical_actions = self._model.output_transform(
            {
                "actions": outputs["actions"],
                "state": model_observation.state,
            }
        )["actions"]
        actions = np.asarray(physical_actions[0], dtype=np.float32)
        expected_shape = (_ACTION_HORIZON, _PHYSICAL_ACTION_DIM)
        if actions.shape != expected_shape:
            raise RuntimeError(
                "R1 Pro policy output contract violation: "
                f"expected {expected_shape}, got {actions.shape}"
            )
        if not np.all(np.isfinite(actions)):
            raise RuntimeError("R1 Pro policy produced NaN or Inf actions")

        return {
            "actions": actions,
            "policy_timing": {
                "infer_ms": inference_ms,
                "rtc_enabled": rtc_request.enabled,
                "rtc_prefix_len": int(rtc_request.prefix_length),
                "rtc_inference_delay": int(rtc_request.inference_delay),
                "rtc_execution_horizon": int(rtc_request.execution_horizon),
                "cfgrl_guidance_scale": float(self._model.config.cfgrl_guidance_scale),
            },
        }

    def _validate_and_split_observation(
        self,
        observation: dict,
    ) -> tuple[dict, dict | None]:
        if not isinstance(observation, dict):
            raise TypeError("observation must be a dictionary")
        images = observation.get("images")
        if not isinstance(images, dict):
            raise ValueError("observation.images must be a dictionary")
        if set(images) != set(_CAMERA_NAMES):
            raise ValueError(
                f"R1 Pro requires exactly {_CAMERA_NAMES}, got {tuple(images)}"
            )
        validated_images = {}
        for name in _CAMERA_NAMES:
            image = np.asarray(images[name])
            if image.ndim != 3:
                raise ValueError(f"{name} must be a 3D image, got {image.shape}")
            validated_images[name] = np.array(image, copy=True)

        state = np.asarray(observation.get("state"), dtype=np.float32).reshape(-1)
        if state.shape != (_PHYSICAL_ACTION_DIM,):
            raise ValueError(
                "R1 Pro state must have shape "
                f"({_PHYSICAL_ACTION_DIM},), got {state.shape}"
            )
        if not np.all(np.isfinite(state)):
            raise ValueError("R1 Pro state contains NaN or Inf")
        prompt = observation.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("A non-empty string prompt is required")

        sample = {
            "images": validated_images,
            "state": state.copy(),
            "prompt": prompt,
        }
        rtc = observation.get("rtc")
        if rtc is not None and not isinstance(rtc, dict):
            raise ValueError("observation.rtc must be a dictionary when provided")
        return sample, copy.deepcopy(rtc)

    def _transform_sample(self, sample: dict) -> dict:
        transformed = self._model._input_transform(copy.deepcopy(sample))  # noqa: SLF001
        required = {
            "image",
            "image_mask",
            "state",
            "tokenized_prompt",
            "tokenized_prompt_mask",
            "tokenized_positive_guidance_prompt",
            "tokenized_positive_guidance_prompt_mask",
            "tokenized_negative_guidance_prompt",
            "tokenized_negative_guidance_prompt_mask",
        }
        missing = required - set(transformed)
        if missing:
            raise RuntimeError(f"R1 Pro transform is missing keys: {sorted(missing)}")
        return transformed

    def _build_rtc_request(
        self,
        sample: dict,
        rtc: dict | None,
    ) -> CfgRtcRequest:
        if not rtc or not bool(rtc.get("enabled", False)):
            return CfgRtcRequest()
        previous = rtc.get("prev_chunk_left_over")
        if previous is None:
            return CfgRtcRequest()
        previous = np.asarray(previous, dtype=np.float32)
        if previous.ndim != 2 or previous.shape[1] != _PHYSICAL_ACTION_DIM:
            raise ValueError(
                "rtc.prev_chunk_left_over must have shape "
                f"[T, {_PHYSICAL_ACTION_DIM}], got {previous.shape}"
            )
        if not np.all(np.isfinite(previous)):
            raise ValueError("RTC previous action chunk contains NaN or Inf")

        prefix_length = min(
            int(rtc.get("prev_chunk_left_over_length", len(previous))),
            len(previous),
            _ACTION_HORIZON,
        )
        if prefix_length <= 0:
            return CfgRtcRequest()
        rtc_sample = copy.deepcopy(sample)
        rtc_sample["actions"] = previous[:prefix_length].copy()
        transformed = self._model._input_transform(rtc_sample)  # noqa: SLF001
        model_prefix = np.asarray(transformed["actions"], dtype=np.float32)
        padded = np.zeros(
            (_ACTION_HORIZON, _MODEL_ACTION_DIM),
            dtype=np.float32,
        )
        padded[:prefix_length] = model_prefix[:prefix_length, :_MODEL_ACTION_DIM]
        previous_tensor = torch.from_numpy(padded).unsqueeze(0).to(self._device)
        return CfgRtcRequest(
            prev_chunk=previous_tensor,
            prefix_length=prefix_length,
            inference_delay=max(0, int(rtc.get("inference_delay", 0))),
            execution_horizon=max(0, int(rtc.get("execution_horizon", 10))),
            max_guidance_weight=float(rtc.get("max_guidance_weight", 10.0)),
            prefix_attention_schedule=int(rtc.get("prefix_attention_schedule", 1)),
        )

    def _to_batched_device_tensor(self, value):
        array = np.asarray(value)
        tensor = torch.from_numpy(np.array(array, copy=True)).unsqueeze(0)
        return tensor.to(self._device)
