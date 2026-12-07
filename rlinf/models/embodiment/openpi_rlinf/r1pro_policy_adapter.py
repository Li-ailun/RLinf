# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""WebSocket policy adapter for the native left-first FP32 R1 Pro checkpoint."""

from __future__ import annotations

import time
from dataclasses import replace
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from rlinf.models.embodiment.openpi_cfg.cfg_rtc_sampler import (
    RTC_SCHEDULE_EXP,
    RTC_SCHEDULE_LINEAR,
    RTC_SCHEDULE_ONES,
    RTC_SCHEDULE_ZEROS,
    CfgRtcRequest,
)
from rlinf.models.embodiment.openpi_rlinf.cfg_action_model import (
    OpenPiPytorchCFGActionModel,
)
from rlinf.models.embodiment.openpi_rlinf.rtc_sampler import (
    sample_actions_native_guided,
    sample_actions_native_rtc,
)
from rlinf.utils.r1pro_layout import LAYOUT_16D

if TYPE_CHECKING:
    from rlinf.models.embodiment.openpi_rlinf.eval_action_model import (
        OpenPiPytorchEvalActionModel,
    )

_PHYSICAL_ACTION_DIM = 16
_MODEL_ACTION_DIM = 32
_ACTION_HORIZON = 50
_CAMERA_NAMES = ("cam_high", "cam_left_wrist", "cam_right_wrist")


class R1ProNativePolicy:
    """Adapt plain native or manifest-loaded native CFG models to R1 Pro wire I/O."""

    def __init__(
        self,
        model: OpenPiPytorchEvalActionModel,
        *,
        device: str | torch.device = "cuda:0",
        num_steps: int = 10,
    ) -> None:
        if num_steps <= 0:
            raise ValueError("num_steps must be positive")
        if (
            model.action_env_dim != _PHYSICAL_ACTION_DIM
            or model.model.action_dim != _MODEL_ACTION_DIM
            or model.model.action_horizon != _ACTION_HORIZON
            or model.action_chunk not in (None, _ACTION_HORIZON)
        ):
            raise ValueError(
                "Native R1 Pro requires physical16/model32 actions and horizon50"
            )
        if model.model.embed_dtype != torch.float32 or any(
            param.dtype != torch.float32 for param in model.parameters()
        ):
            raise ValueError(
                "Native R1 Pro requires float32 parameters and compute dtype"
            )

        self._model = model.to(device).eval().requires_grad_(False)
        self._device = torch.device(device)
        self._num_steps = num_steps
        self._cfg = isinstance(model, OpenPiPytorchCFGActionModel)
        self._guidance_scale = (
            model.guidance_scale
            if self._cfg and model.guidance_type == "positive"
            else 0.0
        )
        self._metadata = {
            "robot": "r1pro",
            "model_type": "openpi_rlinf",
            "action_layout": LAYOUT_16D,
            "physical_action_dim": _PHYSICAL_ACTION_DIM,
            "model_action_dim": _MODEL_ACTION_DIM,
            "action_horizon": _ACTION_HORIZON,
            "num_images": len(_CAMERA_NAMES),
            "dtype": "float32",
            "tf32": self._device.type == "cuda"
            and (
                torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32
            ),
            "compile_mode": "eager",
        }
        if self._cfg:
            self._metadata.update(
                backend="native16-cfg",
                guidance_type=model.guidance_type,
                cfgrl_guidance_scale=self._guidance_scale,
            )

    @property
    def metadata(self) -> dict[str, Any]:
        """Return the handshake contract for left-first absolute commands."""
        return dict(self._metadata)

    @torch.no_grad()
    def infer(self, observation: dict, *, noise: np.ndarray | None = None) -> dict:
        """Infer a finite float32 action chunk shaped ``[50, 16]``."""
        inputs = _batched_observation(observation)
        request, previous = _parse_rtc(observation.get("rtc"))
        if previous is not None:
            inputs["actions"] = previous[None]
        processed = self._model.input_transform(inputs)
        model_observation = self._model._observation_dict_to_device(processed)
        conditional = None
        if self._guidance_scale:
            # Tokenizer already saw normalized physical16 state. Reuse the
            # same processed camera/state tensors and swap the whole token pair.
            conditional = replace(
                model_observation,
                tokenized_prompt=processed["tokenized_positive_guidance_prompt"].to(
                    self._device
                ),
                tokenized_prompt_mask=processed[
                    "tokenized_positive_guidance_prompt_mask"
                ].to(self._device),
            )

        if previous is not None:
            # Delta, normalize and pad with the same observation transform;
            # leave temporal padding as zero in normalized model space.
            model_prefix = processed["actions"].to(dtype=torch.float32)
            if model_prefix.shape != (1, request.prefix_length, _MODEL_ACTION_DIM):
                raise RuntimeError(
                    "Native R1 Pro transform produced a wrong RTC prefix shape"
                )
            if not torch.isfinite(model_prefix).all():
                raise RuntimeError(
                    "Native R1 Pro transform produced a NaN or Inf RTC prefix"
                )
            padded = model_prefix.new_zeros((1, _ACTION_HORIZON, _MODEL_ACTION_DIM))
            padded[:, : request.prefix_length] = model_prefix
            request = replace(request, prev_chunk=padded.to(self._device))

        noise_tensor = None
        if noise is not None:
            noise_array = np.asarray(noise, dtype=np.float32)
            expected = (_ACTION_HORIZON, _MODEL_ACTION_DIM)
            if noise_array.shape != expected:
                raise ValueError(
                    f"noise must have shape {expected}, got {noise_array.shape}"
                )
            if not np.isfinite(noise_array).all():
                raise ValueError("noise contains NaN or Inf")
            noise_tensor = torch.from_numpy(noise_array.copy()[None]).to(self._device)

        started = time.monotonic()
        # Native Pi0 has decorated RoPE/GLU helpers even without wrapping any
        # components. Force eager here as well so their VJP is not compiled.
        with (
            torch.compiler.set_stance("force_eager"),
            torch.autocast(device_type=self._device.type, enabled=False),
        ):
            if self._cfg:
                model_actions = sample_actions_native_guided(
                    self._model.model,
                    model_observation,
                    request,
                    num_steps=self._num_steps,
                    noise=noise_tensor,
                    conditional_observation=conditional,
                    guidance_scale=self._guidance_scale,
                )
            else:
                model_actions = sample_actions_native_rtc(
                    self._model.model,
                    model_observation,
                    request,
                    num_steps=self._num_steps,
                    noise=noise_tensor,
                )
        if model_actions.shape != (1, _ACTION_HORIZON, _MODEL_ACTION_DIM):
            raise RuntimeError(
                f"Native R1 Pro model returned wrong shape {model_actions.shape}"
            )
        if model_actions.dtype != torch.float32:
            raise RuntimeError(
                f"Native R1 Pro model returned wrong dtype {model_actions.dtype}"
            )
        if not torch.isfinite(model_actions).all():
            raise RuntimeError("Native R1 Pro model produced NaN or Inf actions")
        # Reading the device-side finite check above also waits for the sample.
        inference_ms = (time.monotonic() - started) * 1000.0

        physical = self._model.output_transform(
            {"actions": model_actions, "state": model_observation.state}
        )["actions"]
        actions = physical[0].numpy().astype(np.float32, copy=False)
        expected = (_ACTION_HORIZON, _PHYSICAL_ACTION_DIM)
        if actions.shape != expected:
            raise RuntimeError(
                f"Native R1 Pro expected actions {expected}, got {actions.shape}"
            )
        if not np.isfinite(actions).all():
            raise RuntimeError("Native R1 Pro produced NaN or Inf physical actions")

        return {
            "actions": actions,
            "policy_timing": {
                "infer_ms": inference_ms,
                "rtc_enabled": request.enabled,
                "rtc_prefix_len": request.prefix_length,
                "rtc_inference_delay": request.inference_delay,
                "rtc_execution_horizon": request.execution_horizon,
                "cfgrl_guidance_scale": self._guidance_scale,
            },
        }


def _batched_observation(observation: dict) -> dict:
    if not isinstance(observation, dict):
        raise TypeError("observation must be a dictionary")
    images = observation.get("images")
    if not isinstance(images, dict) or set(images) != set(_CAMERA_NAMES):
        raise ValueError(f"R1 Pro requires exactly these cameras: {_CAMERA_NAMES}")
    validated_images = {}
    for name in _CAMERA_NAMES:
        image = np.asarray(images[name])
        if (
            image.ndim != 3
            or not image.size
            or not (image.shape[-1] in (1, 3, 4) or image.shape[0] in (1, 3, 4))
        ):
            raise ValueError(f"{name} must be an HWC or CHW image, got {image.shape}")
        if image.dtype.kind not in "fiu" or not np.isfinite(image).all():
            raise ValueError(f"{name} contains nonnumeric data, NaN or Inf")
        validated_images[name] = image[None]

    state = np.asarray(observation.get("state"), dtype=np.float32)
    if state.shape != (_PHYSICAL_ACTION_DIM,):
        raise ValueError(f"R1 Pro state must have shape (16,), got {state.shape}")
    if not np.isfinite(state).all():
        raise ValueError("R1 Pro state contains NaN or Inf")
    prompt = observation.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("A non-empty string prompt is required")
    return {"images": validated_images, "state": state[None], "prompt": [prompt]}


def _parse_rtc(payload: dict | None) -> tuple[CfgRtcRequest, np.ndarray | None]:
    if payload is None:
        return CfgRtcRequest(), None
    if not isinstance(payload, dict):
        raise ValueError("observation.rtc must be a dictionary when provided")
    enabled = payload.get("enabled", False)
    if not isinstance(enabled, (bool, np.bool_)):
        raise ValueError("rtc.enabled must be boolean")
    if not enabled:
        return CfgRtcRequest(), None

    def read_int(key: str, default: int) -> int:
        value = payload.get(key, default)
        if not isinstance(value, Integral) or isinstance(value, bool):
            raise ValueError(f"rtc.{key} must be an integer")
        return int(value)

    previous_wire = payload.get("prev_chunk_left_over")
    if previous_wire is None:
        if read_int("prev_chunk_left_over_length", 0) != 0:
            raise ValueError(
                "rtc.prev_chunk_left_over is missing but the declared prefix length is nonzero"
            )
        # The async client's initial query advertises RTC before it has a tail.
        return CfgRtcRequest(), None

    previous = np.asarray(previous_wire, dtype=np.float32)
    if previous.ndim != 2 or previous.shape[1] != _PHYSICAL_ACTION_DIM:
        raise ValueError(
            f"rtc.prev_chunk_left_over must have shape [T, 16], got {previous.shape}"
        )
    if not np.isfinite(previous).all():
        raise ValueError("RTC previous action chunk contains NaN or Inf")

    prefix_length = max(
        0,
        min(
            read_int("prev_chunk_left_over_length", len(previous)),
            len(previous),
            _ACTION_HORIZON,
        ),
    )
    execution_horizon = max(0, min(read_int("execution_horizon", 10), prefix_length))
    inference_delay = max(0, min(read_int("inference_delay", 0), execution_horizon))
    schedule = read_int("prefix_attention_schedule", RTC_SCHEDULE_EXP)
    if schedule not in (
        RTC_SCHEDULE_EXP,
        RTC_SCHEDULE_LINEAR,
        RTC_SCHEDULE_ONES,
        RTC_SCHEDULE_ZEROS,
    ):
        raise ValueError(f"Unsupported RTC prefix attention schedule: {schedule}")
    max_weight = payload.get("max_guidance_weight", 10.0)
    if (
        not isinstance(max_weight, Real)
        or not 0 <= max_weight <= np.finfo(np.float32).max
    ):
        raise ValueError(
            "rtc.max_guidance_weight must be finite and nonnegative in float32"
        )
    if execution_horizon == 0:
        return CfgRtcRequest(execution_horizon=0), None

    return (
        CfgRtcRequest(
            prefix_length=prefix_length,
            inference_delay=inference_delay,
            execution_horizon=execution_horizon,
            max_guidance_weight=float(max_weight),
            prefix_attention_schedule=schedule,
        ),
        previous[:prefix_length].copy(),
    )
