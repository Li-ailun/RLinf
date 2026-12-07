# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""RTC-guided Euler sampling for the native OpenPI Pi0 model."""

from __future__ import annotations

import math
from numbers import Real
from typing import TYPE_CHECKING

import torch

from rlinf.models.embodiment.openpi_cfg.cfg_rtc_sampler import (
    CfgRtcRequest,
    apply_rtc_velocity_guidance,
)
from rlinf.models.embodiment.openpi_rlinf.pi0_model.model import (
    Observation,
    preprocess_observation,
)

if TYPE_CHECKING:
    from rlinf.models.embodiment.openpi_rlinf.pi0_model.pi0 import Pi0


def validate_guidance_scale(value: float) -> float:
    """Require a finite, nonnegative coefficient for positive-only CFG."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(
            f"guidance_scale must be finite and nonnegative, got {value!r}"
        )
    return float(value)


def sample_actions_native_rtc(
    model: Pi0,
    observation: Observation,
    request: CfgRtcRequest,
    *,
    num_steps: int,
    noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compatibility entry point for ordinary native RTC (task prompt only)."""
    return sample_actions_native_guided(
        model, observation, request, num_steps=num_steps, noise=noise
    )


@torch.no_grad()
def sample_actions_native_guided(
    model: Pi0,
    observation: Observation,
    request: CfgRtcRequest,
    *,
    num_steps: int,
    noise: torch.Tensor | None = None,
    conditional_observation: Observation | None = None,
    guidance_scale: float = 0.0,
) -> torch.Tensor:
    """Integrate task/positive velocity, applying RTC to the mixture's VJP."""
    scale = validate_guidance_scale(guidance_scale)
    if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps < 1:
        raise ValueError("num_steps must be a positive integer")
    if scale and conditional_observation is None:
        raise ValueError(
            "conditional_observation is required for nonzero guidance_scale"
        )
    if scale == 1:
        # Exactly the conditional sampler (including its original plain fast path).
        observation = conditional_observation
    if scale in (0, 1) and not request.enabled:
        return model.sample_actions(observation, num_steps=num_steps, noise=noise)

    observation = preprocess_observation(observation, train=False)
    batch_size = observation.state.shape[0]
    device = observation.state.device
    if noise is None:
        noise = torch.randn(
            batch_size,
            model.action_horizon,
            model.action_dim,
            device=device,
            dtype=torch.float32,
        )

    _, prefix_mask, kv_cache = model.build_prefix_cache(observation)
    mix = scale not in (0, 1)
    if mix:
        cond = preprocess_observation(conditional_observation, train=False)
        _, cond_mask, cond_cache = model.build_prefix_cache(cond)
    x_t = noise
    dt = -1.0 / num_steps
    t = 1.0
    for _ in range(num_steps):
        scalar_time = torch.tensor(t, device=device, dtype=torch.float32)
        timestep = scalar_time.expand(batch_size)

        def velocity(actions: torch.Tensor) -> torch.Tensor:
            suffix = model.run_suffix(
                observation, actions, timestep, kv_cache, prefix_mask
            )
            base_velocity = model.velocity_from_suffix(suffix)
            if not mix:
                return base_velocity
            cond_suffix = model.run_suffix(
                cond, actions, timestep, cond_cache, cond_mask
            )
            return (1 - scale) * base_velocity + scale * model.velocity_from_suffix(
                cond_suffix
            )

        # The shared helper temporarily enables gradients only for the VJP
        # with respect to x_t. Prefix construction and integration stay no-grad.
        x_t = x_t + dt * apply_rtc_velocity_guidance(
            velocity, x_t, scalar_time, request
        )
        t += dt
    return x_t
