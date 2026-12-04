# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""RTC-guided Euler sampling for the native OpenPI Pi0 model."""

from __future__ import annotations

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


@torch.no_grad()
def sample_actions_native_rtc(
    model: Pi0,
    observation: Observation,
    request: CfgRtcRequest,
    *,
    num_steps: int,
    noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample native actions, building one prefix cache for guided denoising."""
    if not request.enabled:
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
            return model.velocity_from_suffix(suffix)

        # The shared helper temporarily enables gradients only for the VJP
        # with respect to x_t. Prefix construction and integration stay no-grad.
        x_t = x_t + dt * apply_rtc_velocity_guidance(
            velocity, x_t, scalar_time, request
        )
        t += dt
    return x_t
