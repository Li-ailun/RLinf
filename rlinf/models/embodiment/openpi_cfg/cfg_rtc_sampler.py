# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Classifier-free guidance sampling with OpenPI-compatible RTC guidance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

RTC_SCHEDULE_LINEAR = 0
RTC_SCHEDULE_EXP = 1
RTC_SCHEDULE_ONES = 2
RTC_SCHEDULE_ZEROS = 3


@dataclass(frozen=True)
class CfgRtcRequest:
    """RTC prefix already transformed into normalized OpenPI model space."""

    prev_chunk: torch.Tensor | None = None
    prefix_length: int = 0
    inference_delay: int = 0
    execution_horizon: int = 10
    max_guidance_weight: float = 10.0
    prefix_attention_schedule: int = RTC_SCHEDULE_EXP

    @property
    def enabled(self) -> bool:
        """Whether this request contains an editable RTC overlap."""
        return (
            self.prev_chunk is not None
            and self.prefix_length > 0
            and self.execution_horizon > 0
        )


def build_rtc_prefix_weights(
    start: int,
    end: int,
    total: int,
    schedule: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Port OpenPI's LeRobot RTC soft-prefix weighting schedules to PyTorch."""
    if total <= 0:
        raise ValueError(f"total must be positive, got {total}")
    if schedule not in {
        RTC_SCHEDULE_LINEAR,
        RTC_SCHEDULE_EXP,
        RTC_SCHEDULE_ONES,
        RTC_SCHEDULE_ZEROS,
    }:
        raise ValueError(f"Unsupported RTC prefix schedule: {schedule}")

    end = max(0, min(int(end), total))
    start = max(0, min(int(start), end))
    indices = torch.arange(total, device=device, dtype=dtype)
    denominator = max(end - start + 1, 1)
    linear = torch.clamp((start - 1 - indices) / denominator + 1, 0, 1)
    exponential = linear * torch.expm1(linear) / (torch.e - 1)
    ones = torch.ones(total, device=device, dtype=dtype)
    zeros = (indices < start).to(dtype=dtype)

    weights = {
        RTC_SCHEDULE_LINEAR: linear,
        RTC_SCHEDULE_EXP: exponential,
        RTC_SCHEDULE_ONES: ones,
        RTC_SCHEDULE_ZEROS: zeros,
    }[schedule]
    return torch.where(indices >= end, torch.zeros_like(weights), weights)


def rtc_guidance_weight(
    time: torch.Tensor,
    max_guidance_weight: float,
) -> torch.Tensor:
    """Return the official OpenPI/LeRobot RTC guidance schedule for time 1→0."""
    max_weight = torch.as_tensor(
        max_guidance_weight,
        device=time.device,
        dtype=time.dtype,
    )
    tau = 1.0 - time
    squared_one_minus_tau = torch.square(1.0 - tau)
    tiny = torch.finfo(time.dtype).eps
    inv_r2 = (squared_one_minus_tau + torch.square(tau)) / torch.clamp(
        squared_one_minus_tau,
        min=tiny,
    )
    coefficient = (1.0 - tau) / torch.clamp(tau, min=tiny)
    weight = coefficient * inv_r2
    return torch.nan_to_num(
        weight,
        nan=0.0,
        posinf=float(max_guidance_weight),
        neginf=0.0,
    ).clamp(min=0.0, max=max_weight)


def apply_rtc_velocity_guidance(
    base_velocity_fn: Callable[[torch.Tensor], torch.Tensor],
    x_t: torch.Tensor,
    time: torch.Tensor,
    request: CfgRtcRequest,
) -> torch.Tensor:
    """Apply OpenPI's VJP RTC correction to an arbitrary denoiser velocity."""
    if not request.enabled:
        return base_velocity_fn(x_t)

    assert request.prev_chunk is not None
    prefix_length = min(int(request.prefix_length), x_t.shape[1])
    execution_horizon = min(int(request.execution_horizon), prefix_length)
    inference_delay = min(int(request.inference_delay), execution_horizon)
    if execution_horizon <= 0:
        return base_velocity_fn(x_t)

    weights = build_rtc_prefix_weights(
        inference_delay,
        execution_horizon,
        x_t.shape[1],
        request.prefix_attention_schedule,
        device=x_t.device,
        dtype=x_t.dtype,
    )
    target = request.prev_chunk.to(device=x_t.device, dtype=x_t.dtype)
    if target.ndim == 2:
        target = target.unsqueeze(0)
    if target.shape != x_t.shape:
        raise ValueError(
            "RTC model-space prefix must match the sampled action tensor: "
            f"expected {tuple(x_t.shape)}, got {tuple(target.shape)}"
        )

    with torch.enable_grad():
        differentiable_x = x_t.detach().requires_grad_(True)
        base_velocity = base_velocity_fn(differentiable_x)
        x1_estimate = differentiable_x - time * base_velocity
        error = (target - x1_estimate) * weights[None, :, None]
        correction = torch.autograd.grad(
            outputs=x1_estimate,
            inputs=differentiable_x,
            grad_outputs=error,
            retain_graph=False,
            create_graph=False,
        )[0]
        guidance_weight = rtc_guidance_weight(
            time,
            request.max_guidance_weight,
        )
        guided_velocity = base_velocity - guidance_weight * correction
    return guided_velocity.detach()


def sample_actions_cfg_rtc(
    model,
    observation,
    request: CfgRtcRequest,
    noise: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Sample CFG actions and apply official RTC guidance after CFG mixing."""
    if not request.enabled:
        return model.sample_actions(observation, noise=noise)

    guidance_type = model.config.guidance_type
    if model.config.positive_only_conditional and guidance_type == "negative":
        raise ValueError(
            "guidance_type='negative' is incompatible with "
            "positive_only_conditional training."
        )

    batch_size = observation.state.shape[0]
    device = observation.state.device
    num_steps = int(model.config.num_steps)
    if noise is None:
        shape = (
            batch_size,
            model.config.action_horizon,
            model.config.action_dim,
        )
        noise = model.sample_noise(shape, device)

    (
        images,
        image_masks,
        language_tokens,
        language_masks,
        positive_tokens,
        positive_masks,
        negative_tokens,
        negative_masks,
        state,
    ) = model._preprocess_observation(observation, train=False)

    def build_prefix(tokens, masks):
        from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

        prefix_embeddings, prefix_padding, prefix_attention = model.embed_prefix(
            images,
            image_masks,
            tokens,
            masks,
        )
        attention_2d = model._prepare_attention_masks_4d(
            make_att_2d_masks(prefix_padding, prefix_attention)
        )
        position_ids = torch.cumsum(prefix_padding, dim=1) - 1
        _, cache = model.paligemma_with_expert.forward(
            attention_mask=attention_2d,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embeddings, None],
            use_cache=True,
        )
        return prefix_padding, cache

    scale = float(model.config.cfgrl_guidance_scale)

    if guidance_type == "positive":
        cond_tokens, cond_masks = positive_tokens, positive_masks
    elif guidance_type == "negative":
        cond_tokens, cond_masks = negative_tokens, negative_masks
    elif guidance_type == "no_guide":
        cond_tokens = cond_masks = None
    else:
        raise ValueError(f"Unknown guidance_type: {guidance_type}")

    skip_uncond_prefix = cond_tokens is not None and scale == 1.0

    if skip_uncond_prefix:
        # For guided inference with CFG scale=1, the unconditional
        # velocity has zero coefficient, so its prefix/cache is unused.
        uncond_padding = uncond_cache = None
    else:
        uncond_padding, uncond_cache = build_prefix(
            language_tokens,
            language_masks,
        )

    if cond_tokens is not None:
        cond_padding, cond_cache = build_prefix(cond_tokens, cond_masks)
    else:
        cond_padding = cond_cache = None

    dt = torch.tensor(-1.0 / num_steps, dtype=torch.float32, device=device)
    x_t = noise
    time = torch.tensor(1.0, dtype=torch.float32, device=device)
    while time >= -dt / 2:
        expanded_time = time.expand(batch_size)

        def cfg_velocity(input_x: torch.Tensor) -> torch.Tensor:
            if cond_padding is None:
                return model.denoise_step(
                    state,
                    uncond_padding,
                    uncond_cache,
                    input_x,
                    expanded_time,
                )

            if scale == 1.0:
                # With CFG scale=1, the unconditional velocity has zero
                # coefficient. Avoid the redundant denoiser forward.
                return model.denoise_step(
                    state,
                    cond_padding,
                    cond_cache,
                    input_x,
                    expanded_time,
                )

            unconditional = model.denoise_step(
                state,
                uncond_padding,
                uncond_cache,
                input_x,
                expanded_time,
            )
            conditional = model.denoise_step(
                state,
                cond_padding,
                cond_cache,
                input_x,
                expanded_time,
            )
            return (1.0 - scale) * unconditional + scale * conditional

        velocity = apply_rtc_velocity_guidance(
            cfg_velocity,
            x_t,
            time,
            request,
        )
        x_t = x_t + dt * velocity
        time = time + dt

    return {"actions": x_t}
