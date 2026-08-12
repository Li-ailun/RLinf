# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Unit tests for the R1 Pro CFG + RTC sampler primitives."""

import torch

from rlinf.models.embodiment.openpi_cfg.cfg_rtc_sampler import (
    RTC_SCHEDULE_EXP,
    RTC_SCHEDULE_LINEAR,
    RTC_SCHEDULE_ONES,
    RTC_SCHEDULE_ZEROS,
    CfgRtcRequest,
    apply_rtc_velocity_guidance,
    build_rtc_prefix_weights,
)


def _weights(start: int, end: int, schedule: int) -> torch.Tensor:
    return build_rtc_prefix_weights(
        start,
        end,
        8,
        schedule,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )


def test_rtc_prefix_schedules_match_openpi_boundaries():
    """All schedules must be zero after the execution horizon."""
    for schedule in (
        RTC_SCHEDULE_LINEAR,
        RTC_SCHEDULE_EXP,
        RTC_SCHEDULE_ONES,
        RTC_SCHEDULE_ZEROS,
    ):
        weights = _weights(2, 5, schedule)
        assert weights.shape == (8,)
        assert torch.all(weights[5:] == 0)
        assert torch.all((weights >= 0) & (weights <= 1))

    torch.testing.assert_close(
        _weights(2, 5, RTC_SCHEDULE_ONES),
        torch.tensor([1, 1, 1, 1, 1, 0, 0, 0], dtype=torch.float32),
    )
    torch.testing.assert_close(
        _weights(2, 5, RTC_SCHEDULE_ZEROS),
        torch.tensor([1, 1, 0, 0, 0, 0, 0, 0], dtype=torch.float32),
    )


def test_disabled_rtc_is_exact_base_velocity():
    """No prefix must preserve the original CFG velocity exactly."""
    x_t = torch.randn(1, 8, 3)
    expected = 2.0 * x_t + 1.0
    actual = apply_rtc_velocity_guidance(
        lambda value: 2.0 * value + 1.0,
        x_t,
        torch.tensor(0.5),
        CfgRtcRequest(),
    )
    torch.testing.assert_close(actual, expected)


def test_rtc_vjp_changes_only_weighted_prefix():
    """RTC correction must leave action steps after the overlap untouched."""
    x_t = torch.zeros(1, 8, 2)
    target = torch.ones_like(x_t)
    request = CfgRtcRequest(
        prev_chunk=target,
        prefix_length=8,
        inference_delay=2,
        execution_horizon=5,
        max_guidance_weight=10.0,
        prefix_attention_schedule=RTC_SCHEDULE_ONES,
    )
    guided = apply_rtc_velocity_guidance(
        lambda value: torch.zeros_like(value),
        x_t,
        torch.tensor(0.5),
        request,
    )

    assert torch.any(guided[:, :5] != 0)
    torch.testing.assert_close(guided[:, 5:], torch.zeros_like(guided[:, 5:]))
