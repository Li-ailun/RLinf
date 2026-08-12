# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Contract tests for the R1 Pro CFG WebSocket policy adapter."""

from types import SimpleNamespace

import numpy as np

from rlinf.models.embodiment.openpi_cfg.r1pro_policy_adapter import R1ProCfgPolicy


class _FakeModel:
    def __init__(self) -> None:
        self.config = SimpleNamespace(cfgrl_guidance_scale=1.0)

    def to(self, device):
        return self

    def eval(self):
        return self

    def requires_grad_(self, enabled):
        return self

    def _input_transform(self, sample):
        result = dict(sample)
        if "actions" in sample:
            actions = np.asarray(sample["actions"], dtype=np.float32)
            result["actions"] = np.pad(actions, ((0, 0), (0, 12)))
        return result


def _observation() -> dict:
    return {
        "images": {
            "cam_high": np.zeros((8, 8, 3), dtype=np.uint8),
            "cam_left_wrist": np.zeros((8, 8, 3), dtype=np.uint8),
            "cam_right_wrist": np.zeros((8, 8, 3), dtype=np.uint8),
        },
        "state": np.zeros(20, dtype=np.float32),
        "prompt": "hang the wire stripper",
    }


def test_rtc_prefix_is_padded_to_openpi_model_contract():
    """Physical leftovers must cross the sampler boundary as [1, 50, 32]."""
    policy = R1ProCfgPolicy(_FakeModel(), device="cpu")
    sample, _ = policy._validate_and_split_observation(_observation())  # noqa: SLF001
    request = policy._build_rtc_request(  # noqa: SLF001
        sample,
        {
            "enabled": True,
            "prev_chunk_left_over": np.ones((44, 20), dtype=np.float32),
            "prev_chunk_left_over_length": 44,
            "inference_delay": 4,
            "execution_horizon": 10,
            "max_guidance_weight": 10.0,
            "prefix_attention_schedule": 1,
        },
    )

    assert request.enabled
    assert request.prev_chunk.shape == (1, 50, 32)
    assert request.prefix_length == 44
    assert request.inference_delay == 4
    assert request.execution_horizon == 10


def test_policy_adapter_rejects_missing_r1pro_camera():
    """Inference must fail before the model sees an incomplete observation."""
    policy = R1ProCfgPolicy(_FakeModel(), device="cpu")
    observation = _observation()
    observation["images"].pop("cam_right_wrist")

    try:
        policy._validate_and_split_observation(observation)  # noqa: SLF001
    except ValueError as error:
        assert "requires exactly" in str(error)
    else:
        raise AssertionError("Missing wrist camera was accepted")
