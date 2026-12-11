# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from openpi import transforms as openpi_transforms
from rlinf.models.embodiment.openpi.policies.r1pro_policy import R1ProInputs


def _load_compute_advantages_module():
    repo = Path(__file__).resolve().parents[2]
    path = (
        repo
        / "examples/offline_rl/advantage_labeling/recap/process"
        / "compute_advantages.py"
    )

    spec = importlib.util.spec_from_file_location(
        "recap_compute_advantages_test_module",
        path,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_advantage_checkpoint_kwargs_preserve_precision(tmp_path, precision):
    mod = _load_compute_advantages_module()
    cfg = OmegaConf.create(
        {
            "advantage": {
                "value_checkpoint": str(tmp_path),
                "model": {"precision": precision},
            },
            "data": {"robot_type": "r1pro_16d", "model_type": "pi05"},
        }
    )
    kwargs = mod._parse_value_model_kwargs(cfg)
    assert kwargs["precision"] == precision
    del cfg.advantage.model.precision
    assert mod._parse_value_model_kwargs(cfg)["precision"] == "bf16"


@pytest.mark.parametrize("precision", ["fp32", None])
def test_value_checkpoint_loader_preserves_factory_precision(
    monkeypatch, tmp_path, precision
):
    from rlinf.models.embodiment.value_model import recap

    captured = {}

    class ModelBuildReached(Exception):
        pass

    def capture_factory_config(cfg):
        captured.update(OmegaConf.to_container(cfg, resolve=True))
        # Stop before allocating pretrained backbones or loading tokenizer assets.
        raise ModelBuildReached

    monkeypatch.setattr(recap, "get_model", capture_factory_config)
    kwargs = {} if precision is None else {"precision": precision}
    with pytest.raises(ModelBuildReached):
        recap.ValueCriticModel.from_checkpoint(tmp_path, device="cpu", **kwargs)
    assert captured["precision"] == ("bf16" if precision is None else precision)


@pytest.mark.parametrize(
    "precision,model_precision", [("fp32", "float32"), ("bf16", "bfloat16")]
)
def test_value_factory_fp32_disables_tf32_without_changing_bf16_defaults(
    monkeypatch, precision, model_precision
):
    from rlinf.models.embodiment.value_model import recap

    class ModelBuildReached(Exception):
        pass

    def capture_model_config(cfg):
        assert cfg.precision == model_precision
        raise ModelBuildReached

    monkeypatch.setattr(recap, "ValueCriticModel", capture_model_config)
    original_matmul = torch.get_float32_matmul_precision()
    original_cudnn = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("medium")
        torch.backends.cudnn.allow_tf32 = True
        with pytest.raises(ModelBuildReached):
            recap.get_model(OmegaConf.create({"precision": precision}))
        if precision == "fp32":
            assert torch.get_float32_matmul_precision() == "highest"
            assert torch.backends.cudnn.allow_tf32 is False
        else:
            assert torch.get_float32_matmul_precision() == "medium"
            assert torch.backends.cudnn.allow_tf32 is True
    finally:
        torch.set_float32_matmul_precision(original_matmul)
        torch.backends.cudnn.allow_tf32 = original_cudnn


def test_r1pro_build_obs_to_openpi_transform():
    mod = _load_compute_advantages_module()

    sample = {
        "observation.images.cam_high": np.zeros((32, 32, 3), dtype=np.uint8),
        "observation.images.cam_left_wrist": np.ones((32, 32, 3), dtype=np.uint8),
        "observation.images.cam_right_wrist": np.full((32, 32, 3), 2, dtype=np.uint8),
        "observation.state": np.arange(20, dtype=np.float32),
        "task": "hang_wire_stripper_on_wall_hook",
    }

    obs = mod.build_obs(
        sample=sample,
        robot_type="r1pro",
        tasks={},
    )

    assert set(obs["images"].keys()) == {
        "cam_high",
        "cam_left_wrist",
        "cam_right_wrist",
    }
    assert obs["state"].shape == (20,)
    assert obs["prompt"] == "hang_wire_stripper_on_wall_hook"

    transformed = R1ProInputs()(obs)

    assert transformed["state"].shape == (20,)
    assert set(transformed["image"].keys()) == {
        "base_0_rgb",
        "left_wrist_0_rgb",
        "right_wrist_0_rgb",
    }

    padded = openpi_transforms.PadStatesAndActions(32)(transformed)

    assert padded["state"].shape == (32,)
    np.testing.assert_allclose(
        padded["state"][:20],
        np.arange(20, dtype=np.float32),
    )
    np.testing.assert_allclose(
        padded["state"][20:],
        np.zeros(12, dtype=np.float32),
    )
