# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""CPU tests for the native R1 Pro wire contract and RTC integration."""

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

pytest.importorskip("openpi")

from myscripts.inference_tools import serve_r1pro_policy
from openpi import transforms
from openpi.shared import normalize
from rlinf.models.embodiment.openpi.policies.r1pro_policy import (
    R1ProInputs,
    R1ProOutputs,
)
from rlinf.models.embodiment.openpi_rlinf.eval_action_model import (
    OpenPiPytorchEvalActionModel,
)
from rlinf.models.embodiment.openpi_rlinf.pi0_model.pi0 import Pi0


class _LinearPi0(torch.nn.Module):
    """Run the actual native Euler loop with a hand-checkable action expert."""

    action_horizon = 50
    action_dim = 32
    embed_dtype = torch.float32
    sample_actions = Pi0.sample_actions

    def __init__(self):
        super().__init__()
        self.slope = torch.nn.Parameter(torch.tensor(0.5))

    def build_prefix_cache(self, observation):
        assert observation.state.shape == (1, 32)
        assert observation.state.dtype == torch.float32
        assert all(mask.item() for mask in observation.image_masks.values())
        return None, observation.tokenized_prompt_mask, ()

    def run_suffix(self, observation, x_t, timestep, kv_cache, prefix_mask):
        return x_t

    def velocity_from_suffix(self, actions):
        return self.slope * actions


def _tiny_tokens(data):
    assert data.pop("prompt") == "stack the plates and cups"
    data["tokenized_prompt"] = np.array([2, 3], dtype=np.int64)
    data["tokenized_prompt_mask"] = np.array([True, True])
    return data


def _wrapper(*, num_steps=1):
    wrapper = OpenPiPytorchEvalActionModel(
        _LinearPi0(), num_steps=num_steps, action_env_dim=16, action_chunk=50
    )
    stats = transforms.NormStats(
        mean=np.zeros(16), std=np.ones(16), q01=-np.ones(16), q99=np.ones(16)
    )
    norm_stats = {"actions": stats, "state": stats}
    mask = transforms.make_bool_mask(7, -1, 7, -1)
    wrapper.setup_wrappers(
        [
            R1ProInputs(state_dim=16, action_dim=16),
            transforms.DeltaActions(mask),
            transforms.Normalize(norm_stats, use_quantiles=True),
            _tiny_tokens,
            transforms.PadStatesAndActions(32),
        ],
        [
            transforms.Unnormalize(norm_stats, use_quantiles=True),
            transforms.AbsoluteActions(mask),
            R1ProOutputs(action_dim=16),
        ],
    )
    return wrapper


def _policy(wrapper=None, *, num_steps=1):
    from rlinf.models.embodiment.openpi_rlinf.r1pro_policy_adapter import (
        R1ProNativePolicy,
    )

    return R1ProNativePolicy(
        _wrapper(num_steps=num_steps) if wrapper is None else wrapper,
        device="cpu",
        num_steps=num_steps,
    )


def _observation():
    return {
        "images": {
            "cam_high": np.zeros((224, 224, 3), dtype=np.uint8),
            "cam_left_wrist": np.full((224, 224, 3), 100, dtype=np.uint8),
            "cam_right_wrist": np.full((224, 224, 3), 200, dtype=np.uint8),
        },
        "state": np.array([0.25] * 7 + [-0.5] + [0.75] * 7 + [0.5], dtype=np.float32),
        "prompt": "stack the plates and cups",
    }


def _noise(value=0.0):
    return np.full((50, 32), value, np.float32)


def _rtc():
    return {
        "enabled": True,
        "prev_chunk_left_over": np.array([[0.5] * 8 + [1.0] * 7 + [-0.5]], np.float32),
        "prev_chunk_left_over_length": 44,
        "inference_delay": 25,
        "execution_horizon": 10,
        "max_guidance_weight": 2.0,
        "prefix_attention_schedule": 3,
    }


def _initial_client_rtc():
    # _obs_with_rtc emits this payload for an initial async query, before
    # any prior action chunk exists. Enabled means the feature, not overlap.
    return {
        "enabled": True,
        "reason": "initial",
        "prev_chunk_left_over": None,
        "prev_chunk_left_over_length": 0,
        "inference_delay": 3,
        "execution_horizon": 10,
        "max_guidance_weight": 10.0,
        "prefix_attention_schedule": 1,
    }


def test_native_reports_fp32_left_first_actions():
    policy = _policy()
    result = policy.infer(_observation(), noise=_noise())

    assert (
        policy.metadata.items()
        >= {
            "action_layout": "r1pro_16d_left_first",
            "physical_action_dim": 16,
            "model_action_dim": 32,
            "action_horizon": 50,
            "model_type": "openpi_rlinf",
            "dtype": "float32",
        }.items()
    )
    assert result["actions"].shape == (50, 16)
    assert result["actions"].dtype == np.float32
    np.testing.assert_allclose(
        result["actions"][0],
        [0.25] * 7 + [0] + [0.75] * 7 + [0],
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "rtc",
    [
        None,
        {"enabled": False},
        {**_rtc(), "execution_horizon": 0},
        pytest.param(_initial_client_rtc(), id="async-client-initial"),
    ],
)
def test_native_without_rtc_is_exact_native_baseline(rtc):
    wrapper = _wrapper(num_steps=3)
    observation = {**_observation(), "rtc": rtc}
    noise = _noise(0.25)
    inputs = wrapper.input_transform(
        {
            "images": {k: v[None] for k, v in observation["images"].items()},
            "state": observation["state"][None],
            "prompt": [observation["prompt"]],
        }
    )
    model_obs = wrapper._observation_dict_to_device(inputs)
    expected, _ = wrapper._predict_eval(
        model_obs, noise=torch.from_numpy(noise[None]), rng=None
    )

    result = _policy(wrapper, num_steps=3).infer(observation, noise=noise)

    np.testing.assert_array_equal(result["actions"], expected[0].numpy())
    assert result["policy_timing"]["rtc_enabled"] is False


def test_native_rtc_vjp_guides_absolute_targets_against_current_state():
    wrapper = _wrapper()
    policy = _policy(wrapper)
    observation = {**_observation(), "rtc": _rtc()}

    # At t=1, v(x)=0.5x gives a VJP of 0.5 times target error. With max
    # weight 2 and one Euler step, zero noise lands on the target exactly.
    with torch.no_grad():
        result = policy.infer(observation, noise=_noise())

    np.testing.assert_allclose(
        result["actions"][0], [0.5] * 8 + [1.0] * 7 + [-0.5], atol=1e-6
    )
    np.testing.assert_allclose(
        result["actions"][1], [0.25] * 7 + [0] + [0.75] * 7 + [0], atol=1e-6
    )
    assert np.isfinite(result["actions"]).all()
    assert not wrapper.model.slope.requires_grad
    assert wrapper.model.slope.grad is None
    assert (
        result["policy_timing"].items()
        >= {
            "rtc_enabled": True,
            "rtc_prefix_len": 1,
            "rtc_inference_delay": 1,
            "rtc_execution_horizon": 1,
        }.items()
    )
    np.testing.assert_array_equal(
        observation["rtc"]["prev_chunk_left_over"], _rtc()["prev_chunk_left_over"]
    )

    # Same absolute tail but new state must get a fresh normalization.
    observation["state"] += 0.5
    moved = policy.infer(observation, noise=_noise())
    # Quantile normalization uses epsilon and FP32 rounding at both boundaries.
    np.testing.assert_allclose(moved["actions"][0], result["actions"][0], atol=1e-6)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("state", np.zeros((1, 16)), "state.*shape"),
        ("state", np.full(16, np.inf), "state.*NaN or Inf"),
        ("images", {"cam_high": np.zeros((224, 224, 3))}, "exactly"),
        (
            "images",
            {**_observation()["images"], "cam_high": np.zeros((8, 8, 2))},
            "cam_high",
        ),
        (
            "images",
            {**_observation()["images"], "cam_high": np.full((8, 8, 3), np.nan)},
            "cam_high.*NaN or Inf",
        ),
        ("prompt", " ", "prompt"),
        (
            "rtc",
            {**_rtc(), "prev_chunk_left_over": np.zeros((2, 20))},
            "prev_chunk_left_over.*shape",
        ),
        (
            "rtc",
            {**_rtc(), "prev_chunk_left_over": np.full((2, 16), np.nan)},
            "chunk.*NaN or Inf",
        ),
        pytest.param(
            "rtc",
            {**_initial_client_rtc(), "prev_chunk_left_over_length": 1},
            "prev_chunk_left_over.*length",
            id="missing-tail-with-positive-length",
        ),
        ("rtc", {**_rtc(), "max_guidance_weight": np.inf}, "max_guidance_weight"),
        ("rtc", {**_rtc(), "prefix_attention_schedule": 8}, "prefix.*schedule"),
    ],
)
def test_native_rejects_malformed_observation(field, value, match):
    with pytest.raises(ValueError, match=match):
        _policy().infer({**_observation(), field: value}, noise=_noise())


@pytest.mark.parametrize("noise", [np.zeros((50, 16)), _noise(np.nan)])
def test_native_rejects_malformed_noise(noise):
    with pytest.raises(ValueError, match="noise"):
        _policy().infer(_observation(), noise=noise)


def test_native_rejects_nonfinite_model_outputs():
    wrapper = _wrapper()
    with torch.no_grad():
        wrapper.model.slope.fill_(float("inf"))
    with pytest.raises(RuntimeError, match="NaN or Inf"):
        _policy(wrapper).infer(_observation(), noise=_noise())


def test_native_rejects_mixed_precision_parameters():
    with pytest.raises(ValueError, match="float32"):
        _policy(_wrapper().bfloat16())


def test_native_eager_inference_does_not_compile_model_helpers():
    wrapper = _wrapper()

    def unexpected_compile(*args):
        pytest.fail("Eager inference invoked a native torch.compile helper")

    # The actual Pi0 code has several @torch.compile leaf helpers.
    wrapper.model.velocity_from_suffix = torch.compile(
        wrapper.model.velocity_from_suffix, backend=unexpected_compile
    )

    result = _policy(wrapper).infer({**_observation(), "rtc": _rtc()}, noise=_noise())
    assert result["policy_timing"]["rtc_enabled"] is True


def test_server_defaults_to_legacy_backend():
    args = serve_r1pro_policy.parse_args(["--checkpoint-dir", ".", "--assets-dir", "."])
    assert args.backend == "cfg20"
    assert args.config_name == "pi05_r1pro"
    assert args.default_prompt == "hang the wire stripper on the wall hook"


def test_native_server_warmup_uses_16d():
    serve_r1pro_policy.warmup_policy(_policy(), "stack the plates and cups")


def test_native_server_rejects_cfg_component_compile(tmp_path):
    args = serve_r1pro_policy.parse_args(
        [
            "--backend",
            "native16",
            "--checkpoint-dir",
            str(tmp_path),
            "--assets-dir",
            str(tmp_path),
            "--torch-compile-model-components",
        ]
    )
    with pytest.raises(ValueError, match="compile.*CFG"):
        serve_r1pro_policy.build_policy(args)


def _native_server_args(tmp_path, *, dtype=torch.float32, stats_dim=16):
    checkpoint_dir = tmp_path / "checkpoint"
    checkpoint_dir.mkdir()
    save_file(
        {"llm.test": torch.zeros(1, dtype=dtype)}, checkpoint_dir / "model.safetensors"
    )
    assets_dir = tmp_path / "assets"
    stats = normalize.NormStats(
        mean=np.zeros(stats_dim),
        std=np.ones(stats_dim),
        q01=-np.ones(stats_dim),
        q99=np.ones(stats_dim),
    )
    normalize.save(
        assets_dir / "lixiang/stack_plates_and_cups_16d",
        {"state": stats, "actions": stats},
    )
    return serve_r1pro_policy.parse_args(
        [
            "--backend",
            "native16",
            "--checkpoint-dir",
            str(checkpoint_dir),
            "--assets-dir",
            str(assets_dir),
            "--device",
            "cpu",
            "--num-steps",
            "1",
        ]
    )


def test_native_server_uses_fp32_eval_loader_and_explicit_assets(tmp_path, monkeypatch):
    from rlinf.models.embodiment import openpi_rlinf

    args = _native_server_args(tmp_path)

    # The loader allocates billions of parameters. Assert its real wire-facing
    # configuration and substitute only the allocated model in this CPU test.
    def tiny_model_loader(cfg):
        assert cfg.precision == cfg.openpi.embed_dtype == "fp32"
        assert cfg.openpi.task == "eval"
        assert cfg.openpi.config_name == "pi05_r1pro_16d_delta"
        assert cfg.action_dim == 16
        assert cfg.openpi.model_action_dim == 32
        assert cfg.num_action_chunks == 50
        assert cfg.openpi_data.norm_stats_path == str(
            args.assets_dir / "lixiang/stack_plates_and_cups_16d/norm_stats.json"
        )
        return _wrapper()

    monkeypatch.setattr(openpi_rlinf, "get_model", tiny_model_loader)
    policy = serve_r1pro_policy.build_policy(args)

    assert args.default_prompt == "stack the plates and cups"
    assert policy.infer(_observation(), noise=_noise())["actions"].shape == (50, 16)


@pytest.mark.parametrize(
    ("dtype", "stats_dim", "match"),
    [(torch.bfloat16, 16, "float32"), (torch.float32, 20, "norm stats.*16")],
)
def test_native_server_rejects_incompatible_assets(tmp_path, dtype, stats_dim, match):
    args = _native_server_args(tmp_path, dtype=dtype, stats_dim=stats_dim)
    with pytest.raises(ValueError, match=match):
        serve_r1pro_policy.build_policy(args)


def _screwdriver_server_args(tmp_path):
    args = _native_server_args(tmp_path)
    stats_dir = args.checkpoint_dir / "lixiang/hang_screwdriver_on_tool_rack_16d"
    stats = normalize.NormStats(
        mean=np.full(16, 2.0),
        std=np.full(16, 3.0),
        q01=np.full(16, -2.0),
        q99=np.full(16, 4.0),
    )
    normalize.save(stats_dir, {"state": stats, "actions": stats})
    return serve_r1pro_policy.parse_args(
        [
            "--backend",
            "native16",
            "--checkpoint-dir",
            str(args.checkpoint_dir),
            "--assets-dir",
            str(args.assets_dir),
            "--norm-stats-path",
            str(stats_dir / "norm_stats.json"),
            "--default-prompt",
            "hang screwdriver on tool rack",
            "--device",
            "cpu",
        ]
    )


def test_native_server_explicit_stats_reach_loader_not_plates(tmp_path, monkeypatch):
    from rlinf.models.embodiment import openpi_rlinf
    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config

    args = _screwdriver_server_args(tmp_path)

    def tiny_model_loader(cfg):
        assert cfg.openpi_data.norm_stats_path == str(args.norm_stats_path)
        assert cfg.precision == cfg.openpi.embed_dtype == "fp32"
        assert cfg.action_dim == 16
        assert cfg.openpi.model_action_dim == 32
        assert cfg.num_action_chunks == 50
        # Exercise the actual data factory too: legacy plates stats exist but
        # contain zeros, whereas the requested screwdriver stats contain twos.
        train_cfg = get_openpi_config(
            cfg.openpi.config_name,
            model_path=cfg.model_path,
            data_kwargs={"norm_stats_path": str(args.norm_stats_path)},
        )
        data_cfg = train_cfg.data.create(train_cfg.assets_dirs, train_cfg.model)
        np.testing.assert_array_equal(data_cfg.norm_stats["state"].mean, [2.0] * 16)
        np.testing.assert_array_equal(data_cfg.norm_stats["actions"].q99, [4.0] * 16)
        return _wrapper()

    monkeypatch.setattr(openpi_rlinf, "get_model", tiny_model_loader)
    policy = serve_r1pro_policy.build_policy(args)
    assert args.default_prompt == "hang screwdriver on tool rack"
    assert policy.metadata["physical_action_dim"] == 16


@pytest.mark.parametrize(
    "invalid", ["missing", "directory", "other_name", "20d", "nan"]
)
def test_native_server_rejects_bad_explicit_stats_without_fallback(tmp_path, invalid):
    args = _screwdriver_server_args(tmp_path)
    if invalid == "missing":
        args.norm_stats_path = tmp_path / "missing/norm_stats.json"
    elif invalid == "directory":
        args.norm_stats_path = args.norm_stats_path.parent
    elif invalid == "other_name":
        other = args.norm_stats_path.with_name("different.json")
        other.write_text(args.norm_stats_path.read_text())
        args.norm_stats_path = other
    else:
        dim = 20 if invalid == "20d" else 16
        stats = normalize.NormStats(
            mean=np.full(dim, np.nan if invalid == "nan" else 0.0),
            std=np.ones(dim),
            q01=-np.ones(dim),
            q99=np.ones(dim),
        )
        normalize.save(args.norm_stats_path.parent, {"state": stats, "actions": stats})
    with pytest.raises((ValueError, FileNotFoundError), match="norm.stats"):
        serve_r1pro_policy.build_policy(args)


@pytest.mark.parametrize("backend", ["cfg20", "native16-cfg"])
def test_explicit_stats_cannot_bypass_other_backends_asset_contract(backend, capsys):
    with pytest.raises(SystemExit) as exc:
        serve_r1pro_policy.parse_args(
            [
                "--backend",
                backend,
                "--checkpoint-dir",
                ".",
                "--assets-dir",
                ".",
                "--norm-stats-path",
                "norm_stats.json",
            ]
        )
    assert exc.value.code == 2
    assert "--norm-stats-path is only supported for native16" in capsys.readouterr().err
