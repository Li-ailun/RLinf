# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""CPU-native CFG routing, training, checkpoint, and guided sampler contracts."""

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from safetensors.torch import save_file
from test_r1pro_dual_interface_data import (
    _identity_stats,
    _offline_sft_tokenizer,  # noqa: F401
    _sft_config,
)

from rlinf.models.embodiment import openpi_rlinf
from rlinf.models.embodiment.openpi_cfg.cfg_rtc_sampler import CfgRtcRequest
from rlinf.models.embodiment.openpi_rlinf.pi0_model import gemma, siglip
from rlinf.models.embodiment.openpi_rlinf.pi0_model.model import IMAGE_KEYS, Observation
from rlinf.models.embodiment.openpi_rlinf.pi0_model.pi0 import Pi0
from rlinf.models.embodiment.openpi_rlinf.pi0_model.pi0_config import Pi0Config


def batch(labels):
    b = len(labels)
    obs = {
        "image": {k: torch.zeros(b, 8, 8, 3, dtype=torch.uint8) for k in IMAGE_KEYS},
        "image_mask": {k: torch.ones(b, dtype=torch.bool) for k in IMAGE_KEYS},
        "state": torch.zeros(b, 4, dtype=torch.float64),
    }
    for prefix, values, mask in [
        ("", [1, 2], [True, False]),
        ("positive_guidance_", [3, 4], [True, True]),
        ("negative_guidance_", [5, 6], [False, True]),
    ]:
        key = f"tokenized_{prefix}prompt"
        obs[key] = torch.tensor(values).expand(b, -1)
        obs[key + "_mask"] = torch.tensor(mask).expand(b, -1)
    return {
        "observation": obs,
        "actions": torch.ones(b, 2, 4),
        "advantage": torch.tensor(labels, dtype=torch.bool),
    }


class TokenLoss(torch.nn.Module):
    """Analytic per-timestep loss exposes both selected tokens and padding masks."""

    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.ones(()))
        self.calls = 0

    def compute_loss(self, observation, actions, *, train, noise, time):
        self.calls += 1
        assert observation.state.dtype == actions.dtype == torch.float32
        assert torch.all(observation.images[IMAGE_KEYS[0]] == -1)
        losses = observation.tokenized_prompt * observation.tokenized_prompt_mask
        return self.anchor * losses.sum(-1, keepdim=True).expand(-1, 2)


def wrapper(core, **kwargs):
    from rlinf.models.embodiment.openpi_rlinf.cfg_action_model import (
        OpenPiPytorchCFGActionModel,
    )

    return OpenPiPytorchCFGActionModel(
        core, num_steps=1, action_env_dim=4, unconditional_prob=0.1, **kwargs
    )


@pytest.mark.usefixtures("_offline_sft_tokenizer")
def test_cfg_inference_transforms_use_normalized_unpadded_state_and_preserve_cached_tokens(
    tmp_path,
):
    from openpi.models.tokenizer import PaligemmaTokenizer
    from rlinf.models.embodiment.openpi_rlinf.utils.model_builders import (
        _build_cfg_model,
    )

    stats = _identity_stats(16)
    stats["state"]["q99"] = [3.0] * 16
    conf = _sft_config(tmp_path, "pi05_r1pro_16d_delta", stats).actor.model
    model = _build_cfg_model(
        conf, conf.openpi, TokenLoss(), num_steps=1, action_chunk=50, action_env_dim=16
    )
    raw = {
        "state": np.zeros((1, 16), dtype=np.float32),
        "images": {"cam_high": np.ones((1, 8, 8, 3), dtype=np.uint8)},
    }
    first = model.input_transform({**raw, "prompt": ["stack plates"]})
    tokenizer = PaligemmaTokenizer(max_len=200)
    cached = {}
    expected_state = np.full(16, 2.0 / (4.0 + 1e-6) - 1)
    np.testing.assert_allclose(first["state"][0, :16], expected_state)
    for branch in ("", "positive", "negative"):
        suffix = f"\nAdvantage: {branch}" if branch else ""
        token, mask = tokenizer.tokenize("stack plates" + suffix, expected_state)
        key = "tokenized_" + (f"{branch}_guidance_" if branch else "") + "prompt"
        for name, expected in [(key, token), (key + "_mask", mask)]:
            np.testing.assert_array_equal(first[name][0], expected)
            cached[name] = first[name]
    second = model.input_transform({**raw, **cached})
    for name, expected in cached.items():
        torch.testing.assert_close(second[name], expected)


def test_cfg_wrapper_never_silently_runs_plain_eval():
    with pytest.raises(NotImplementedError, match="R1ProNativePolicy"):
        wrapper(TokenLoss()).predict_action_batch({})


@pytest.mark.parametrize(
    ("labels", "draws", "positive_cond", "positive_uncond", "negative_uncond"),
    [
        ([True, False, True], [0.9, 0.8, 0.05], 1, 1, 1),
        ([False, False], [0.2, 0.9], 0, 0, 2),
        ([True, True], [0.9, 0.5], 2, 0, 0),
        ([True, True], [0.0, 0.1], 0, 2, 0),
    ],
)
def test_one_native_loss_routes_both_tokens_and_masks(
    labels, draws, positive_cond, positive_uncond, negative_uncond
):
    core = TokenLoss()
    loss, metrics = wrapper(core)(batch(labels), random_values=torch.tensor(draws))
    assert core.calls == 1
    unconditional = positive_uncond + negative_uncond
    assert loss.item() == pytest.approx(
        (7 * positive_cond + unconditional) / len(labels)
    )
    assert metrics == {
        "positive_label_count": positive_cond + positive_uncond,
        "negative_label_count": negative_uncond,
        "conditional_count": positive_cond,
        "unconditional_count": unconditional,
        "conditional_loss_sum": 7 * positive_cond,
        "unconditional_loss_sum": unconditional,
        "positive_conditional_count": positive_cond,
        "positive_conditional_loss_sum": 7 * positive_cond,
        "positive_unconditional_count": positive_uncond,
        "positive_unconditional_loss_sum": positive_uncond,
        "negative_conditional_count": 0,
        "negative_conditional_loss_sum": 0,
        "negative_unconditional_count": negative_uncond,
        "negative_unconditional_loss_sum": negative_uncond,
    }


@pytest.fixture
def tiny_core(monkeypatch):
    # Keep both real transformer experts and all three real vision streams.
    monkeypatch.setattr(gemma, "PALIGEMMA_VOCAB_SIZE", 32)
    monkeypatch.setattr(gemma, "get_config", lambda _: gemma.Config(16, 1, 32, 2, 1, 8))
    decode = siglip._decode_variant
    monkeypatch.setattr(siglip, "_decode_variant", lambda _: decode("mu/32"))
    return Pi0Config(
        pi05=True, dtype="float32", action_dim=4, action_horizon=2
    ).create()


def test_tiny_native_cfg_updates_expert_but_freezes_vlm(tiny_core):
    model = wrapper(tiny_core, train_expert_only=True)
    model.gradient_checkpointing_enable({"use_reentrant": False})
    assert set(model._no_split_modules) == {"Block", "Encoder1DBlock"}
    assert all(key.startswith("model.") for key in model.state_dict())
    assert not any(p.requires_grad for p in tiny_core.img.parameters())
    assert not any(p.requires_grad for p in tiny_core.llm.embedder.parameters())
    assert not any(
        p.requires_grad for p in tiny_core.llm.layers[0].mlps[0].parameters()
    )
    params = list(tiny_core.llm.layers[0].mlps[1].parameters())
    before = [p.detach().clone() for p in params]
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    data = batch([True, False])
    # At random initialization AdaRMS starts with a zero residual gate. The
    # first update opens it; the second reaches the expert MLP behind it.
    for _ in range(2):
        opt.zero_grad()
        loss, _ = model(
            data,
            time=torch.tensor([0.3, 0.6]),
            noise=torch.zeros_like(data["actions"]),
            random_values=torch.tensor([0.5, 0.5]),
        )
        assert loss.ndim == 0 and torch.isfinite(loss)
        loss.backward()
        opt.step()
    assert any(not torch.equal(p.detach(), old) for p, old in zip(params, before))
    assert all(p.grad is None for p in tiny_core.img.parameters())


def cfg(path):
    return OmegaConf.create(
        {
            "model_path": str(path),
            "precision": "fp32",
            "pi05": True,
            "action_dim": 4,
            "num_action_chunks": 2,
            "num_steps": 1,
            "openpi": {
                "config_name": "tiny",
                "task": "cfg",
                "embed_dtype": "fp32",
                "model_action_dim": 4,
                "paligemma_variant": "dummy",
                "action_expert_variant": "dummy",
                "positive_only_conditional": True,
            },
        }
    )


@pytest.mark.parametrize("full", [False, True])
def test_factory_strict_native_fp32_checkpoint(tiny_core, tmp_path, monkeypatch, full):
    from rlinf.models.embodiment.openpi_rlinf import transforms_pipeline

    monkeypatch.setattr(
        transforms_pipeline, "build_openpi_transforms", lambda *a, **kw: ([], [])
    )
    path = tmp_path / ("full_weights.pt" if full else "model.safetensors")
    state = {
        ("model." if full else "") + k: v for k, v in tiny_core.state_dict().items()
    }
    save = torch.save if full else save_file
    save(state, path)
    instance = openpi_rlinf.get_model(cfg(path))
    assert instance.state_dict().keys() == {
        "model." + k for k in tiny_core.state_dict()
    }
    torch.testing.assert_close(
        instance.model.action_out_proj.weight, tiny_core.action_out_proj.weight
    )
    key = next(iter(state))
    for invalid in (
        {k: v for k, v in state.items() if k != key},
        {**state, key: state[key].bfloat16()},
        {"paligemma_with_expert." + k: v for k, v in state.items()},
    ):
        save(invalid, path)
        with pytest.raises((ValueError, RuntimeError)):
            openpi_rlinf.get_model(cfg(path))


@pytest.mark.parametrize(
    "key,value",
    [
        ("precision", "bf16"),
        ("openpi.embed_dtype", "bf16"),
        ("openpi.guidance_type", "negative"),
        ("openpi.positive_only_conditional", False),
        ("openpi.unconditional_prob", 1.2),
    ],
)
def test_factory_rejects_incompatible_cfg(tiny_core, tmp_path, key, value, monkeypatch):
    from rlinf.models.embodiment.openpi_rlinf import transforms_pipeline

    monkeypatch.setattr(
        transforms_pipeline, "build_openpi_transforms", lambda *a, **kw: ([], [])
    )
    path = tmp_path / "model.safetensors"
    save_file(tiny_core.state_dict(), path)
    conf = cfg(path)
    OmegaConf.update(conf, key, value)
    with pytest.raises(
        ValueError,
        match="FP32|float32|guidance_type|positive_only_conditional|unconditional_prob",
    ):
        openpi_rlinf.get_model(conf, torch_dtype=torch.float32)


class SlopedPi0:
    """Prefix token sets the linear velocity slope; native plain loop is real."""

    action_horizon, action_dim = 2, 4
    sample_actions = Pi0.sample_actions

    def __init__(self):
        self.builds = []

    def build_prefix_cache(self, obs):
        slope = obs.tokenized_prompt[0, 0].item()
        self.builds.append(slope)
        return None, obs.tokenized_prompt_mask, slope

    def run_suffix(self, obs, x, time, cache, mask):
        return cache * x

    def velocity_from_suffix(self, suffix):
        return suffix


def guided(scale, request, *, with_cond=True, num_steps=1):
    from rlinf.models.embodiment.openpi_rlinf.rtc_sampler import (
        sample_actions_native_guided,
    )

    core = SlopedPi0()
    mapping = batch([True])["observation"]
    base = Observation.from_dict(mapping)
    cond = Observation.from_dict(
        {**mapping, "tokenized_prompt": torch.tensor([[3, 4]])}
    )
    result = sample_actions_native_guided(
        core,
        base,
        request,
        num_steps=num_steps,
        noise=torch.ones(1, 2, 4),
        conditional_observation=cond if with_cond else None,
        guidance_scale=scale,
    )
    return result, core.builds


@pytest.mark.parametrize(
    "weight,expected,builds", [(0, 0, [1]), (1, -2, [3]), (2, -4, [1, 3])]
)
def test_cfg_euler_literal_velocities(weight, expected, builds):
    result, observed = guided(weight, CfgRtcRequest())
    assert observed == builds
    assert torch.all(result == expected)


def test_cfg_prefix_caches_are_reused_across_denoising_steps():
    result, builds = guided(2, CfgRtcRequest(), num_steps=2)
    assert builds == [1, 3]
    # v=5x: x1=1-0.5*5=-1.5, x2=-1.5-0.5*(-7.5)=2.25.
    assert torch.all(result == 2.25)


def test_cfg_rtc_vjp_differentiates_the_mixed_velocity():
    # x=1, v_mix=5x, x1=-4, target=0.5. J=-4, J^T error=-18.
    # RTC weight 2 -> guided velocity 41; Euler gives -40 only in overlap.
    req = CfgRtcRequest(
        prev_chunk=torch.full((1, 2, 4), 0.5),
        prefix_length=1,
        execution_horizon=1,
        max_guidance_weight=2,
        prefix_attention_schedule=2,
    )
    result, _ = guided(2, req)
    assert torch.all(result[:, 0] == -40)
    assert torch.all(result[:, 1] == -4)


@pytest.mark.parametrize("scale", [-0.1, float("nan"), float("inf"), True, "2", None])
def test_sampler_rejects_invalid_guidance_scale(scale):
    with pytest.raises(ValueError, match="guidance_scale"):
        guided(scale, CfgRtcRequest())


def test_sampler_rejects_nonzero_guidance_without_positive_observation():
    with pytest.raises(ValueError, match="conditional_observation"):
        guided(2, CfgRtcRequest(), with_cond=False)
