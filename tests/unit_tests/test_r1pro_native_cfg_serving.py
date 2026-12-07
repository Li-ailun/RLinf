# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Bounded, offline native CFG train → checkpoint → WebSocket adapter contract."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from safetensors.torch import save_file
from test_r1pro_dual_interface_data import (
    _isolated_arrow_cache,  # noqa: F401
    _offline_sft_tokenizer,  # noqa: F401
)
from test_r1pro_dual_interface_data import native_export as _native_export_fixture
from test_r1pro_native_cfg_checkpoint import _model_cfg
from test_r1pro_native_cfg_data import _build_loader, _worker_config, _write_labels
from test_r1pro_native_rtc import _initial_client_rtc, _noise, _observation

from myscripts.inference_tools.serve_r1pro_policy import build_policy, parse_args
from rlinf.models.embodiment.openpi_rlinf import get_model
from rlinf.models.embodiment.openpi_rlinf.pi0_model import gemma, siglip
from rlinf.models.embodiment.openpi_rlinf.pi0_model.pi0_config import Pi0Config
from rlinf.utils.r1pro_native_cfg_checkpoint import save_native_cfg_metadata

ROOT = Path(__file__).resolve().parents[2]
native_export = _native_export_fixture


def _args(checkpoint, *extra):
    return parse_args(
        [
            "--backend",
            "native16-cfg",
            "--checkpoint-dir",
            str(checkpoint),
            "--device",
            "cpu",
            "--num-steps",
            "1",
            *extra,
        ]
    )


def test_native_cfg_rejects_base_checkpoint(tmp_path):
    save_file({"weight": torch.ones(2)}, tmp_path / "model.safetensors")
    with pytest.raises(FileNotFoundError, match="manifest"):
        build_policy(_args(tmp_path))


def test_native_cfg_serving_cannot_follow_weights_into_another_actor(
    tmp_path, monkeypatch
):
    model, _ = _model_cfg(tmp_path)
    first, second = tmp_path / "round_1/actor", tmp_path / "round_2/actor"
    for actor in (first, second):
        actor.mkdir(parents=True)
        (actor / "full_weights.pt").write_bytes(actor.parent.name.encode())
        save_native_cfg_metadata(actor, model, OmegaConf.create({}))
    selected = first / "full_weights.pt"
    selected.unlink()
    selected.symlink_to(second / "full_weights.pt")
    monkeypatch.setattr(
        "rlinf.models.embodiment.openpi_rlinf.get_model",
        lambda cfg: pytest.fail("cross-actor weights reached model allocation"),
    )
    with pytest.raises(ValueError, match="weights"):
        build_policy(_args(selected))


@pytest.mark.parametrize(
    "args,match",
    [
        (["--config-name", "pi05_r1pro"], "config-name"),
        (["--guidance-type", "negative"], "positive|negative"),
        (["--guidance-scale", "-1"], "guidance_scale"),
        (["--torch-compile-model-components"], "eager"),
    ],
)
def test_invalid_cfg_server_arguments_fail_before_model_load(tmp_path, args, match):
    with pytest.raises(ValueError, match=match):
        build_policy(_args(tmp_path, *args))


def test_cfg_wrapper_requires_checkpoint_and_help_starts_no_server():
    command = [
        "bash",
        str(ROOT / "myscripts/inference_tools/run_r1pro_native16_cfg_server.sh"),
    ]
    assert subprocess.run(command, capture_output=True).returncode != 0
    help_result = subprocess.run([*command, "--help"], capture_output=True, text=True)
    assert help_result.returncode == 0
    assert "CHECKPOINT" in help_result.stdout


@pytest.mark.parametrize("tokenizer_is_directory", [False, True])
def test_cpu_smoke_without_cached_tokenizer_fails_instead_of_skipping(
    tmp_path, tokenizer_is_directory
):
    cache = tmp_path / "cache"
    if tokenizer_is_directory:
        (cache / "big_vision/paligemma_tokenizer.model").mkdir(parents=True)
    result = subprocess.run(
        ["bash", str(ROOT / "toolkits/recap_r1pro/smoke_native16_cfg.sh")],
        env={**os.environ, "OPENPI_DATA_HOME": str(cache)},
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0
    assert "paligemma_tokenizer.model" in result.stderr
    if not tokenizer_is_directory:
        assert not cache.exists()


def test_cpu_smoke_empty_cache_env_uses_default_for_actual_test():
    default = Path.home() / ".cache/openpi/big_vision/paligemma_tokenizer.model"
    if not default.is_file():
        pytest.skip("round-trip with empty cache env requires locally cached tokenizer")
    result = subprocess.run(
        ["bash", str(ROOT / "toolkits/recap_r1pro/smoke_native16_cfg.sh")],
        env={**os.environ, "OPENPI_DATA_HOME": ""},
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout, result.stdout


@pytest.mark.usefixtures("_offline_sft_tokenizer")
def test_trained_native_cfg_round_trip(native_export, tmp_path, monkeypatch):
    # Keep the production tokenizer/vocabulary, physical/action/prompt widths,
    # transforms, native transformer operators and weight loader. Shrink only
    # the transformer widths/depth for a bounded CPU optimizer + sampling test.
    torch.manual_seed(42)
    monkeypatch.setattr(gemma, "get_config", lambda _: gemma.Config(16, 1, 32, 2, 1, 8))
    decode = siglip._decode_variant
    monkeypatch.setattr(siglip, "_decode_variant", lambda _: decode("mu/32"))
    cfg, stats = _model_cfg(tmp_path)
    base = Path(cfg.model_path)
    base.mkdir()
    save_file(
        Pi0Config(pi05=True, dtype="float32").create().state_dict(),
        base / "model.safetensors",
    )
    cfg.openpi.train_expert_only = True
    cfg.openpi.cfgrl_guidance_scale = 2.0
    model = get_model(cfg)
    worker = _worker_config(tmp_path, native_export)
    worker.actor.model = cfg
    _write_labels(native_export)
    loader = _build_loader(worker)
    obs, actions, label = next(iter(loader))
    params = [p for p in model.parameters() if p.requires_grad]
    expert = model.model.llm.layers[0].mlps[1]
    old = [p.detach().clone() for p in expert.parameters()]
    optim = torch.optim.SGD(params, lr=0.01)
    for _ in range(2):
        optim.zero_grad()
        loss, _ = model({"observation": obs, "actions": actions, "advantage": label})
        assert torch.isfinite(loss)
        loss.backward()
        optim.step()
    assert any(
        not torch.equal(p, initial) for p, initial in zip(expert.parameters(), old)
    )

    actor = tmp_path / "global_step_2/actor"
    weights = actor / "model_state_dict/full_weights.pt"
    weights.parent.mkdir(parents=True)
    torch.save(model.state_dict(), weights)
    save_native_cfg_metadata(actor, cfg, worker.data)
    stats.unlink()  # A moved actor must not fall back to the base model's stats.
    policy = build_policy(_args(weights))
    torch.testing.assert_close(
        policy._model.model.action_out_proj.weight, model.model.action_out_proj.weight
    )
    assert policy.metadata["backend"] == "native16-cfg"
    assert policy.metadata["cfgrl_guidance_scale"] == 2.0
    assert policy.metadata["guidance_type"] == "positive"
    # Reconstruct the sampled fixture frame in wire coordinates; compare actual
    # prefix tokens/masks entering the transformer to those seen by the loader.
    offset = round(obs["state"][0, 0].item()) - 8
    wire = _observation()
    wire["state"] = np.r_[8:16, 0:8].astype(np.float32) + offset
    wire["prompt"] = "stack the cups" if offset == 30 else "stack the plates"
    seen = []
    build_prefix = policy._model.model.build_prefix_cache

    def capture(observation):
        seen.append((observation.tokenized_prompt, observation.tokenized_prompt_mask))
        return build_prefix(observation)

    monkeypatch.setattr(policy._model.model, "build_prefix_cache", capture)
    noise = _noise(0.25)
    initial = policy.infer({**wire, "rtc": _initial_client_rtc()}, noise=noise)
    assert initial["policy_timing"]["rtc_enabled"] is False
    assert initial["policy_timing"]["cfgrl_guidance_scale"] == 2.0
    assert len(seen) == 2
    for (tokens, mask), key in zip(
        seen, ["tokenized_prompt", "tokenized_positive_guidance_prompt"], strict=True
    ):
        torch.testing.assert_close(tokens, obs[key])
        torch.testing.assert_close(mask, obs[key + "_mask"])
    tail = initial["actions"][6:].copy()
    # Make the next-request target nontrivial at a fixed x_t.
    tail[:, 0] += 0.5
    guided = policy.infer(
        {
            **wire,
            "rtc": {
                "enabled": True,
                "prev_chunk_left_over": tail,
                "inference_delay": 2,
                "execution_horizon": 10,
            },
        },
        noise=noise,
    )
    assert guided["policy_timing"]["rtc_enabled"]
    assert guided["policy_timing"]["rtc_prefix_len"] == 44
    assert guided["policy_timing"]["cfgrl_guidance_scale"] == 2.0
    assert guided["actions"].shape == (50, 16)
    assert (
        guided["actions"].dtype == np.float32 and np.isfinite(guided["actions"]).all()
    )
    assert not np.allclose(initial["actions"], guided["actions"])

    # At one Euler step and fixed noise the physical outputs are affine in w.
    def sample(*overrides):
        served = build_policy(_args(actor.parent, *overrides))
        result = served.infer(wire, noise=noise)
        return result["actions"], result["policy_timing"]["cfgrl_guidance_scale"]

    task, w0 = sample("--guidance-scale", "0")
    positive, w1 = sample("--guidance-scale", "1")
    plain, off = sample("--guidance-type", "no_guide", "--guidance-scale", "2")
    assert (w0, w1, off) == (0.0, 1.0, 0.0)
    np.testing.assert_array_equal(task, plain)
    assert np.max(np.abs(task - positive)) > 1e-6
    np.testing.assert_allclose(initial["actions"], 2 * positive - task, atol=1e-5)
    with pytest.raises(ValueError, match="assets|norm stats"):
        build_policy(_args(weights, "--assets-dir", str(base)))
    manifest = json.loads((actor / "native_cfg.json").read_text())
    (actor / manifest["norm_stats_path"]).write_text("{}")
    with pytest.raises(ValueError, match="SHA256"):
        build_policy(_args(actor))
