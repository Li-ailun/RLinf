# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Native CFG consumes real finalized behavior and the final intervention labels."""

import json
from types import MethodType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from test_r1pro_dual_interface_data import (
    _identity_stats,
    _isolated_arrow_cache,  # noqa: F401
    _offline_sft_tokenizer,  # noqa: F401
    _sft_config,
)
from test_r1pro_dual_interface_data import (
    native_export as _native_export_fixture,
)

from openpi.models.tokenizer import PaligemmaTokenizer
from rlinf.algorithms.offline.process.recap_intervention import (
    build_intervention_aware_advantages,
)
from rlinf.data.datasets.recap.cfg_model import CFGDataLoaderImpl
from rlinf.workers.sft.fsdp_cfg_worker import FSDPCfgWorker

native_export = _native_export_fixture


def test_native_cfg_collation_keeps_guidance_and_hwc_images():
    batch = {
        "image": {"base_0_rgb": torch.zeros(1, 4, 5, 3, dtype=torch.uint8)},
        "state": torch.zeros(1, 32),
        "actions": torch.zeros(1, 50, 32),
        "advantage": torch.tensor([True]),
        "tokenized_positive_guidance_prompt": torch.tensor([[7, 8]]),
        "tokenized_positive_guidance_prompt_mask": torch.tensor([[True, False]]),
    }
    obs, actions, labels = next(iter(CFGDataLoaderImpl(None, [batch], native=True)))
    assert obs["image"]["base_0_rgb"].shape == (1, 4, 5, 3)
    assert obs["tokenized_positive_guidance_prompt"].tolist() == [[7, 8]]
    assert obs["tokenized_positive_guidance_prompt_mask"].tolist() == [[True, False]]
    assert "actions" not in obs and "advantage" not in obs
    assert actions.shape == (1, 50, 32)
    assert labels.tolist() == [True]


def _worker_config(tmp_path, dataset):
    cfg = _sft_config(tmp_path, "pi05_r1pro_16d_delta", _identity_stats(16))
    cfg.actor.model.precision = "fp32"
    cfg.actor.model.action_dim = 16
    cfg.actor.model.openpi.task = "cfg"
    cfg.actor.model.openpi.embed_dtype = "fp32"
    cfg.actor.model.openpi.max_token_len = 200
    cfg.data.update(
        {
            "train_data_paths": [
                {"dataset_path": str(dataset), "type": "rollout", "weight": 1.0}
            ],
            "advantage_tag": "test",
            "balance_dataset_weights": False,
            "seed": 42,
        }
    )
    return cfg


def _build_loader(cfg):
    # Avoid Worker/Ray/GPU construction; exercise the actual production loader.
    worker = SimpleNamespace(cfg=cfg, _world_size=1, _rank=0, log_info=lambda _: None)
    for name in (
        "_build_model_transforms",
        "_create_torch_dataloader",
        "_fix_episode_data_index",
    ):
        setattr(worker, name, MethodType(getattr(FSDPCfgWorker, name), worker))
    worker._load_advantages_lookup = FSDPCfgWorker._load_advantages_lookup
    return FSDPCfgWorker.build_dataloader(worker)[0]


def _write_labels(dataset):
    scores = pd.DataFrame(
        {
            "episode_index": [0, 0, 0, 1],
            "frame_index": [0, 1, 2, 0],
            "advantage_continuous": [-0.5, -2.0, 0.5, -1.0],
        }
    )
    labels, _ = build_intervention_aware_advantages(
        dataset, scores, 0.0, dataset_type="rollout"
    )
    labels.to_parquet(dataset / "meta/advantages_test.parquet", index=False)
    return labels


@pytest.mark.usefixtures("_offline_sft_tokenizer")
def test_native_cfg_real_loader_keeps_state_tokens_actions_and_forced_labels(
    native_export, tmp_path
):
    _write_labels(native_export)
    loader = _build_loader(_worker_config(tmp_path, native_export))
    assert isinstance(next(iter(loader))[0], dict)
    # Training intentionally samples the mixture with replacement. Inspect all
    # transformed frames through the same native collation for exact sentinels.
    all_frames = CFGDataLoaderImpl(
        loader.data_config(),
        torch.utils.data.DataLoader(
            loader._data_loader.dataset.datasets[0], batch_size=1
        ),
        native=True,
    )
    seen = {}
    tokenizer = PaligemmaTokenizer(max_len=200)
    for obs, actions, advantage in all_frames:
        assert isinstance(obs, dict)
        state = obs["state"][0]
        offset = round(state[0].item()) - 8
        seen[offset] = advantage.item()
        prompt = "stack the cups" if offset == 30 else "stack the plates"
        for suffix, key in (
            ("", "tokenized_prompt"),
            ("\nAdvantage: positive", "tokenized_positive_guidance_prompt"),
            ("\nAdvantage: negative", "tokenized_negative_guidance_prompt"),
        ):
            expected, masks = tokenizer.tokenize(prompt + suffix, state[:16].numpy())
            np.testing.assert_array_equal(obs[key][0], expected)
            np.testing.assert_array_equal(obs[key + "_mask"][0], masks)
        assert state.shape == (32,) and state[16:].count_nonzero() == 0
        assert actions.shape == (1, 50, 32) and actions[..., 16:].count_nonzero() == 0
        assert set(obs["image"]) == {
            "base_0_rgb",
            "left_wrist_0_rgb",
            "right_wrist_0_rgb",
        }
        expected_delta = 190 if offset == 10 else 100
        assert actions[0, 0, 0].item() == pytest.approx(expected_delta, abs=2e-4)
        assert actions[0, 0, 8].item() == pytest.approx(expected_delta, abs=2e-4)
        expected_gripper = 215 if offset == 10 else 115 + offset
        assert actions[0, 0, 7].item() == pytest.approx(expected_gripper, abs=2e-4)
    assert seen == {0: False, 10: True, 20: True, 30: False}


@pytest.mark.usefixtures("_offline_sft_tokenizer")
@pytest.mark.parametrize(
    "bad",
    [
        "duplicate",
        "negative_vr",
        "nan",
        "layout",
        "missing_stats",
        "missing_proof",
        "timeline",
        "provenance_fps",
    ],
)
def test_native_cfg_loader_rejects_untrustworthy_training_inputs(
    native_export, tmp_path, bad
):
    labels = _write_labels(native_export)
    cfg = _worker_config(tmp_path, native_export)
    if bad == "duplicate":
        labels = pd.concat([labels, labels.iloc[:1]], ignore_index=True)
    elif bad == "negative_vr":
        labels.loc[1, "advantage"] = False
    elif bad == "nan":
        labels.loc[0, "advantage_continuous"] = np.nan
    elif bad in ("layout", "missing_proof", "timeline", "provenance_fps"):
        path = native_export / "meta/recap_provenance.json"
        provenance = json.loads(path.read_text())
        if bad == "layout":
            provenance["exported_action_layout"] = "r1pro_20d_right_first"
        elif bad == "missing_proof":
            del provenance["allow_dry_run"]
        elif bad == "timeline":
            provenance["timeline_semantics"] = "includes_transition_wait"
        else:
            provenance["fps"] = 30
        path.write_text(json.dumps(provenance))
    else:
        del cfg.actor.model.openpi_data
    labels.to_parquet(native_export / "meta/advantages_test.parquet", index=False)
    with pytest.raises((ValueError, FileNotFoundError)):
        _build_loader(cfg)
