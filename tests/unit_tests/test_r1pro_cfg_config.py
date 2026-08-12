# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Configuration contract tests for R1 Pro RECAP CFG training."""

from pathlib import Path

from hydra import compose, initialize_config_dir


def test_r1pro_cfg_matches_openpi_training_contract(monkeypatch):
    """CFG training must keep the 50-step, 20D, three-camera R1 Pro contract."""
    repo = Path(__file__).resolve().parents[2]
    config_dir = repo / "examples/offline_rl/config"
    monkeypatch.setenv("REPO_PATH", str(repo))
    monkeypatch.setenv("RLINF_R1PRO_MODEL_PATH", "/tmp/r1pro_model")
    monkeypatch.setenv("RLINF_R1PRO_DATASET_PATH", "/tmp/r1pro_dataset")
    monkeypatch.setenv("RLINF_R1PRO_ADVANTAGE_TAG", "test")

    with initialize_config_dir(
        version_base="1.1",
        config_dir=str(config_dir),
    ):
        cfg = compose(config_name="cfg_rl_openpi_r1pro")

    assert cfg.actor.model.openpi.config_name == "pi05_r1pro"
    assert cfg.actor.model.num_action_chunks == 50
    assert cfg.actor.model.openpi.action_chunk == 50
    assert cfg.actor.model.action_dim == 20
    assert cfg.actor.model.openpi.action_env_dim == 20
    assert cfg.actor.model.openpi.num_images_in_input == 3
    assert cfg.actor.model.openpi.num_steps == 10
    assert cfg.actor.model.openpi.train_expert_only is True
    assert cfg.actor.fsdp_config.use_orig_params is True
    assert cfg.actor.fsdp_config.ignore_frozen_paligemma is True
    assert cfg.data.train_data_paths[0].type == "rollout"
