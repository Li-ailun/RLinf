# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from rlinf.utils.r1pro_native_cfg_checkpoint import validate_native_cfg_training_config

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def recipe_env(monkeypatch):
    monkeypatch.delenv("RLINF_TRAIN_STEPS", raising=False)
    for name, value in {
        "REPO_PATH": str(ROOT),
        "RLINF_NATIVE_DATASET_PATH": "/tmp/native_dataset",
        "RLINF_RETURN_MIN": "-500",
        "RLINF_RETURN_MAX": "0",
        "RLINF_VALUE_CHECKPOINT": "/tmp/value_checkpoint",
        "RLINF_RECAP_TAG": "round_test",
    }.items():
        monkeypatch.setenv(name, value)


@pytest.mark.usefixtures("recipe_env")
def test_native_cfg_recipe_and_value_scoring_contracts():
    with initialize_config_dir(
        version_base="1.3", config_dir=str(ROOT / "examples/offline_rl/config")
    ):
        cfg = compose(config_name="cfg_rl_r1pro_native16")
        value = compose(config_name="recap_value_r1pro_native16")
        advantage = compose(config_name="recap_advantages_r1pro_native16")
        returns = compose(config_name="recap_returns_r1pro_native16")
    for config in (cfg, value, advantage, returns):
        OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
        assert config.data.train_data_paths[0].type == "rollout"
    validate_native_cfg_training_config(cfg)
    assert cfg.actor.model.openpi.train_expert_only is True
    assert cfg.actor.fsdp_config.gradient_checkpointing is True
    for training in (cfg, value):
        assert training.actor.model.precision == "fp32"
        for key in ("param_dtype", "reduce_dtype", "buffer_dtype"):
            assert training.actor.fsdp_config.mixed_precision[key] == "fp32"
        assert training.actor.fsdp_config.amp_autocast.enabled is False
        assert training.actor.fsdp_config.grad_scaler.enabled is False
    assert advantage.advantage.model.precision == "fp32"
    assert value.data.return_min == advantage.data.return_min == -500
    assert value.data.return_max == advantage.data.return_max == 0
    assert (
        value.data.tag
        == advantage.advantage.returns_tag
        == returns.data.tag
        == "round_test"
    )
    assert cfg.data.advantage_tag == advantage.advantage.tag == "round_test"
    assert value.data.robot_type == advantage.data.robot_type == "r1pro_16d"
    assert value.data.action_horizon == value.actor.model.action_horizon == 50
    assert value.data.action_dim == value.actor.model.action_dim == 32
    assert advantage.data.advantage_lookahead_step == 10
    assert advantage.advantage.positive_quantile == 0.3
    assert (
        value.actor.model.critic_expert_variant
        == advantage.advantage.model.critic_expert_variant
    )
    for key in (
        "precision",
        "siglip_path",
        "gemma3_path",
        "tokenizer_path",
        "num_bins",
        "v_min",
        "v_max",
    ):
        assert value.actor.model[key] == advantage.advantage.model[key]


@pytest.mark.usefixtures("recipe_env")
@pytest.mark.parametrize(
    "config_name", ["recap_value_r1pro_native16", "cfg_rl_r1pro_native16"]
)
@pytest.mark.parametrize(
    "env_steps,overrides,expected_steps",
    [
        (None, [], 30000),
        ("17", [], 17),
        ("17", ["runner.max_steps=9"], 9),
    ],
)
def test_native_training_and_scheduler_share_step_budget(
    monkeypatch, config_name, env_steps, overrides, expected_steps
):
    if env_steps is not None:
        monkeypatch.setenv("RLINF_TRAIN_STEPS", env_steps)
    with initialize_config_dir(
        version_base="1.3", config_dir=str(ROOT / "examples/offline_rl/config")
    ):
        config = compose(config_name=config_name, overrides=overrides)
    assert config.runner.max_steps == expected_steps
    assert config.actor.optim.total_training_steps == expected_steps


@pytest.mark.usefixtures("recipe_env")
def test_four_real_recipes_reuse_the_same_frozen_collection(tmp_path, monkeypatch):
    from test_r1pro_training_collection import export_fixture

    from rlinf.utils.r1pro_training_collection import prepare_collection

    seed = export_fixture(tmp_path / "datasets", "r1")
    second = export_fixture(seed.parent, "r2", 2)
    monkeypatch.setenv("RLINF_NATIVE_DATASET_PATH", str(seed))
    monkeypatch.setenv("RLINF_LOG_ROOT", str(tmp_path / "logs"))
    for dataset in (seed, second):
        (dataset / "meta/returns_round_test.parquet").write_bytes(b"sidecar")
        (dataset / "meta/advantages_round_test.parquet").write_bytes(b"sidecar")
    stages = {
        "returns": "recap_returns_r1pro_native16",
        "value": "recap_value_r1pro_native16",
        "advantages": "recap_advantages_r1pro_native16",
        "cfg": "cfg_rl_r1pro_native16",
    }
    first = None
    with initialize_config_dir(
        version_base="1.3", config_dir=str(ROOT / "examples/offline_rl/config")
    ):
        for stage, name in stages.items():
            plan = prepare_collection(compose(config_name=name), stage, freeze=True)
            if first is None:
                first = plan
                export_fixture(seed.parent, "r3", 3)
            assert plan == first
    assert len(first["records"]) == 2
    assert len(list((tmp_path / "logs/collections").glob("*.json"))) == 1


@pytest.mark.usefixtures("recipe_env")
@pytest.mark.parametrize(
    "override",
    [
        "actor.model.precision=bf16",
        "actor.model.openpi.embed_dtype=bf16",
        "actor.fsdp_config.amp_autocast.enabled=true",
        "actor.fsdp_config.use_orig_params=false",
        "actor.fsdp_config.ignore_frozen_paligemma=true",
        "runner.val_check_interval=1",
    ],
)
def test_native_cfg_rejects_silent_precision_or_backend_drift(override):
    with initialize_config_dir(
        version_base="1.3", config_dir=str(ROOT / "examples/offline_rl/config")
    ):
        cfg = compose(config_name="cfg_rl_r1pro_native16", overrides=[override])
    with pytest.raises(ValueError):
        validate_native_cfg_training_config(cfg)


@pytest.mark.usefixtures("recipe_env")
@pytest.mark.parametrize(
    "stage,entry,config",
    [
        ("returns", "compute_returns.py", "recap_returns_r1pro_native16"),
        ("value", "train_value.py", "recap_value_r1pro_native16"),
        ("advantages", "compute_advantages.py", "recap_advantages_r1pro_native16"),
        ("cfg", "train_cfg.py", "cfg_rl_r1pro_native16"),
    ],
)
def test_native_launcher_preserves_arguments_and_python_failure(
    tmp_path, stage, entry, config
):
    from test_r1pro_training_collection import export_fixture

    from rlinf.utils.r1pro_training_collection import require_prepared_collection

    seed = export_fixture(tmp_path / "datasets", "r1")
    second = export_fixture(seed.parent, "r2", 2)
    for dataset in (seed, second):
        (dataset / "meta/returns_round_test.parquet").write_bytes(b"sidecar")
        (dataset / "meta/advantages_round_test.parquet").write_bytes(b"sidecar")
    fake = tmp_path / "fake python"
    fake.write_text(
        f"#!{sys.executable}\nimport json,sys,runpy\n"
        "if sys.argv[1].endswith('prepare_native16_collection.py'):\n"
        "    sys.argv=sys.argv[1:]\n"
        "    runpy.run_path(sys.argv[0],run_name='__main__')\n"
        "else:\n"
        "    print(json.dumps(sys.argv[1:]))\n"
        "    sys.exit(7)\n"
    )
    fake.chmod(0o755)
    env = dict(
        os.environ,
        RLINF_PYTHON=str(fake),
        RLINF_LOG_ROOT=str(tmp_path / "logs"),
        RLINF_NATIVE_DATASET_PATH=str(seed),
    )
    result = subprocess.run(
        [
            "bash",
            str(ROOT / "toolkits/recap_r1pro/run_native16_recap.sh"),
            stage,
            "--smoke",
            "+data.example='space value'",
        ],
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 7, result.stderr
    args = json.loads(result.stdout.strip().splitlines()[-1])
    assert any(arg.endswith(entry) for arg in args)
    assert args[args.index("--config-name") + 1] == config
    assert "+data.example='space value'" in args
    with initialize_config_dir(
        version_base="1.3", config_dir=str(ROOT / "examples/offline_rl/config")
    ):
        prepared = compose(
            config_name=config, overrides=args[args.index("--config-name") + 2 :]
        )
    require_prepared_collection(prepared, stage)
    assert [
        Path(entry.dataset_path).name for entry in prepared.data.train_data_paths
    ] == ["r1", "r2"]
    if stage in ("value", "cfg"):
        assert "runner.max_steps=1" in args
        assert "actor.optim.total_training_steps=1" in args
        assert "cluster.component_placement.actor=0" in args
        assert (
            prepared.runner.max_steps == prepared.actor.optim.total_training_steps == 1
        )
        assert prepared.actor.model.precision == "fp32"
