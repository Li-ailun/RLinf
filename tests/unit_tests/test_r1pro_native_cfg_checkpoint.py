# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Checkpoint assets are portable, typed, and bound to training provenance."""

import hashlib
import importlib
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from test_r1pro_dual_interface_data import _identity_stats


def _api():
    return importlib.import_module("rlinf.utils.r1pro_native_cfg_checkpoint")


def _model_cfg(tmp_path):
    path = tmp_path / "original/norm_stats.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"norm_stats": _identity_stats(16)}))
    model = OmegaConf.load(
        Path(__file__).resolve().parents[2]
        / "examples/embodiment/config/model/pi0_5_r1pro_16d_fp32_sft.yaml"
    )
    model.model_path = str(tmp_path / "base")
    model.openpi.task = "cfg"
    model.openpi.positive_only_conditional = True
    model.openpi.unconditional_prob = 0.1
    model.openpi.guidance_type = "positive"
    model.openpi.cfgrl_guidance_scale = 1.0
    model.openpi_data = {"norm_stats_path": str(path)}
    return model, path


def test_native_cfg_checkpoint_assets_survive_source_removal(tmp_path):
    api = _api()
    model, original = _model_cfg(tmp_path)
    actor = tmp_path / "global_step_1/actor"
    weights = actor / "model_state_dict/full_weights.pt"
    weights.parent.mkdir(parents=True)
    torch.save({"model.action_in_proj.weight": torch.ones(2, 2)}, weights)
    # This tests the asset/provenance layer; full model coverage is tested in the model loader.
    api.save_native_cfg_metadata(
        actor, model, OmegaConf.create({"train_data_paths": []})
    )
    manifest = json.loads((actor / "native_cfg.json").read_text())
    assert manifest["full_weights_path"] == "model_state_dict/full_weights.pt"
    assert (
        manifest["full_weights_sha256"]
        == hashlib.sha256(weights.read_bytes()).hexdigest()
    )
    original.unlink()
    for selected in (actor, actor.parent, weights):
        restored = api.load_native_cfg_metadata(selected)
        assert restored.model_path == str(actor)
        assert restored.openpi.task == "cfg"
        asset = Path(restored.openpi_data.norm_stats_path)
        assert asset.is_relative_to(actor)
        assert (
            json.loads(asset.read_text())["norm_stats"]["state"]["mean"] == [0.0] * 16
        )
    assert model.model_path == str(tmp_path / "base")
    assert model.openpi_data.norm_stats_path == str(original)


@pytest.mark.parametrize(
    "bad",
    [
        "stats_hash",
        "dtype",
        "layout",
        "horizon",
        "escape",
        "no_weights",
        "noncanonical_asset",
    ],
)
def test_native_cfg_checkpoint_refuses_conflicting_identity(tmp_path, bad):
    api = _api()
    model, _ = _model_cfg(tmp_path)
    actor = tmp_path / "actor"
    actor.mkdir()
    torch.save(
        {"model.action_in_proj.weight": torch.ones(2, 2)}, actor / "full_weights.pt"
    )
    api.save_native_cfg_metadata(
        actor, model, OmegaConf.create({"train_data_paths": []})
    )
    path = actor / "native_cfg.json"
    meta = json.loads(path.read_text())
    if bad == "stats_hash":
        (actor / meta["norm_stats_path"]).write_text("{}")
    elif bad == "dtype":
        meta["model_config"]["precision"] = "bf16"
    elif bad == "layout":
        meta["action_layout"] = "r1pro_20d_right_first"
    elif bad == "horizon":
        meta["model_config"]["num_action_chunks"] = 20
    elif bad == "escape":
        meta["norm_stats_path"] = "../outside.json"
    elif bad == "noncanonical_asset":
        alternate = (actor / meta["norm_stats_path"]).with_name("other.json")
        alternate.write_bytes((actor / meta["norm_stats_path"]).read_bytes())
        meta["norm_stats_path"] = str(alternate.relative_to(actor))
    else:
        (actor / "full_weights.pt").unlink()
    path.write_text(json.dumps(meta))
    with pytest.raises((ValueError, FileNotFoundError)):
        api.load_native_cfg_metadata(actor)


def test_plain_base_is_not_a_trained_cfg_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError):
        _api().load_native_cfg_metadata(tmp_path)


def test_native_resume_restores_sample_cursor_and_random_streams(tmp_path):
    api = _api()
    from rlinf.data.datasets.recap.cfg_model import CFGDataLoaderImpl

    batches = [
        {
            "image": {},
            "state": torch.tensor([[i]]),
            "actions": torch.zeros(1, 50, 32),
            "advantage": torch.tensor([True]),
        }
        for i in range(4)
    ]
    cfg = OmegaConf.create({"actor": {"micro_batch_size": 1, "global_batch_size": 2}})
    worker = SimpleNamespace(
        cfg=cfg,
        _rank=0,
        _world_size=1,
        _data_epoch=0,
        _data_iter_offset=2,
        global_step=3,
        data_loader=CFGDataLoaderImpl(None, batches, native=True),
    )
    worker.data_iter = iter(worker.data_loader)
    next(worker.data_iter)
    next(worker.data_iter)
    torch.manual_seed(42)
    np.random.seed(43)
    random.seed(44)
    api.save_native_cfg_cursor(worker, tmp_path, step=3)
    expected = (torch.rand(3), np.random.rand(3), random.random())
    next(worker.data_iter)
    api.restore_native_cfg_cursor(worker, tmp_path)
    assert next(worker.data_iter)[0]["state"].item() == 2
    assert torch.equal(torch.rand(3), expected[0])
    np.testing.assert_array_equal(np.random.rand(3), expected[1])
    assert random.random() == expected[2]
    worker.cfg.actor.global_batch_size = 4
    with pytest.raises(ValueError, match="batch|world"):
        api.restore_native_cfg_cursor(worker, tmp_path)


def test_native_worker_save_bundles_metadata_and_cursor(tmp_path, monkeypatch):
    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
    from rlinf.workers.sft.fsdp_cfg_worker import FSDPCfgWorker

    model, _ = _model_cfg(tmp_path)
    cfg = OmegaConf.create(
        {
            "actor": {
                "model": model,
                "micro_batch_size": 1,
                "global_batch_size": 1,
                "optim": {
                    "lr_scheduler": "cosine",
                    "total_training_steps": "${runner.max_steps}",
                },
            },
            "runner": {"max_steps": 20},
            "data": {"train_data_paths": []},
        }
    )
    worker = object.__new__(FSDPCfgWorker)
    worker.cfg = cfg
    worker._rank, worker._world_size = 0, 1
    worker._data_epoch, worker._data_iter_offset = 2, 7
    worker._native_cfg_training_inputs = _api().capture_native_cfg_training_inputs(
        model, cfg.data
    )

    def save_tensor_state(self, path, step=0):
        Path(path).mkdir()
        torch.save({"model.weight": torch.ones(1)}, Path(path) / "full_weights.pt")

    # Only the actual distributed checkpoint backend is replaced; test the real worker hook.
    monkeypatch.setattr(FSDPModelManager, "save_checkpoint", save_tensor_state)
    actor = tmp_path / "actor"
    worker.save_checkpoint(str(actor), step=8)
    restored = _api().load_native_cfg_metadata(actor)
    assert restored.openpi.task == "cfg"
    state = torch.load(actor / "native_cfg_cursor_rank_0.pt", weights_only=True)
    assert state["epoch"] == 2 and state["offset"] == 7 and state["step"] == 8
    # LambdaLR rebuilds its callable from the live, resolved recipe. Reject
    # a changed horizon before asking the distributed backend to restore.
    worker.cfg.runner.max_steps = 40

    def unexpected_dcp_load(*args):
        pytest.fail("mismatched optimizer recipe reached DCP load")

    monkeypatch.setattr(FSDPModelManager, "load_checkpoint", unexpected_dcp_load)
    with pytest.raises(ValueError, match="optimizer"):
        worker.load_checkpoint(str(actor))


@pytest.mark.parametrize(
    "change", [None, "stats", "routing", "tag", "sidecar", "tasks", "episodes"]
)
def test_resume_binds_config_assets_and_numeric_data(tmp_path, change):
    api = _api()
    model, source = _model_cfg(tmp_path)
    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    # Fingerprinting tests need bytes, not model/data loading; the real LeRobot
    # contract is separately covered by test_r1pro_native_cfg_data.py.
    for name in (
        "info.json",
        "recap_provenance.json",
        "recap_temporal_stitch.jsonl",
        "tasks.jsonl",
        "episodes.jsonl",
    ):
        (root / "meta" / name).write_text("{}")
    sidecar = root / "meta/advantages_test.parquet"
    sidecar.write_bytes(b"labels")
    (root / "data/chunk-000/episode_000000.parquet").write_bytes(b"behavior")
    data = OmegaConf.create(
        {
            "advantage_tag": "test",
            "train_data_paths": [{"dataset_path": str(root), "type": "rollout"}],
        }
    )
    actor = tmp_path / "actor"
    actor.mkdir()
    torch.save({"model.weight": torch.ones(1)}, actor / "full_weights.pt")
    optim = OmegaConf.create({"lr_scheduler": "cosine"})
    api.save_native_cfg_metadata(actor, model, data, optim_cfg=optim)
    if change == "stats":
        source.write_text(source.read_text() + "\n")
    elif change == "routing":
        model.openpi.unconditional_prob = 0.2
    elif change == "tag":
        data.advantage_tag = "other"
    elif change == "sidecar":
        sidecar.write_bytes(b"changed labels")
    elif change in ("tasks", "episodes"):
        (root / "meta" / f"{change}.jsonl").write_text("changed metadata")
    if change is None:
        api.validate_native_cfg_resume(actor, model, data, optim)
    else:
        with pytest.raises(ValueError, match="Resume"):
            api.validate_native_cfg_resume(actor, model, data, optim)


def test_native_step_notification_does_not_reset_restored_cursor():
    from rlinf.workers.sft.fsdp_cfg_worker import FSDPCfgWorker

    worker = object.__new__(FSDPCfgWorker)
    worker.cfg = OmegaConf.create(
        {
            "actor": {
                "model": {"model_type": "openpi_rlinf", "openpi": {"task": "cfg"}},
                "global_batch_size": 8,
                "micro_batch_size": 1,
            }
        }
    )
    worker._world_size = 1
    worker.model = SimpleNamespace()
    worker._data_epoch = worker._current_epoch = 0
    worker._data_iter_offset = 8
    worker.data_iter = iter(["remaining frame"])
    original_iterator = worker.data_iter
    from rlinf.data.datasets.recap.cfg_model import CFGDataLoaderImpl

    worker.data_loader = CFGDataLoaderImpl(None, list(range(9)), native=True)
    # One update consumes 8 of 9 batches. A step notification must not derive
    # a new data epoch and discard batch 9 (including immediately after resume).
    worker.set_global_step(1)
    assert worker.data_iter is original_iterator
    assert worker._data_epoch == 0 and worker._data_iter_offset == 8


def test_next_round_initialization_reuses_checkpoint_norm_stats(tmp_path):
    api = _api()
    model, source = _model_cfg(tmp_path)
    actor = tmp_path / "actor"
    actor.mkdir()
    torch.save({"model.weight": torch.ones(1)}, actor / "full_weights.pt")
    api.save_native_cfg_metadata(
        actor, model, OmegaConf.create({"train_data_paths": []})
    )
    model.model_path = str(actor)
    api.validate_native_cfg_initialization(model)
    source.write_text(source.read_text() + "\n")
    with pytest.raises(ValueError, match="norm stats"):
        api.validate_native_cfg_initialization(model)


@pytest.mark.parametrize(
    "relative_weights,asset_prefix,direct",
    [
        ("model.safetensors", "", False),
        ("model.safetensors", "", True),
        ("actor/model_state_dict/full_weights.pt", "actor/assets", True),
        ("actor/model_state_dict/full_weights.pt", "actor/assets", False),
    ],
)
def test_first_round_uses_exact_bundled_stats(
    tmp_path, relative_weights, asset_prefix, direct
):
    api = _api()
    model, supplied = _model_cfg(tmp_path)
    base = Path(model.model_path)
    weights = base / relative_weights
    weights.parent.mkdir(parents=True)
    weights.touch()  # Initialization inspects provenance, not tensors.
    model.model_path = str(weights if direct else base)
    api.validate_native_cfg_initialization(model)  # External-only compatible SFT.
    bundled = base / asset_prefix / api.ASSET_ID / "norm_stats.json"
    bundled.parent.mkdir(parents=True)
    bundled.write_bytes(supplied.read_bytes())
    api.validate_native_cfg_initialization(model)  # Separate identical copy.
    stats = json.loads(supplied.read_text())
    stats["norm_stats"]["state"]["mean"][0] = 2.0
    supplied.write_text(json.dumps(stats))
    with pytest.raises(ValueError, match="norm stats"):
        api.validate_native_cfg_initialization(model)


def test_no_manifest_published_without_consolidated_weights(tmp_path):
    api = _api()
    model, _ = _model_cfg(tmp_path)
    actor = tmp_path / "actor"
    actor.mkdir()
    with pytest.raises(FileNotFoundError, match="full_weights.pt"):
        api.save_native_cfg_metadata(actor, model, OmegaConf.create({}))
    assert not (actor / "native_cfg.json").exists()


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("different", ["base", "store"])
def test_symlinked_base_checks_both_bundles(tmp_path, direct, different):
    api = _api()
    model, supplied = _model_cfg(tmp_path)
    base, store = Path(model.model_path), tmp_path / "store"
    base.mkdir()
    store.mkdir()
    (store / "model.safetensors").touch()
    weight_link = base / "model.safetensors"
    weight_link.symlink_to(store / "model.safetensors")
    model.model_path = str(weight_link if direct else base)
    for root, prefix in ((base, ""), (store, "assets")):
        bundled = root / prefix / api.ASSET_ID / "norm_stats.json"
        bundled.parent.mkdir(parents=True)
        stats = json.loads(supplied.read_text())
        if root.name == different:
            stats["norm_stats"]["state"]["mean"][0] = 2.0
        bundled.write_text(json.dumps(stats))
    with pytest.raises(ValueError, match="norm stats"):
        api.validate_native_cfg_initialization(model)


@pytest.mark.parametrize("consumer", ["deployment", "warmstart", "resume"])
@pytest.mark.parametrize("change", ["other_round", "symlink_escape", "wrong_file"])
def test_consumers_reject_wrong_consolidated_weights(tmp_path, consumer, change):
    api = _api()
    model, _ = _model_cfg(tmp_path)
    data = OmegaConf.create({"train_data_paths": []})
    actor = tmp_path / "actor"
    weights = actor / "model_state_dict/full_weights.pt"
    weights.parent.mkdir(parents=True)
    torch.save({"model.weight": torch.ones(2, 2)}, weights)
    optim = OmegaConf.create({"lr_scheduler": "cosine"})
    api.save_native_cfg_metadata(actor, model, data, optim_cfg=optim)
    selected = weights
    if change == "other_round":
        torch.save({"model.weight": torch.zeros(2, 2)}, weights)
    elif change == "symlink_escape":
        external = tmp_path / "full_weights.pt"
        weights.rename(external)
        weights.symlink_to(external)
    else:
        selected = weights.with_name("wrong.pt")
        selected.write_bytes(weights.read_bytes())
    with pytest.raises(ValueError, match="weights|checkpoint"):
        if consumer == "deployment":
            api.load_native_cfg_metadata(selected)
        elif consumer == "warmstart":
            model.model_path = str(selected)
            api.validate_native_cfg_initialization(model)
        else:
            api.validate_native_cfg_resume(selected, model, data, optim)


@pytest.mark.parametrize(
    "field,value",
    [
        ("full_weights_path", None),
        ("full_weights_path", "../full_weights.pt"),
        ("full_weights_sha256", None),
    ],
)
def test_manifest_requires_confined_weight_identity(tmp_path, field, value):
    api = _api()
    model, _ = _model_cfg(tmp_path)
    actor = tmp_path / "actor"
    actor.mkdir()
    (actor / "full_weights.pt").write_bytes(b"actual file")
    api.save_native_cfg_metadata(actor, model, OmegaConf.create({}))
    path = actor / "native_cfg.json"
    manifest = json.loads(path.read_text())
    if value is None:
        manifest.pop(field, None)
    else:
        manifest[field] = value
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="weights"):
        api.load_native_cfg_metadata(actor)


def test_warmstart_checks_weights_factory_would_select_from_step_dir(tmp_path):
    api = _api()
    model, _ = _model_cfg(tmp_path)
    step = tmp_path / "global_step_2"
    actor = step / "actor"
    actor.mkdir(parents=True)
    # A flat actor is portable for deployment, but get_model(step) would
    # select the unrelated file at step/full_weights.pt in this layout.
    (actor / "full_weights.pt").write_bytes(b"trained actor")
    (step / "full_weights.pt").write_bytes(b"unrelated round")
    api.save_native_cfg_metadata(actor, model, OmegaConf.create({}))
    model.model_path = str(step)
    with pytest.raises(ValueError, match="weights"):
        api.validate_native_cfg_initialization(model)


@pytest.mark.parametrize("bad", ["extra_transform", "other_filename", "wrong_file"])
def test_checkpoint_disallows_ambiguous_transform_and_file_selection(tmp_path, bad):
    api = _api()
    model, source = _model_cfg(tmp_path)
    actor = tmp_path / "actor"
    actor.mkdir()
    torch.save({"model.weight": torch.ones(1)}, actor / "full_weights.pt")
    if bad == "extra_transform":
        model.openpi_data.use_delta_joint_actions = False
    elif bad == "other_filename":
        other = source.with_name("other.json")
        other.write_bytes(source.read_bytes())
        model.openpi_data.norm_stats_path = str(other)
    else:
        api.save_native_cfg_metadata(
            actor, model, OmegaConf.create({"train_data_paths": []})
        )
        with pytest.raises(ValueError):
            api.load_native_cfg_metadata(actor / "native_cfg.json")
        return
    with pytest.raises(ValueError):
        api.save_native_cfg_metadata(
            actor, model, OmegaConf.create({"train_data_paths": []})
        )


def test_worker_refuses_save_after_loaded_stats_change(tmp_path, monkeypatch):
    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
    from rlinf.workers.sft.fsdp_cfg_worker import FSDPCfgWorker

    api = _api()
    model, source = _model_cfg(tmp_path)
    data = OmegaConf.create({"train_data_paths": []})
    worker = object.__new__(FSDPCfgWorker)
    worker.cfg = OmegaConf.create({"actor": {"model": model}, "data": data})
    worker._rank = 0
    worker._native_cfg_training_inputs = api.capture_native_cfg_training_inputs(
        model, data
    )
    saved = []
    monkeypatch.setattr(
        FSDPModelManager, "save_checkpoint", lambda *args: saved.append(True)
    )
    source.write_text(source.read_text() + "\n")
    with pytest.raises(ValueError, match="changed"):
        worker.save_checkpoint(str(tmp_path / "actor"), step=1)
    assert not saved


def test_stats_alias_cannot_disagree_with_dataconfig_directory_lookup(tmp_path):
    model, first = _model_cfg(tmp_path)
    second = tmp_path / "different/norm_stats.json"
    second.parent.mkdir()
    stats = json.loads(first.read_text())
    stats["norm_stats"]["state"]["mean"] = [1.0] * 16
    second.write_text(json.dumps(stats))
    alias = first.with_name("alias.json")
    alias.symlink_to(second)
    model.openpi_data.norm_stats_path = str(alias)
    with pytest.raises(ValueError, match="norm_stats.json"):
        _api().validate_native_cfg_initialization(model)
