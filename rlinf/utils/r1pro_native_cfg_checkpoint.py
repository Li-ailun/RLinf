# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Portable native16 CFG identity and exact normalization-asset provenance."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from omegaconf import OmegaConf

SCHEMA = "rlinf.r1pro.native_cfg.v1"
ASSET_ID = "lixiang/stack_plates_and_cups_16d"
CONFIG_NAME = "pi05_r1pro_16d_delta"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_native_cfg_model_config(model_cfg) -> None:
    """Reject configuration drift before weights are allocated or cast."""
    required = {
        "model_type": "openpi_rlinf",
        "precision": "fp32",
        "action_dim": 16,
        "num_action_chunks": 50,
        "openpi.task": "cfg",
        "openpi.embed_dtype": "fp32",
        "openpi.config_name": CONFIG_NAME,
        "openpi.model_action_dim": 32,
        "openpi.max_token_len": 200,
        "openpi.discrete_state_input": True,
        "openpi.positive_only_conditional": True,
        "openpi.paligemma_variant": "gemma_2b",
        "openpi.action_expert_variant": "gemma_300m",
    }
    for key, expected in required.items():
        actual = OmegaConf.select(model_cfg, key)
        if actual != expected or (
            isinstance(expected, bool) and actual is not expected
        ):
            raise ValueError(
                f"Native R1 Pro CFG requires {key}={expected!r}, got {actual!r}"
            )
    if model_cfg.get("pi05", True) is not True or model_cfg.get("is_lora", False):
        raise ValueError("Native R1 Pro CFG requires Pi0.5 without LoRA")
    if model_cfg.openpi.get("use_rlt", False):
        raise ValueError("Native R1 Pro CFG does not use RLT")
    if model_cfg.openpi.get("guidance_type", "positive") not in (
        "positive",
        "no_guide",
    ):
        raise ValueError("Positive-only CFG does not support negative guidance")
    prob = float(model_cfg.openpi.get("unconditional_prob", 0.1))
    scale = float(model_cfg.openpi.get("cfgrl_guidance_scale", 1.0))
    if not 0.0 <= prob <= 1.0 or not math.isfinite(scale) or scale < 0:
        raise ValueError("Invalid native CFG dropout probability/guidance scale")
    _norm_stats_path(model_cfg)


def validate_native_cfg_training_config(cfg) -> None:
    validate_native_cfg_model_config(cfg.actor.model)
    fsdp = cfg.actor.fsdp_config
    for key in ("param_dtype", "reduce_dtype", "buffer_dtype"):
        if fsdp.mixed_precision.get(key) not in (None, "fp32"):
            raise ValueError(f"Native CFG requires FP32 FSDP {key}")
    if fsdp.amp_autocast.enabled or fsdp.grad_scaler.enabled:
        raise ValueError("Native CFG requires AMP and GradScaler disabled")
    if not fsdp.use_orig_params or fsdp.get("ignore_frozen_paligemma", False):
        raise ValueError(
            "Native CFG requires use_orig_params and no legacy HF exclusion"
        )
    if not fsdp.get("save_full_model_weights", True):
        raise ValueError("Native CFG deployment requires full model checkpoints")
    if cfg.runner.get("val_check_interval", -1) > 0:
        raise ValueError(
            "Native CFG worker has no validation dataset; set val_check_interval=-1"
        )


def _norm_stats_path(model_cfg) -> Path:
    options = model_cfg.get("openpi_data") or {}
    if set(options) - {"norm_stats_path"}:
        raise ValueError("Native CFG openpi_data only supports norm_stats_path")
    explicit = OmegaConf.select(model_cfg, "openpi_data.norm_stats_path")
    path = (
        Path(explicit) if explicit else Path(model_cfg.model_path) / ASSET_ID
    ).expanduser()
    # DataConfig loads the lexical file's parent/norm_stats.json. Reject aliases
    # before resolving symlinks so it cannot load a different sibling file.
    if path.is_file() and path.name != "norm_stats.json":
        raise ValueError("Native CFG stats file must be named norm_stats.json")
    path = path.resolve()
    if path.is_file():
        if path.name != "norm_stats.json":
            raise ValueError("Native CFG stats file must be named norm_stats.json")
        return path
    return path / "norm_stats.json"


def _validate_stats(path: Path) -> None:
    from openpi.shared import normalize
    from rlinf.models.embodiment.openpi.policies.r1pro_policy import (
        validate_native_16d_norm_stats,
    )

    stats = normalize.deserialize_json(path.read_text())
    if not stats:
        raise ValueError("Native CFG checkpoint requires state/action norm stats")
    validate_native_16d_norm_stats(
        stats, use_quantiles=True, required_keys=("state", "actions")
    )


def dataset_fingerprints(data_cfg) -> list[dict]:
    """Fingerprint numeric behavior and sidecars, without rereading large videos."""
    from rlinf.data.storage.lerobot import resolve_lerobot_dataset_root

    result = []
    tag = data_cfg.get("advantage_tag")
    for entry in data_cfg.get("train_data_paths", []):
        root = resolve_lerobot_dataset_root(entry.dataset_path)
        names = [
            "meta/info.json",
            "meta/recap_provenance.json",
            "meta/recap_temporal_stitch.jsonl",
            f"meta/advantages_{tag}.parquet" if tag else "meta/advantages.parquet",
        ]
        names += [
            name
            for name in (
                "meta/tasks.jsonl",
                "meta/episodes.jsonl",
                "meta/episodes_stats.jsonl",
                "meta/stats.json",
            )
            if (root / name).is_file()
        ]
        names += [
            str(path.relative_to(root))
            for path in sorted((root / "data").rglob("*.parquet"))
        ]
        result.append(
            {
                "dataset_path": str(root),
                "files": {name: sha256_file(root / name) for name in names},
            }
        )
    return result


def validate_native_cfg_initialization(model_cfg) -> None:
    """A new round may change labels, but not the source model's normalization."""
    from rlinf.models.embodiment.openpi_rlinf.utils.rlt_utils import (
        resolve_full_weights,
        resolve_model_safetensors,
    )

    model_path = Path(model_cfg.model_path).expanduser()
    source = _norm_stats_path(model_cfg)
    _validate_stats(source)
    try:
        native_cfg_actor_dir(model_path)
    except FileNotFoundError:
        # First-round converted bases use <asset_id>; SFT can bundle assets
        # under assets/<asset_id> alongside its model_state_dict directory.
        weights = (
            resolve_full_weights(model_path)
            or resolve_model_safetensors(model_path)
            or model_path
        )
        source_digest = sha256_file(source)
        # A symlink can separate the selected bundle from the weight store.
        # An authoritative asset at either location must match the input.
        for path in dict.fromkeys((weights.absolute(), weights.resolve())):
            root = path.parent if path.is_file() else path
            if root.name == "model_state_dict":
                root = root.parent
            for directory in (root, root / "assets"):
                bundled = directory / ASSET_ID / "norm_stats.json"
                if (bundled.exists() or bundled.is_symlink()) and sha256_file(
                    bundled
                ) != source_digest:
                    raise ValueError(
                        "Native CFG initialization norm stats differ from base/SFT"
                    )
        return  # Compatible external-only SFT when neither asset is bundled.
    previous = load_native_cfg_metadata(model_path)
    selected = resolve_full_weights(model_path)
    if (
        selected is None
        or selected.resolve()
        != _consolidated_weights(Path(previous.model_path)).resolve()
    ):
        raise ValueError("Native CFG initialization must select the manifest weights")
    if sha256_file(source) != sha256_file(Path(previous.openpi_data.norm_stats_path)):
        raise ValueError("Native CFG initialization norm stats differ from checkpoint")


def capture_native_cfg_training_inputs(model_cfg, data_cfg) -> dict:
    return {
        "norm_stats_sha256": sha256_file(_norm_stats_path(model_cfg)),
        "datasets": dataset_fingerprints(data_cfg),
    }


def validate_native_cfg_training_inputs(model_cfg, data_cfg, expected: dict) -> None:
    if capture_native_cfg_training_inputs(model_cfg, data_cfg) != expected:
        raise ValueError("Native CFG training data/norm stats changed after loading")


def _consolidated_weights(actor: Path) -> Path:
    """Resolve the same file as the native factory, confined to this actor."""
    from rlinf.models.embodiment.openpi_rlinf.utils.rlt_utils import (
        resolve_full_weights,
    )

    weights = resolve_full_weights(actor)
    if weights is None or not weights.is_file():
        raise FileNotFoundError(f"Native CFG full_weights.pt missing at {actor}")
    if not weights.resolve().is_relative_to(actor):
        raise ValueError("Native CFG full weights must be inside the checkpoint")
    return weights


def save_native_cfg_metadata(
    actor_dir: Path, model_cfg, data_cfg, *, expected_inputs=None, optim_cfg=None
) -> None:
    """Bundle exact normalization bytes and a resolved model/data manifest."""
    validate_native_cfg_model_config(model_cfg)
    source = _norm_stats_path(model_cfg)
    _validate_stats(source)
    if expected_inputs is not None:
        validate_native_cfg_training_inputs(model_cfg, data_cfg, expected_inputs)
    actor_dir = Path(actor_dir).resolve()
    weights = _consolidated_weights(actor_dir)
    weights_digest = sha256_file(weights)
    relative_asset = f"assets/{ASSET_ID}/norm_stats.json"
    target = actor_dir / relative_asset
    target.parent.mkdir(parents=True, exist_ok=True)
    # Source may be this same file when continuing from a previous CFG round.
    payload = source.read_bytes()
    if (
        expected_inputs is not None
        and hashlib.sha256(payload).hexdigest() != expected_inputs["norm_stats_sha256"]
    ):
        raise ValueError("Native CFG norm stats changed during checkpoint save")
    target.write_bytes(payload)
    model_dict = OmegaConf.to_container(model_cfg, resolve=True)
    model_dict["openpi_data"] = {"norm_stats_path": relative_asset}
    manifest = {
        "schema": SCHEMA,
        "action_layout": "r1pro_16d_left_first",
        "full_weights_path": weights.relative_to(actor_dir).as_posix(),
        "full_weights_sha256": weights_digest,
        "model_config": model_dict,
        "norm_stats_path": relative_asset,
        "norm_stats_sha256": hashlib.sha256(payload).hexdigest(),
        "data_config": OmegaConf.to_container(data_cfg, resolve=True),
        "optim_config": OmegaConf.to_container(optim_cfg, resolve=True)
        if optim_cfg is not None
        else None,  # Deployment-only exports have no training state to resume.
        "datasets": expected_inputs["datasets"]
        if expected_inputs is not None
        else dataset_fingerprints(data_cfg),
    }
    path = actor_dir / "native_cfg.json"
    temporary = actor_dir / "native_cfg.json.tmp"
    temporary.write_text(
        json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8"
    )
    temporary.replace(path)


def native_cfg_actor_dir(checkpoint_dir: Path) -> Path:
    selected = Path(checkpoint_dir).expanduser().absolute()
    # Check the lexical checkpoint before following a weight-file symlink.
    # Otherwise an escaping link can hide the manifest during initialization.
    for path in dict.fromkeys((selected, selected.resolve())):
        if path.is_file() or (path.is_symlink() and not path.is_dir()):
            path = path.parent
        candidates = [path, path / "actor"]
        if path.name == "model_state_dict":
            candidates.append(path.parent)
        for candidate in candidates:
            if (candidate / "native_cfg.json").is_file():
                return candidate.resolve()
    raise FileNotFoundError(f"No trained native CFG manifest found at {checkpoint_dir}")


def load_native_cfg_metadata(checkpoint_dir: Path):
    """Return a portable, validated native model config ready for the factory."""
    actor = native_cfg_actor_dir(checkpoint_dir)
    manifest = json.loads((actor / "native_cfg.json").read_text())
    if (
        manifest.get("schema") != SCHEMA
        or manifest.get("action_layout") != "r1pro_16d_left_first"
    ):
        raise ValueError("Invalid native CFG schema/action layout")
    cfg = OmegaConf.create(manifest["model_config"])
    expected_asset = f"assets/{ASSET_ID}/norm_stats.json"
    if (
        manifest.get("norm_stats_path") != expected_asset
        or OmegaConf.select(cfg, "openpi_data.norm_stats_path") != expected_asset
    ):
        raise ValueError(
            "Native CFG manifest must identify its canonical bundled norm stats"
        )
    validate_native_cfg_model_config(cfg)
    stats = (actor / manifest["norm_stats_path"]).resolve()
    if not stats.is_relative_to(actor) or not stats.is_file():
        raise ValueError("Native CFG normalization asset must be inside its checkpoint")
    if stats.name != "norm_stats.json":
        raise ValueError("Native CFG bundled stats must resolve to norm_stats.json")
    if sha256_file(stats) != manifest["norm_stats_sha256"]:
        raise ValueError("Native CFG norm stats SHA256 mismatch")
    _validate_stats(stats)
    weights = _consolidated_weights(actor)
    if manifest.get("full_weights_path") != weights.relative_to(actor).as_posix():
        raise ValueError(
            "Native CFG manifest full weights path does not match checkpoint"
        )
    selected = Path(checkpoint_dir).expanduser().resolve()
    if selected.is_file() and selected != weights.resolve():
        raise ValueError(
            "Explicit native CFG file must be the checkpoint full_weights.pt"
        )
    if sha256_file(weights) != manifest.get("full_weights_sha256"):
        raise ValueError("Native CFG full weights SHA256 mismatch")
    cfg.model_path = str(actor)
    cfg.openpi_data = {"norm_stats_path": str(stats)}
    return cfg


def validate_native_cfg_resume(
    checkpoint_dir: Path, model_cfg, data_cfg, optim_cfg
) -> None:
    """Same-run resume must not silently switch labels, behavior or normalization."""
    actor = native_cfg_actor_dir(checkpoint_dir)
    restored = load_native_cfg_metadata(checkpoint_dir)
    manifest = json.loads((actor / "native_cfg.json").read_text())
    if optim_cfg is None or manifest.get("optim_config") != OmegaConf.to_container(
        optim_cfg, resolve=True
    ):
        raise ValueError("Resume optimizer/scheduler recipe differs from checkpoint")
    if sha256_file(_norm_stats_path(model_cfg)) != manifest["norm_stats_sha256"]:
        raise ValueError(
            "Resume norm stats differ from the saved native CFG checkpoint"
        )
    previous = OmegaConf.to_container(restored, resolve=True)
    current = OmegaConf.to_container(model_cfg, resolve=True)
    for config in (previous, current):
        config.pop("model_path", None)
        config.pop("openpi_data", None)
    if previous != current:
        raise ValueError(
            "Resume model/CFG routing configuration differs from checkpoint"
        )
    if manifest["data_config"] != OmegaConf.to_container(data_cfg, resolve=True):
        raise ValueError(
            "Resume dataset/tag/sampling configuration differs from checkpoint"
        )
    if manifest["datasets"] != dataset_fingerprints(data_cfg):
        raise ValueError("Resume dataset/sidecar contents changed since checkpoint")


def _batch_contract(worker) -> dict:
    return {
        "world_size": worker._world_size,
        "micro_batch_size": worker.cfg.actor.micro_batch_size,
        "global_batch_size": worker.cfg.actor.global_batch_size,
    }


def save_native_cfg_cursor(worker, actor_dir: Path, *, step: int) -> None:
    """Keep each rank's data position and random streams beside the DCP state."""
    import random

    import numpy as np
    import torch

    numpy_state = np.random.get_state()
    state = {
        "epoch": worker._data_epoch,
        "offset": worker._data_iter_offset,
        "step": step,
        "batch_contract": _batch_contract(worker),
        "python_rng": random.getstate(),
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    torch.save(state, Path(actor_dir) / f"native_cfg_cursor_rank_{worker._rank}.pt")


def restore_native_cfg_cursor(worker, actor_dir: Path) -> None:
    """Recreate/skips batches first, then restore model/augmentation RNG streams."""
    import random

    import numpy as np
    import torch

    state = torch.load(
        Path(actor_dir) / f"native_cfg_cursor_rank_{worker._rank}.pt",
        map_location="cpu",
        weights_only=True,
    )
    if state["batch_contract"] != _batch_contract(worker):
        raise ValueError("Native CFG resume batch/world size differs from checkpoint")
    epoch, offset = int(state["epoch"]), int(state["offset"])
    if epoch < 0 or not 0 <= offset <= len(worker.data_loader):
        raise ValueError("Invalid native CFG data cursor")
    worker._data_epoch = epoch
    worker._current_epoch = epoch
    worker._data_iter_offset = offset
    worker.data_loader.set_epoch(epoch)
    worker.data_iter = iter(worker.data_loader)
    for _ in range(offset):
        next(worker.data_iter)
    worker.global_step = int(state["step"])
    worker.optimizer_steps = int(state["step"])
    random.setstate(state["python_rng"])
    np_state = state["numpy_rng"]
    np.random.set_state(
        (np_state[0], np.asarray(np_state[1], dtype=np.uint32), *np_state[2:])
    )
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"]:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
