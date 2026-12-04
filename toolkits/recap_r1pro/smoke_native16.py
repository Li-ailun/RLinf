# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Offline native16 FP32 inference/RTC and projection-gradient smoke. No ROS IO.

The model is never saved. SFT updates only its input/output projections in memory;
this is a gradient-chain check, not a full fine-tuning or CFG training benchmark.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ASSET_ID = "lixiang/stack_plates_and_cups_16d"


def main() -> None:
    if not __debug__:
        raise RuntimeError(
            "The smoke verifier requires Python assertions; do not use -O/PYTHONOPTIMIZE"
        )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "checkpoints/openpi/pi05-r1pro-16d-fp32-7000",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dataset",
        type=Path,
        help="Optional existing native16 LeRobot dataset, read-only SFT input",
    )
    args = parser.parse_args()
    if args.dataset is not None and not (args.dataset / "meta/info.json").is_file():
        raise FileNotFoundError(
            f"Local LeRobot dataset metadata not found: {args.dataset}"
        )
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite report: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # Read an already-cached tokenizer; keep all cache writes below report root.
    cache_source = Path(os.getenv("OPENPI_DATA_HOME", "~/.cache/openpi")).expanduser()
    tokenizer = cache_source / "big_vision/paligemma_tokenizer.model"
    if not tokenizer.is_file():
        raise FileNotFoundError(f"Offline tokenizer required: {tokenizer}")
    cache = args.output.parent / "cache"
    token_dest = cache / "openpi/big_vision/paligemma_tokenizer.model"
    token_dest.parent.mkdir(parents=True, exist_ok=True)
    if tokenizer.resolve() != token_dest.resolve():
        shutil.copyfile(tokenizer, token_dest)
    os.environ["OPENPI_DATA_HOME"] = str(cache / "openpi")
    os.environ["HF_DATASETS_CACHE"] = str(cache / "datasets")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(cache / "inductor")

    import torch
    from omegaconf import OmegaConf

    from myscripts.inference_tools.serve_r1pro_policy import build_policy, parse_args
    from rlinf.models.embodiment.openpi_rlinf.r1pro_policy_adapter import (
        _batched_observation,
    )
    from rlinf.models.embodiment.openpi_rlinf.sft_action_model import (
        OpenPiPytorchSFTActionModel,
    )

    torch.set_num_threads(8)
    if torch.device(args.device).type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            "This real FP32 checkpoint smoke requires an available CUDA GPU"
        )
    torch.cuda.set_device(torch.device(args.device))
    torch.manual_seed(1729)
    np.random.seed(1729)
    server_args = parse_args(
        [
            "--backend",
            "native16",
            "--checkpoint-dir",
            str(args.checkpoint),
            "--assets-dir",
            str(args.checkpoint),
            "--device",
            args.device,
        ]
    )
    started = time.monotonic()
    policy = build_policy(server_args)
    report = {
        "checkpoint": str(args.checkpoint),
        "metadata": policy.metadata,
        "load_seconds": time.monotonic() - started,
        "torch": torch.__version__,
    }
    assert policy.metadata["tf32"] is False
    stats = json.loads((args.checkpoint / ASSET_ID / "norm_stats.json").read_text())[
        "norm_stats"
    ]
    state = (
        (np.array(stats["state"]["q01"]) + np.array(stats["state"]["q99"])) / 2
    ).astype(np.float32)
    obs = {
        "images": {
            name: np.full((224, 224, 3), value, np.uint8)
            for name, value in (
                ("cam_high", 80),
                ("cam_left_wrist", 100),
                ("cam_right_wrist", 120),
            )
        },
        "state": state,
        "prompt": "stack the plates and cups",
    }
    noise = np.random.default_rng(1729).standard_normal((50, 32)).astype(np.float32)
    timings = []
    plain = None
    for label in ("plain_first", "plain_repeat", "rtc_first", "rtc_repeat"):
        request = dict(obs)
        if label.startswith("rtc"):
            assert plain is not None
            request["rtc"] = {
                "enabled": True,
                "prev_chunk_left_over": plain[16:].copy(),
                "prev_chunk_left_over_length": 34,
                "inference_delay": 4,
                "execution_horizon": 10,
                "max_guidance_weight": 10.0,
            }
        torch.cuda.synchronize()
        started = time.monotonic()
        result = policy.infer(request, noise=noise)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - started
        assert (
            result["actions"].shape == (50, 16) and np.isfinite(result["actions"]).all()
        )
        if label == "plain_first":
            plain = result["actions"].copy()
        elif label == "plain_repeat":
            np.testing.assert_array_equal(plain, result["actions"])
        timings.append(
            {"request": label, "wall_seconds": elapsed, **result["policy_timing"]}
        )
        print(json.dumps(timings[-1]), flush=True)
    report["inference"] = timings

    wrapper = policy._model
    if args.dataset is not None:
        from rlinf.data.datasets.openpi_rlinf import build_openpi_rlinf_sft_dataloader

        model_cfg = OmegaConf.load(
            ROOT / "examples/embodiment/config/model/pi0_5_r1pro_16d_fp32_sft.yaml"
        )
        model_cfg.model_path = str(args.checkpoint)
        model_cfg.openpi_data = {
            "norm_stats_path": str(args.checkpoint / ASSET_ID / "norm_stats.json")
        }
        cfg = OmegaConf.create(
            {
                "data": {"num_workers": 0},
                "actor": {"micro_batch_size": 1, "model": model_cfg},
            }
        )
        loader, _ = build_openpi_rlinf_sft_dataloader(
            cfg, 1, 0, args.dataset, eval_dataset=True
        )
        batch = next(iter(loader))
    else:
        inputs = _batched_observation(obs)
        inputs["actions"] = np.broadcast_to(state, (1, 50, 16)).copy()
        inputs["actions"][..., :7] += 0.01
        inputs["actions"][..., 8:15] += 0.01
        transformed = wrapper.input_transform(inputs)
        batch = (
            wrapper._observation_dict_to_device(transformed),
            transformed["actions"],
        )
    assert batch[0].state.shape == (1, 32) and batch[1].shape == (1, 50, 32)
    model = wrapper.model
    model.requires_grad_(False)
    params = list(model.action_in_proj.parameters()) + list(
        model.action_out_proj.parameters()
    )
    for param in params:
        param.requires_grad_(True)
    model.gradient_checkpointing_enable()
    sft = OpenPiPytorchSFTActionModel(model, num_steps=10, action_env_dim=16).train()
    optimizer = torch.optim.SGD(params, lr=1e-4)
    before = model.action_out_proj.weight.detach().clone()
    with (
        torch.compiler.set_stance("force_eager"),
        torch.autocast("cuda", enabled=False),
    ):
        loss = sft.sft_forward(data=batch)
        assert torch.isfinite(loss)
        loss.backward()
    for param in params:
        assert param.grad is not None and torch.isfinite(param.grad).all()
    grad_norm = torch.nn.utils.clip_grad_norm_(params, float("inf"))
    assert torch.isfinite(grad_norm) and grad_norm > 0
    optimizer.step()
    assert not torch.equal(before, model.action_out_proj.weight)
    assert all(torch.isfinite(param).all() for param in params)
    report["sft"] = {
        "input": str(args.dataset)
        if args.dataset
        else "synthetic observations + absolute actions",
        "trainable_scope": "action_in_proj + action_out_proj only; rest frozen",
        "loss": float(loss.detach()),
        "grad_norm": float(grad_norm),
        "optimizer_step": True,
        "full_finetune_verified": False,
        "cfg_verified": False,
    }
    report["peak_gpu_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    report["status"] = "PASS"
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
