#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Serve a legacy CFG20 or native FP32 R1 Pro policy over OpenPI WebSocket."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING

_REPO_ROOT = Path(__file__).resolve().parents[2]
_LOCAL_OPENPI_SRC = _REPO_ROOT / "src"
_LOCAL_OPENPI_CLIENT_SRC = _REPO_ROOT / "packages/openpi-client/src"

for _path in (
    _REPO_ROOT,
    _LOCAL_OPENPI_CLIENT_SRC,
    _LOCAL_OPENPI_SRC,
):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from openpi.serving.websocket_policy_server import WebsocketPolicyServer  # noqa: E402

if TYPE_CHECKING:
    from rlinf.models.embodiment.openpi_cfg.r1pro_policy_adapter import R1ProCfgPolicy
    from rlinf.models.embodiment.openpi_rlinf.r1pro_policy_adapter import (
        R1ProNativePolicy,
    )

_NATIVE_CONFIG = "pi05_r1pro_16d_delta"
_NATIVE_ASSET_ID = "lixiang/stack_plates_and_cups_16d"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the standalone R1 Pro policy server arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--assets-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=["cfg20", "native16"], default="cfg20")
    parser.add_argument(
        "--config-name", help="Override the backend's OpenPI config name."
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument(
        "--guidance-type",
        choices=["positive", "negative", "no_guide"],
        default="positive",
    )
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument(
        "--torch-compile-sample-actions",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Compile the fully constructed CFG sample_actions path with "
            "torch.compile. This currently accelerates non-RTC inference only."
        ),
    )
    parser.add_argument(
        "--torch-compile-model-components",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Compile the vision tower, PaliGemma language model, and Gemma "
            "action-expert forward paths used by both regular and RTC inference."
        ),
    )
    parser.add_argument(
        "--torch-compile-mode",
        default="max-autotune",
        choices=[
            "default",
            "reduce-overhead",
            "max-autotune",
            "max-autotune-no-cudagraphs",
        ],
    )
    parser.add_argument(
        "--warmup-rtc", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--default-prompt", help="Task prompt used to warm up the model."
    )
    args = parser.parse_args(argv)
    if args.backend == "native16":
        if args.config_name is None:
            args.config_name = _NATIVE_CONFIG
        if args.default_prompt is None:
            args.default_prompt = "stack the plates and cups"
    else:
        if args.config_name is None:
            args.config_name = "pi05_r1pro"
        if args.default_prompt is None:
            args.default_prompt = "hang the wire stripper on the wall hook"
    return args


def build_policy(args: argparse.Namespace) -> R1ProCfgPolicy | R1ProNativePolicy:
    """Load only the requested inference backend and its separate norm assets."""
    checkpoint_dir = args.checkpoint_dir.expanduser().resolve()
    assets_dir = args.assets_dir.expanduser().resolve()
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")
    if not assets_dir.is_dir():
        raise FileNotFoundError(f"Assets directory not found: {assets_dir}")
    if args.num_steps <= 0:
        raise ValueError("--num-steps must be positive")

    if args.backend == "native16":
        return _build_native_policy(args, checkpoint_dir, assets_dir)
    return _build_cfg_policy(args, checkpoint_dir, assets_dir)


def _build_native_policy(
    args: argparse.Namespace, checkpoint_dir: Path, assets_dir: Path
) -> R1ProNativePolicy:
    from safetensors import safe_open

    from openpi.shared import normalize
    from rlinf.models.embodiment.openpi_rlinf import get_model
    from rlinf.models.embodiment.openpi_rlinf.r1pro_policy_adapter import (
        R1ProNativePolicy,
    )
    from rlinf.models.embodiment.openpi_rlinf.utils.rlt_utils import (
        resolve_full_weights,
    )

    if args.torch_compile_sample_actions or args.torch_compile_model_components:
        raise ValueError(
            "The --torch-compile options are CFG-only; native16 runs eager"
        )
    if args.config_name != _NATIVE_CONFIG:
        raise ValueError(f"native16 requires --config-name {_NATIVE_CONFIG}")
    if resolve_full_weights(checkpoint_dir) is not None:
        raise ValueError(
            "native16 requires a base model.safetensors, not full_weights.pt"
        )
    weights_path = checkpoint_dir / "model.safetensors"
    if not weights_path.is_file():
        raise FileNotFoundError(f"Native checkpoint not found: {weights_path}")
    # Check stored dtypes without materializing 13 GB of tensors. The native
    # loader subsequently checks key coverage and tensor shapes with strict=True.
    with safe_open(weights_path, framework="pt", device="cpu") as checkpoint:
        keys = checkpoint.keys()
        if not keys or any(key.startswith("paligemma_with_expert.") for key in keys):
            raise ValueError(
                "native16 requires the native OpenPI checkpoint key layout"
            )
        for key in keys:
            if checkpoint.get_slice(key).get_dtype() != "F32":
                raise ValueError(
                    f"Native checkpoint tensor {key} is not stored as float32"
                )

    stats_path = assets_dir / _NATIVE_ASSET_ID / "norm_stats.json"
    stats = normalize.load(stats_path.parent)
    for key in ("state", "actions"):
        for field in ("mean", "std", "q01", "q99"):
            values = getattr(stats.get(key), field, None)
            if values is None or values.shape != (16,) or not np.isfinite(values).all():
                raise ValueError(
                    f"Native norm stats {key}.{field} must contain 16 finite values"
                )

    cfg = OmegaConf.load(
        _REPO_ROOT / "examples/embodiment/config/model/pi0_5_r1pro_16d_fp32.yaml"
    )
    cfg.model_path = str(checkpoint_dir)
    cfg.num_steps = args.num_steps
    cfg.openpi_data = {"norm_stats_path": str(stats_path)}

    # These are process-wide, and this server hosts exactly one policy.
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    policy = R1ProNativePolicy(
        get_model(cfg), device=args.device, num_steps=args.num_steps
    )
    logging.info("Native R1 Pro inference: %s", policy.metadata)
    return policy


def _build_cfg_policy(
    args: argparse.Namespace, checkpoint_dir: Path, assets_dir: Path
) -> R1ProCfgPolicy:
    from rlinf.models.embodiment.openpi_cfg import get_model
    from rlinf.models.embodiment.openpi_cfg.r1pro_policy_adapter import R1ProCfgPolicy

    cfg = OmegaConf.create(
        {
            "model_path": str(checkpoint_dir),
            "openpi": {
                "config_name": args.config_name,
                "assets_path": str(assets_dir),
                "num_images_in_input": 3,
                "action_chunk": 50,
                "action_env_dim": 20,
                "num_steps": args.num_steps,
                "train_expert_only": True,
                "cfgrl_guidance_scale": args.guidance_scale,
                "guidance_type": args.guidance_type,
                "positive_only_conditional": True,
            },
        }
    )
    policy = R1ProCfgPolicy(get_model(cfg), device=args.device)

    if args.torch_compile_sample_actions and args.torch_compile_model_components:
        raise ValueError(
            "--torch-compile-sample-actions and "
            "--torch-compile-model-components are mutually exclusive"
        )

    if args.torch_compile_sample_actions:
        # OpenPi0ForCFGActionPrediction intentionally restores its own
        # uncompiled sample_actions after PI0Pytorch.__init__. Compile it here,
        # after the CFG subclass is fully initialized and moved to the target
        # device. This path primarily accelerates non-RTC inference.
        policy._model.sample_actions = torch.compile(
            policy._model.sample_actions,
            mode=args.torch_compile_mode,
        )
        logging.info(
            "Enabled torch.compile for CFG sample_actions: mode=%s",
            args.torch_compile_mode,
        )

    if args.torch_compile_model_components:
        model = policy._model
        pe = model.paligemma_with_expert
        pg = pe.paligemma

        # Match the component-level strategy already used by RLinf's other
        # OpenPI implementation. These are exactly the heavy forward paths
        # reached by CFG/RTC prefix construction and denoising.
        pg.model.vision_tower.forward = torch.compile(
            pg.model.vision_tower.forward,
            mode=args.torch_compile_mode,
        )

        language_compile_mode = (
            "max-autotune-no-cudagraphs"
            if args.torch_compile_mode == "max-autotune"
            else args.torch_compile_mode
        )
        pg.language_model.forward = torch.compile(
            pg.language_model.forward,
            mode=language_compile_mode,
        )

        pe.gemma_expert.model.forward = torch.compile(
            pe.gemma_expert.model.forward,
            mode=args.torch_compile_mode,
            fullgraph=True,
        )

        logging.info(
            "Enabled torch.compile for CFG model components: "
            "vision=%s, language=%s, expert=%s",
            args.torch_compile_mode,
            language_compile_mode,
            args.torch_compile_mode,
        )

    return policy


def warmup_policy(policy: R1ProCfgPolicy | R1ProNativePolicy, prompt: str) -> None:
    """Exercise both stable inference shapes before opening the server port."""
    dim = policy.metadata["physical_action_dim"]
    prefix_length = policy.metadata["action_horizon"] - 6
    base_observation = {
        "images": {
            "cam_high": np.zeros((224, 224, 3), dtype=np.uint8),
            "cam_left_wrist": np.zeros((224, 224, 3), dtype=np.uint8),
            "cam_right_wrist": np.zeros((224, 224, 3), dtype=np.uint8),
        },
        "state": np.zeros(dim, dtype=np.float32),
        "prompt": prompt,
    }
    initial = policy.infer(base_observation)
    logging.info("Initial warmup timing: %s", initial["policy_timing"])

    rtc_observation = dict(base_observation)
    rtc_observation["rtc"] = {
        "enabled": True,
        "prev_chunk_left_over": np.zeros((prefix_length, dim), dtype=np.float32),
        "prev_chunk_left_over_length": prefix_length,
        "inference_delay": 4,
        "execution_horizon": 10,
        "max_guidance_weight": 10.0,
        "prefix_attention_schedule": 1,
    }
    guided = policy.infer(rtc_observation)
    if not guided["policy_timing"]["rtc_enabled"]:
        raise RuntimeError("RTC warmup did not activate RTC guidance")
    logging.info("RTC warmup timing: %s", guided["policy_timing"])


def main() -> None:
    """Load, warm up, and serve the requested R1 Pro checkpoint."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO, force=True)
    policy = build_policy(args)
    if args.warmup_rtc:
        warmup_policy(policy, args.default_prompt)
    server = WebsocketPolicyServer(
        policy=policy,
        host=args.host,
        port=args.port,
        metadata=policy.metadata,
    )
    logging.info("Serving R1 Pro policy on ws://%s:%d", args.host, args.port)
    server.serve_forever()


if __name__ == "__main__":
    main()
