# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Tests for the R1 Pro 16D FP32 JAX conversion contract."""

from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from rlinf.utils.ckpt_convertor.openpi import jax_to_openpi
from rlinf.utils.ckpt_convertor.openpi.convert import build_parser


def test_unwrap_value_leaves_recursively_preserves_fp32_arrays():
    """Flax NNX value wrappers must be removed without reducing precision."""
    kernel = np.arange(12, dtype=np.float32).reshape(3, 4)
    tree = {
        "params": {
            "PaliGemma": {"img": {"embedding": {"kernel": {"value": kernel}}}},
            "plain": np.ones((2,), dtype=np.float32),
        }
    }

    unwrapped = jax_to_openpi._unwrap_value_leaves(tree)

    actual = unwrapped["params"]["PaliGemma"]["img"]["embedding"]["kernel"]
    np.testing.assert_array_equal(actual, kernel)
    assert actual.dtype == np.float32
    assert unwrapped["params"]["plain"].dtype == np.float32


def test_official_jax_to_openpi_cli_mode_keeps_fp32_output_defaults():
    """The current official mode name must dispatch to the FP32 converter."""
    parser = build_parser()
    args = parser.parse_args(
        [
            "jax_to_openpi",
            "--input-model",
            "/jax",
            "--input-norm-stats",
            "/jax/norm_stats.json",
            "--output-model",
            "/torch",
            "--output-norm-stats",
            "/torch/norm_stats.json",
            "--action-horizon",
            "50",
            "--dtype",
            "float32",
        ]
    )

    assert args._run is jax_to_openpi.run
    assert args.action_dim == 32
    assert args.action_horizon == 50
    assert args.pi05 is True
    assert args.dtype == "float32"


def test_converter_rejects_unreassembled_device_shards():
    """Local FSDP shards must never be mistaken for complete model tensors."""
    params = {
        "PaliGemma": {
            "img": {
                "embedding": {"kernel": np.empty((14, 14, 3, 288))},
                "pos_embedding": np.empty((1, 64, 1152)),
            },
            "llm": {"embedder": {"input_embedding": np.empty((64288, 2048))}},
        },
        "action_in_proj": {"kernel": np.empty((8, 1024))},
        "action_out_proj": {"kernel": np.empty((1024, 8))},
    }

    with pytest.raises(ValueError, match="not globally reassembled"):
        jax_to_openpi._validate_global_shapes(params)


def test_r1pro_16d_fp32_model_yaml_contract():
    """The reusable model config must not introduce a BF16 precision cast."""
    root = Path(__file__).resolve().parents[2]
    config = OmegaConf.load(
        root / "examples/embodiment/config/model/pi0_5_r1pro_16d_fp32.yaml"
    )

    assert config.model_type == "openpi_rlinf"
    assert config.precision == "fp32"
    assert config.num_action_chunks == 50
    assert config.action_dim == 16
    assert config.openpi.embed_dtype == "fp32"
    assert config.openpi.config_name == "pi05_r1pro_16d_delta"
    assert config.openpi.model_action_dim == 32
    assert config.openpi.action_chunk == 50
