#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Verify the R1 Pro 16D JAX-to-RLinf OpenPI conversion without a GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from safetensors import safe_open

EXPECTED_TENSOR_COUNT = 667
EXPECTED_REQUIRED_KEYS = {
    "img.stem.weight",
    "img.pos_embedding",
    "llm.embedder.embedding.weight",
    "llm.layers.0.attn.q_proj.0.weight",
    "llm.layers.17.attn.q_proj.1.weight",
    "llm.final_norms.1.ada_modulation.weight",
    "action_in_proj.weight",
    "action_out_proj.weight",
    "time_mlp_in.weight",
    "time_mlp_out.weight",
}
EXPECTED_SHAPES = {
    "img.stem.weight": (1152, 3, 14, 14),
    "img.pos_embedding": (1, 256, 1152),
    "llm.embedder.embedding.weight": (257152, 2048),
    "action_in_proj.weight": (1024, 32),
    "action_out_proj.weight": (32, 1024),
    "time_mlp_in.weight": (1024, 1024),
    "time_mlp_out.weight": (1024, 1024),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify_conversion(
    source_norm_stats: Path,
    output_model: Path,
    output_norm_stats: Path,
) -> dict[str, object]:
    """Validate FP32 tensors, architecture metadata, and copied norm stats."""
    weights = output_model / "model.safetensors"
    config_path = output_model / "config.json"
    for path in (source_norm_stats, weights, config_path, output_norm_stats):
        if not path.is_file():
            raise FileNotFoundError(path)

    config = json.loads(config_path.read_text())
    expected_config = {
        "action_dim": 32,
        "action_horizon": 50,
        "max_token_len": 200,
        "paligemma_variant": "gemma_2b",
        "action_expert_variant": "gemma_300m",
        "pi05": True,
        "pcd": False,
        "dtype": "float32",
    }
    mismatches = {
        key: (config.get(key), expected)
        for key, expected in expected_config.items()
        if config.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"config.json mismatch: {mismatches}")

    with safe_open(weights, framework="pt", device="cpu") as checkpoint:
        keys = set(checkpoint.keys())
        non_fp32 = {
            key: str(checkpoint.get_slice(key).get_dtype())
            for key in keys
            if str(checkpoint.get_slice(key).get_dtype()) != "F32"
        }
        bad_shapes = {
            key: {
                "actual": tuple(checkpoint.get_slice(key).get_shape()),
                "expected": expected,
            }
            for key, expected in EXPECTED_SHAPES.items()
            if key in keys and tuple(checkpoint.get_slice(key).get_shape()) != expected
        }
    if len(keys) != EXPECTED_TENSOR_COUNT:
        raise ValueError(f"expected {EXPECTED_TENSOR_COUNT} tensors, found {len(keys)}")
    missing = EXPECTED_REQUIRED_KEYS - keys
    if missing:
        raise ValueError(f"missing required tensors: {sorted(missing)}")
    if non_fp32:
        raise ValueError(f"non-FP32 tensors found: {non_fp32}")
    if bad_shapes:
        raise ValueError(f"converted tensor shape mismatch: {bad_shapes}")

    source_hash = _sha256(source_norm_stats)
    output_hash = _sha256(output_norm_stats)
    if output_hash != source_hash:
        raise ValueError("output norm_stats.json differs from the JAX source asset")

    return {
        "weights": str(weights),
        "tensor_count": len(keys),
        "tensor_dtype": "F32",
        "action_horizon": config["action_horizon"],
        "model_action_dim": config["action_dim"],
        "norm_stats_sha256": source_hash,
        "status": "PASS",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-norm-stats", required=True, type=Path)
    parser.add_argument("--output-model", required=True, type=Path)
    parser.add_argument("--output-norm-stats", required=True, type=Path)
    args = parser.parse_args()

    report = verify_conversion(
        args.source_norm_stats,
        args.output_model,
        args.output_norm_stats,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
