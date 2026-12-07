# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""Strict native-only checkpoint boundary for FP32 CFG initialization/reload."""

from pathlib import Path

import torch
from safetensors.torch import load_file


def load_native_cfg_weights(module: torch.nn.Module, path: Path) -> None:
    """Load native bare safetensors or a full-wrapper .pt without coercing dtypes."""
    if path.suffix == ".safetensors":
        state = load_file(str(path), device="cpu")
    else:
        state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if not isinstance(state, dict):
        raise ValueError(f"Expected a native state dict at {path}")
    for key, tensor in state.items():
        if not torch.is_tensor(tensor) or tensor.dtype != torch.float32:
            raise ValueError(
                f"native CFG requires every tensor in {path} to be FP32; invalid {key!r}"
            )
    module.load_state_dict(state, strict=True)
