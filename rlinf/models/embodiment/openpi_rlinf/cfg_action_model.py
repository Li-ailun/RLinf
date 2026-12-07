# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""Parameter-free RECAP training wrapper around the native Pi0 core."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from rlinf.models.embodiment.openpi_cfg.routing import compute_cfg_routing_masks
from rlinf.models.embodiment.openpi_rlinf.eval_action_model import (
    OpenPiPytorchEvalActionModel,
)
from rlinf.models.embodiment.openpi_rlinf.pi0_model.pi0 import Pi0
from rlinf.models.embodiment.openpi_rlinf.rtc_sampler import validate_guidance_scale

_TOKEN_KEYS = tuple(
    f"tokenized_{branch}prompt{suffix}"
    for branch in ("", "positive_guidance_", "negative_guidance_")
    for suffix in ("", "_mask")
)


class OpenPiPytorchCFGActionModel(OpenPiPytorchEvalActionModel):
    """Train on one native flow loss per example, routing before token embedding."""

    def __init__(
        self,
        pi0_model: Pi0,
        *,
        unconditional_prob: float = 0.1,
        positive_only_conditional: bool = True,
        guidance_type: str = "positive",
        guidance_scale: float = 1.0,
        train_expert_only: bool = False,
        **eval_kwargs,
    ):
        if positive_only_conditional is not True:
            raise ValueError("native CFG requires positive_only_conditional=True")
        if guidance_type not in ("positive", "no_guide"):
            raise ValueError(
                "native CFG guidance_type must be 'positive' or 'no_guide'"
            )
        if not 0 <= unconditional_prob <= 1:
            raise ValueError("unconditional_prob must be in [0, 1]")
        super().__init__(pi0_model, **eval_kwargs)
        self.guidance_type = guidance_type
        self.guidance_scale = validate_guidance_scale(guidance_scale)
        self.positive_only_conditional = positive_only_conditional
        self.unconditional_prob = unconditional_prob
        if train_expert_only:
            self.freeze_vlm()

    @property
    def _no_split_modules(self) -> list[str]:
        return ["Block", "Encoder1DBlock"]

    def input_transform(self, obs: dict, transpose: bool = False) -> dict:
        """Keep all three token/mask pairs when replaying cached prompts."""
        if "prompt" in obs:
            return super().input_transform(obs, transpose=transpose)
        cached = {key: obs[key] for key in _TOKEN_KEYS}
        raw = {key: value for key, value in obs.items() if key not in cached}
        # Apply the same image/state normalization as the fresh-prompt path.
        # The tokenizer needs a string; none of its placeholder tokens survive.
        raw["prompt"] = [""] * len(cached["tokenized_prompt"])
        return {**super().input_transform(raw, transpose=transpose), **cached}

    def predict_action_batch(self, *args, **kwargs):
        """Reject generic eval, whose task-only sampler would discard CFG."""
        raise NotImplementedError(
            "Use R1ProNativePolicy for native CFG inference with the configured guidance."
        )

    def forward(
        self,
        data: Mapping[str, Any],
        noise: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
        random_values: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float | int]]:
        """Return scalar native flow loss and worker-compatible routing statistics."""
        obs = data["observation"]
        if not isinstance(obs, Mapping):
            raise TypeError(
                "native CFG requires an observation mapping with guidance tokens"
            )
        device = self.device
        actions = data["actions"].to(device=device, dtype=torch.float32)
        labels = data["advantage"].to(device=device)
        if labels.dtype != torch.bool or labels.shape != (actions.shape[0],):
            raise ValueError("advantage must contain one boolean label per sample")
        if random_values is not None and random_values.shape != labels.shape:
            raise ValueError("random_values must have the same shape as advantage")
        routing = compute_cfg_routing_masks(
            labels,
            positive_only_conditional=True,
            unconditional_prob=self.unconditional_prob,
            random_values=random_values,
        )
        conditional = routing["conditional_mask"]
        # Observation.from_dict normalizes uint8 image leaves in-place. Keep
        # those replacements and the per-example routing local to this call.
        selected = {**obs, "image": dict(obs["image"])}
        for suffix in ("", "_mask"):
            key = "tokenized_prompt" + suffix
            selected[key] = torch.where(
                conditional[:, None],
                obs["tokenized_positive_guidance_prompt" + suffix].to(device),
                obs[key].to(device),
            )
        native_obs = self._observation_dict_to_device(selected)
        per_timestep = self.model.compute_loss(
            native_obs,
            actions,
            train=self.training,
            noise=None if noise is None else noise.to(device),
            time=None if time is None else time.to(device),
        )
        per_sample = per_timestep.detach().mean(dim=1)
        groups = {
            "conditional": conditional,
            "unconditional": ~conditional,
            **{
                key.removesuffix("_mask"): mask
                for key, mask in routing.items()
                if key.startswith(("positive_", "negative_"))
                and key not in ("positive_mask", "negative_mask")
            },
        }
        # Transfer aggregated counters together (one GPU synchronization).
        group_masks = torch.stack(list(groups.values()))
        counts = group_masks.sum(1)
        sums = torch.where(group_masks, per_sample, 0.0).sum(1)
        counts_sums = torch.stack((counts, sums)).tolist()
        metrics = {}
        for name, count, total in zip(groups, *counts_sums, strict=True):
            metrics[name + "_count"] = int(count)
            metrics[name + "_loss_sum"] = total
        metrics["positive_label_count"] = (
            metrics["positive_conditional_count"]
            + metrics["positive_unconditional_count"]
        )
        metrics["negative_label_count"] = (
            metrics["negative_conditional_count"]
            + metrics["negative_unconditional_count"]
        )
        return per_timestep.mean(), metrics
