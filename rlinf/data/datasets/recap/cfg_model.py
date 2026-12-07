# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CFG-model dataset and dataloader helpers for ReCap training."""

from __future__ import annotations

import dataclasses
import logging
from typing import Any, Iterator

import numpy as np
import torch

from .common import BaseDataLoaderImpl, ReCapMixtureDataset

logger = logging.getLogger(__name__)


def _coerce_single_bool(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        flat = value.reshape(-1)
        if flat.size != 1:
            raise ValueError(
                f"Expected one boolean value, got ndarray shape={value.shape}"
            )
        value = flat[0]
    elif isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError(
                f"Expected one boolean value, got sequence length={len(value)}"
            )
        value = value[0]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and int(value) in (0, 1):
        return bool(value)
    raise ValueError(f"Expected boolean value, got {value!r}")


class AdvantagePreservingDataset:
    """Preserve binary advantage labels for every finalized active-control frame.

    Controller-switch waiting intervals are excluded by the collector/converter,
    so every LeRobot frame is a real POLICY or intervention action-supervision
    sample. CFG therefore keeps the historical all-frame sampling behavior while
    still failing closed if an intervention frame is not forced positive.
    """

    def __init__(
        self,
        base_dataset: Any,
        transformed_dataset: Any,
        advantages_lookup: dict[tuple[int, int], bool] | None = None,
    ):
        self._transformed_dataset = transformed_dataset
        self._hf_dataset = self._get_hf_dataset(base_dataset)
        self._intervention_indices = self._build_intervention_indices(base_dataset)
        self._advantage_by_index = self._build_advantage_index(
            base_dataset, advantages_lookup
        )
        self._base_dataset = base_dataset if self._advantage_by_index is None else None
        self._validate_intervention_advantages()

    @staticmethod
    def _get_hf_dataset(dataset: Any) -> Any:
        current = dataset
        while current is not None:
            if hasattr(current, "hf_dataset"):
                return current.hf_dataset
            if hasattr(current, "_dataset"):
                current = current._dataset
            else:
                return None
        return None

    @staticmethod
    def _column_bool_array(hf_dataset: Any, column: str) -> np.ndarray:
        return np.asarray(
            [_coerce_single_bool(value) for value in hf_dataset[column]], dtype=bool
        )

    def _build_intervention_indices(self, base_dataset: Any) -> set[int]:
        """Return raw dataset indices whose executed action came from intervention."""
        hf_dataset = self._get_hf_dataset(base_dataset)
        if hf_dataset is None or "intervention_flag" not in hf_dataset.column_names:
            return set()
        flags = self._column_bool_array(hf_dataset, "intervention_flag")
        return set(np.flatnonzero(flags).tolist())

    def _build_advantage_index(
        self,
        base_dataset: Any,
        advantages_lookup: dict[tuple[int, int], bool] | None,
    ) -> dict[int, bool] | None:
        hf_dataset = self._get_hf_dataset(base_dataset)
        if hf_dataset is None:
            logger.warning(
                "Cannot access underlying HF dataset, "
                "falling back to per-sample advantage loading (slower)."
            )
            return None

        if advantages_lookup is not None:
            ep_indices = hf_dataset["episode_index"]
            frame_indices = hf_dataset["frame_index"]
            advantage_by_index = {}
            missing_keys = []
            dataset_keys: set[tuple[int, int]] = set()
            for i in range(len(hf_dataset)):
                key = (int(ep_indices[i]), int(frame_indices[i]))
                if key in dataset_keys:
                    raise ValueError(
                        f"[AdvantagePreservingDataset] Duplicate dataset key {key}."
                    )
                dataset_keys.add(key)
                if key in advantages_lookup:
                    advantage_by_index[i] = bool(advantages_lookup[key])
                else:
                    missing_keys.append(key)
            if missing_keys:
                raise ValueError(
                    f"[AdvantagePreservingDataset] {len(missing_keys)} samples not found "
                    f"in advantages lookup (first 5: {missing_keys[:5]}). "
                    f"The advantages parquet does not match this dataset. "
                    f"Re-run compute_advantages.py."
                )
            extra_keys = set(advantages_lookup) - dataset_keys
            if extra_keys:
                raise ValueError(
                    f"[AdvantagePreservingDataset] advantages lookup has {len(extra_keys)} "
                    f"unexpected keys (first 5: {sorted(extra_keys)[:5]}). "
                    "Refusing a stale/mismatched sidecar."
                )
            return advantage_by_index

        if "advantage" in hf_dataset.column_names:
            advantages = hf_dataset["advantage"]
            return {i: _coerce_single_bool(v) for i, v in enumerate(advantages)}

        raise ValueError(
            "[AdvantagePreservingDataset] No advantage data found: "
            "advantages_lookup is None, and 'advantage' column not in dataset. "
            "Run compute_advantages.py first."
        )

    def _validate_intervention_advantages(self) -> None:
        """Fail closed before CFG training if any intervention frame is negative."""
        if not self._intervention_indices:
            return

        negative: list[int] = []
        if self._advantage_by_index is not None:
            negative = [
                idx
                for idx in sorted(self._intervention_indices)
                if not bool(self._advantage_by_index.get(idx, False))
            ]
        else:
            for idx in sorted(self._intervention_indices):
                sample = self._base_dataset[idx]
                if "advantage" not in sample or not _coerce_single_bool(
                    sample["advantage"]
                ):
                    negative.append(idx)

        if negative:
            raise ValueError(
                "[AdvantagePreservingDataset] Intervention frames must be forced positive "
                f"before CFG training; {len(negative)} negative intervention samples found "
                f"(first 10 indices: {negative[:10]}). Re-run compute_advantages.py or "
                "relabel_advantages.py with the intervention-aware logic."
            )
        logger.info(
            "[AdvantagePreservingDataset] Verified %d intervention frames are positive.",
            len(self._intervention_indices),
        )

    def __len__(self) -> int:
        return len(self._transformed_dataset)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        logical_len = len(self)
        if idx < 0:
            idx += logical_len
        if idx < 0 or idx >= logical_len:
            raise IndexError(idx)
        raw_idx = idx
        sample = self._transformed_dataset[raw_idx]

        if self._advantage_by_index is not None:
            if raw_idx not in self._advantage_by_index:
                raise KeyError(
                    f"[AdvantagePreservingDataset] Raw index {raw_idx} not found in advantage "
                    f"index. Raw dataset size: {len(self._transformed_dataset)}, "
                    f"advantage index size: {len(self._advantage_by_index)}."
                )
            sample["advantage"] = self._advantage_by_index[raw_idx]
        else:
            base_sample = self._base_dataset[raw_idx]
            if "advantage" not in base_sample:
                raise KeyError(
                    f"[AdvantagePreservingDataset] 'advantage' key not found in base_sample "
                    f"at raw index {raw_idx}. Run compute_advantages.py first."
                )
            advantage = base_sample["advantage"]
            if isinstance(advantage, torch.Tensor):
                advantage = bool(advantage.item())
            sample["advantage"] = advantage

        if raw_idx in self._intervention_indices and not _coerce_single_bool(
            sample["advantage"]
        ):
            raise ValueError(
                f"[AdvantagePreservingDataset] Intervention raw_idx={raw_idx} became negative "
                "after dataset transforms. Refusing CFG training."
            )
        return sample


class CFGDataLoaderImpl(BaseDataLoaderImpl):
    """DataLoader wrapper that yields CFG training tuples."""

    def __init__(self, data_config: Any, data_loader: Any, *, native: bool = False):
        super().__init__(data_config, data_loader)
        self.native = native
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch
        super().set_epoch(epoch)

    def __iter__(self) -> Iterator[tuple[Any, Any, torch.Tensor]]:
        if self.native and getattr(self._data_loader, "generator", None) is not None:
            self._data_loader.generator.manual_seed(
                self._data_loader.native_seed + self._epoch
            )
        for batch in self._data_loader:
            if self.native:
                # Native Pi0 expects HWC images and must select the guidance
                # tokens BEFORE constructing its ordinary Observation.
                observation = {
                    key: value
                    for key, value in batch.items()
                    if key not in ("actions", "advantage")
                }
            else:
                from rlinf.models.embodiment.openpi_cfg.openpi_cfg_action_model import (
                    Observation as CFGObservation,
                )

                observation = CFGObservation.from_dict(batch)
            actions = batch["actions"]

            advantage = batch["advantage"]
            if not isinstance(advantage, torch.Tensor):
                advantage = torch.tensor(advantage, dtype=torch.bool)

            yield observation, actions, advantage


@dataclasses.dataclass(frozen=True)
class TokenizePromptWithGuidance:
    """Tokenize both original prompt and guidance prompts for CFG models."""

    tokenizer: Any
    discrete_state_input: bool = False

    def __call__(self, data: dict) -> dict:
        if (prompt := data.pop("prompt", None)) is None:
            raise ValueError("Prompt is required")

        if self.discrete_state_input:
            if (state := data.get("state", None)) is None:
                raise ValueError("State is required.")
        else:
            state = None

        if not isinstance(prompt, str):
            prompt = prompt.item()

        tokens, token_masks = self.tokenizer.tokenize(prompt, state)

        positive_prompt = f"{prompt}\nAdvantage: positive"
        negative_prompt = f"{prompt}\nAdvantage: negative"

        positive_tokens, positive_masks = self.tokenizer.tokenize(
            positive_prompt, state
        )
        negative_tokens, negative_masks = self.tokenizer.tokenize(
            negative_prompt, state
        )

        return {
            **data,
            "tokenized_prompt": tokens,
            "tokenized_prompt_mask": token_masks,
            "tokenized_positive_guidance_prompt": positive_tokens,
            "tokenized_positive_guidance_prompt_mask": positive_masks,
            "tokenized_negative_guidance_prompt": negative_tokens,
            "tokenized_negative_guidance_prompt_mask": negative_masks,
        }


class CfgMixtureDataset(ReCapMixtureDataset):
    """Mixture of multiple datasets with weighted sampling for CFG-RL training."""

    mixture_name = "CfgMixtureDataset"


def build_cfg_model_transforms(data_config: Any) -> list:
    """Use identical state-aware guidance tokenization in training and serving."""
    result = []
    replacements = 0
    for transform in data_config.model_transforms.inputs:
        if type(transform).__name__ == "TokenizePrompt":
            result.append(
                TokenizePromptWithGuidance(
                    tokenizer=transform.tokenizer,
                    discrete_state_input=getattr(
                        transform, "discrete_state_input", False
                    ),
                )
            )
            replacements += 1
        else:
            result.append(transform)
    if replacements != 1:
        raise ValueError("CFG requires exactly one TokenizePrompt model transform")
    return result
