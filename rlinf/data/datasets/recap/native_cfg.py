# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Fail-closed data contracts for native16 R1 Pro CFG training."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from rlinf.algorithms.offline.process.recap_intervention import (
    validate_intervention_advantage_dataframe,
)


def is_native_cfg(cfg) -> bool:
    return (
        cfg.actor.model.get("model_type") == "openpi_rlinf"
        and cfg.actor.model.openpi.get("task") == "cfg"
    )


def validate_native_cfg_dataset(root: Path) -> None:
    """Require finalized, real, left-first 16D active-control rollout data."""
    info = json.loads((root / "meta/info.json").read_text())
    provenance = json.loads((root / "meta/recap_provenance.json").read_text())
    if provenance.get("exported_action_layout") != "r1pro_16d_left_first":
        raise ValueError("Native CFG requires r1pro_16d_left_first dataset layout")
    required = {
        "schema": "recap_r1pro_provenance_v4_active_control_concat",
        "allow_dry_run": False,
        "allow_temporal_gaps": False,
        "fps": 15,
        "timeline_semantics": "active_control_segments_concat",
        "transition_wait_recording": "excluded",
    }
    for key, expected in required.items():
        actual = provenance.get(key)
        if actual != expected or (
            isinstance(expected, bool) and actual is not expected
        ):
            raise ValueError(f"Native CFG requires provenance {key}={expected!r}")
    if provenance.get("action_horizon") != 50 or info.get("fps") != 15:
        raise ValueError("Native CFG requires H50 / 15 Hz data provenance")
    if provenance.get("exported_action_semantics") != "absolute_policy_facing_target16":
        raise ValueError(
            "Native CFG requires absolute executed targets, not precomputed deltas"
        )
    expected = [
        *(f"left_arm_j{i}" for i in range(7)),
        "left_gripper",
        *(f"right_arm_j{i}" for i in range(7)),
        "right_gripper",
    ]
    for key, prefix in (("observation.state", ""), ("action", "target_")):
        feature = info["features"].get(key, {})
        if feature.get("shape") != [16] or feature.get("names") != [
            prefix + n for n in expected
        ]:
            raise ValueError(
                f"Native CFG {key} must use the physical left-first 16D contract"
            )


def load_native_advantages(root: Path, tag: str | None, episodes=None) -> dict:
    """Validate all rows before filtering an optional episode subset."""
    name = f"advantages_{tag}.parquet" if tag else "advantages.parquet"
    df = pd.read_parquet(root / "meta" / name)
    if (
        "advantage_continuous" not in df
        or not np.isfinite(df["advantage_continuous"]).all()
    ):
        raise ValueError("Native CFG requires finite continuous advantage scores")
    validate_intervention_advantage_dataframe(root, df, dataset_type="rollout")
    if episodes is not None:
        if not episodes or len(set(episodes)) != len(episodes):
            raise ValueError("Selected episodes must be nonempty and unique")
        available = set(df.episode_index.tolist())
        if not set(episodes) <= available:
            raise ValueError("Selected episodes are missing from advantage sidecar")
        df = df[df.episode_index.isin(episodes)]
    return {
        (int(ep), int(frame)): bool(label)
        for ep, frame, label in df[
            ["episode_index", "frame_index", "advantage"]
        ].itertuples(index=False, name=None)
    }
