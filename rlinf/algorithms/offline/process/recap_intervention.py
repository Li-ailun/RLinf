# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""RECAP intervention-aware advantage labels and integrity checks.

The continuous advantage remains the value model estimate.  Human intervention
frames only force the binary improvement indicator positive.  The active-control
collector stores no controller-switch waiting frames, so every finalized LeRobot
frame is a normal POLICY or intervention action-supervision sample.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .advantage import apply_boolean_label, apply_forced_positive_override

_KEY_COLUMNS = ["episode_index", "frame_index"]


def _coerce_single_bool(value: Any) -> bool:
    if isinstance(value, np.ndarray):
        flat = value.reshape(-1)
        if flat.size != 1:
            raise ValueError(f"Expected one boolean value, got ndarray shape={value.shape}")
        value = flat[0]
    elif isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError(f"Expected one boolean value, got sequence length={len(value)}")
        value = value[0]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and int(value) in (0, 1):
        return bool(value)
    raise ValueError(f"Expected boolean value, got {value!r}")


def _coerce_single_int(value: Any) -> int:
    if isinstance(value, np.ndarray):
        flat = value.reshape(-1)
        if flat.size != 1:
            raise ValueError(f"Expected one integer value, got ndarray shape={value.shape}")
        value = flat[0]
    elif isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError(f"Expected one integer value, got sequence length={len(value)}")
        value = value[0]
    if isinstance(value, (bool, np.bool_)):
        return int(bool(value))
    if isinstance(value, (int, np.integer)):
        return int(value)
    raise ValueError(f"Expected integer value, got {value!r}")


def _dataset_parquet_files(dataset_path: Path) -> list[Path]:
    data_dir = dataset_path / "data"
    if not data_dir.is_dir():
        raise ValueError(f"No data/ directory at {dataset_path}")
    files = sorted(data_dir.rglob("*.parquet"))
    if not files:
        raise ValueError(f"No parquet files found under {data_dir}")
    return files


def has_intervention_contract(dataset_path: Path) -> bool:
    files = _dataset_parquet_files(Path(dataset_path))
    presence = ["intervention_flag" in set(pq.read_schema(str(path)).names) for path in files]
    if any(presence) and not all(presence):
        raise ValueError(f"Inconsistent intervention_flag feature across parquet shards in {dataset_path}")
    return bool(presence[0])


def _validate_unique_keys(df: pd.DataFrame, *, where: str) -> None:
    missing = set(_KEY_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{where} missing key columns: {sorted(missing)}")
    duplicates = df.duplicated(_KEY_COLUMNS, keep=False)
    if bool(duplicates.any()):
        examples = df.loc[duplicates, _KEY_COLUMNS].head(5).to_dict("records")
        raise ValueError(f"Duplicate (episode_index, frame_index) keys in {where}: {examples}")


def load_intervention_labels(dataset_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load intervention provenance and cross-check action-source/temporal metadata."""
    dataset_path = Path(dataset_path)
    parquet_files = _dataset_parquet_files(dataset_path)
    schemas = [set(pq.read_schema(str(path)).names) for path in parquet_files]

    def _feature_present(name: str) -> bool:
        presence = [name in schema for schema in schemas]
        if any(presence) and not all(presence):
            raise ValueError(f"Inconsistent {name} feature across parquet shards in {dataset_path}")
        return bool(presence[0])

    intervention_present = _feature_present("intervention_flag")
    action_source_present = _feature_present("action_source")
    source_segment_present = _feature_present("source_segment_index")
    columns = list(_KEY_COLUMNS)
    for name, present in (
        ("intervention_flag", intervention_present),
        ("action_source", action_source_present),
        ("source_segment_index", source_segment_present),
    ):
        if present:
            columns.append(name)

    labels = pd.concat(
        [pd.read_parquet(path, columns=columns) for path in parquet_files],
        ignore_index=True,
    )
    _validate_unique_keys(labels, where=f"{dataset_path}/data")
    labels["episode_index"] = labels["episode_index"].astype(np.int64)
    labels["frame_index"] = labels["frame_index"].astype(np.int64)
    if intervention_present:
        labels["intervention_flag"] = labels["intervention_flag"].map(_coerce_single_bool).astype(bool)
    else:
        labels["intervention_flag"] = False

    if action_source_present:
        labels["action_source"] = labels["action_source"].map(_coerce_single_int).astype(np.int64)
        invalid_source = ~labels["action_source"].isin([0, 1])
        if bool(invalid_source.any()):
            raise ValueError(f"action_source must be 0/1 in {dataset_path}")
        if bool(((labels["action_source"] == 1) != labels["intervention_flag"]).any()):
            raise ValueError(f"action_source must equal intervention_flag (0=policy, 1=VR) in {dataset_path}")
    else:
        labels["action_source"] = labels["intervention_flag"].astype(np.int64)

    if source_segment_present:
        labels["source_segment_index"] = (
            labels["source_segment_index"].map(_coerce_single_int).astype(np.int64)
        )
        if bool((labels["source_segment_index"] < 0).any()):
            raise ValueError(f"Negative source_segment_index in {dataset_path}")
    else:
        labels["source_segment_index"] = 0

    labels = labels.sort_values(_KEY_COLUMNS).reset_index(drop=True)

    provenance_path = dataset_path / "meta" / "recap_provenance.json"
    provenance: dict[str, Any] = {}
    provenance_expected_intervention: int | None = None
    if provenance_path.is_file():
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        is_r1pro_recap = (
            int(provenance.get("fps", -1)) == 15
            and provenance.get("intervention_action_semantics") == "absolute_robot_facing_target20"
        )
        if is_r1pro_recap and not intervention_present:
            raise ValueError(f"Formal R1 Pro RECAP dataset {dataset_path} is missing intervention_flag")
        if provenance.get("frames") is not None and int(provenance["frames"]) != len(labels):
            raise ValueError(
                f"recap_provenance frame count mismatch for {dataset_path}: "
                f"provenance={provenance['frames']}, data={len(labels)}"
            )
        if provenance.get("intervention_frames") is not None:
            provenance_expected_intervention = int(provenance["intervention_frames"])
            actual = int(labels["intervention_flag"].sum())
            if provenance_expected_intervention != actual:
                raise ValueError(
                    f"recap_provenance intervention_frames mismatch for {dataset_path}: "
                    f"provenance={provenance_expected_intervention}, data={actual}"
                )
        if provenance.get("timeline_semantics") == "active_control_segments_concat":
            if not action_source_present or not source_segment_present:
                raise ValueError(
                    f"Active-control R1 Pro dataset {dataset_path} must include action_source and source_segment_index"
                )

    temporal_name = provenance.get("temporal_stitch_sidecar", "recap_temporal_stitch.jsonl")
    temporal_path = dataset_path / "meta" / str(temporal_name)
    if provenance and (
        int(provenance.get("fps", -1)) == 15
        and provenance.get("intervention_action_semantics") == "absolute_robot_facing_target20"
        and not temporal_path.is_file()
    ):
        raise ValueError(f"Formal R1 Pro RECAP dataset missing temporal stitch sidecar: {temporal_path}")

    temporal_checked = False
    if temporal_path.is_file():
        rows = []
        with open(temporal_path, encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                for key in (*_KEY_COLUMNS, "intervention_flag", "control_source"):
                    if key not in row:
                        raise ValueError(f"{temporal_path}:{line_no} missing {key}")
                rows.append(row)
        temporal = pd.DataFrame(rows)
        _validate_unique_keys(temporal, where=str(temporal_path))
        if len(temporal) != len(labels):
            raise ValueError(
                f"Temporal stitch cardinality mismatch for {dataset_path}: sidecar={len(temporal)}, data={len(labels)}"
            )
        temporal["episode_index"] = temporal["episode_index"].astype(np.int64)
        temporal["frame_index"] = temporal["frame_index"].astype(np.int64)
        temporal["intervention_flag"] = temporal["intervention_flag"].map(_coerce_single_bool).astype(bool)
        source = temporal["control_source"].astype(str)
        bad_source = (~source.isin(["policy", "intervention"])) | (
            (source == "intervention") != temporal["intervention_flag"]
        )
        if bool(bad_source.any()):
            raise ValueError(
                f"Behavior provenance mismatch in {temporal_path}: "
                f"{temporal.loc[bad_source, [*_KEY_COLUMNS, 'control_source', 'intervention_flag']].head(5).to_dict('records')}"
            )
        if "action_source" in temporal.columns:
            temporal["action_source"] = temporal["action_source"].map(_coerce_single_int).astype(np.int64)
        else:
            temporal["action_source"] = temporal["intervention_flag"].astype(np.int64)
        if "source_segment_index" in temporal.columns:
            temporal["source_segment_index"] = temporal["source_segment_index"].map(_coerce_single_int).astype(np.int64)
        else:
            temporal["source_segment_index"] = 0

        compare_cols = ["intervention_flag", "action_source", "source_segment_index"]
        merged = labels.merge(
            temporal[[*_KEY_COLUMNS, *compare_cols]],
            on=_KEY_COLUMNS,
            how="outer",
            validate="one_to_one",
            suffixes=("_data", "_temporal"),
            indicator=True,
        )
        if not bool((merged["_merge"] == "both").all()):
            raise ValueError(f"Temporal stitch key set does not match dataset frames: {dataset_path}")
        for col in compare_cols:
            mismatch = merged[f"{col}_data"] != merged[f"{col}_temporal"]
            if bool(mismatch.any()):
                raise ValueError(
                    f"Temporal stitch {col} differs from data parquet in {dataset_path}: "
                    f"{merged.loc[mismatch, _KEY_COLUMNS].head(5).to_dict('records')}"
                )
        temporal_checked = True

    intervention_frames = int(labels["intervention_flag"].sum())
    audit = {
        "frames": int(len(labels)),
        "policy_frames": int(len(labels) - intervention_frames),
        "intervention_frames": intervention_frames,
        "intervention_feature_present": bool(intervention_present),
        "action_source_feature_present": bool(action_source_present),
        "source_segment_index_feature_present": bool(source_segment_present),
        "temporal_sidecar_checked": bool(temporal_checked),
        "provenance_intervention_frames": provenance_expected_intervention,
    }
    return labels, audit


def select_threshold_calibration_scores(
    dataset_path: Path,
    advantages_df: pd.DataFrame,
    *,
    score_column: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return continuous scores for every active-control frame.

    Switch-wait frames are absent from the finalized dataset, so no additional
    controller-switch eligibility mask is needed.
    """
    if score_column not in advantages_df.columns:
        raise ValueError(f"advantages dataframe missing {score_column!r}")
    _validate_unique_keys(advantages_df, where="advantages dataframe")
    labels, audit = load_intervention_labels(Path(dataset_path))
    scores = advantages_df[[*_KEY_COLUMNS, score_column]].copy()
    merged = scores.merge(labels[_KEY_COLUMNS], on=_KEY_COLUMNS, how="outer", validate="one_to_one", indicator=True)
    if len(merged) != len(labels) or not bool((merged["_merge"] == "both").all()):
        raise ValueError(f"Threshold-calibration advantage/data key set mismatch for {dataset_path}")
    values = scores[score_column].to_numpy(dtype=np.float64)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("Threshold-calibration scores must be finite and one-dimensional")
    if values.size == 0:
        raise ValueError(f"No threshold-calibration frames in {dataset_path}")
    return values, {**audit, "threshold_calibration_frames": int(values.size), "threshold_excluded_frames": 0}


def build_intervention_aware_advantages(
    dataset_path: Path,
    advantages_df: pd.DataFrame,
    threshold: float,
    *,
    dataset_type: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build final RECAP binary labels while preserving continuous advantage."""
    save_df = advantages_df.copy()
    _validate_unique_keys(save_df, where="advantages dataframe")
    if "advantage_continuous" not in save_df.columns:
        if "advantage" not in save_df.columns:
            raise ValueError("advantages dataframe needs advantage or advantage_continuous")
        save_df.rename(columns={"advantage": "advantage_continuous"}, inplace=True)
    elif "advantage" in save_df.columns:
        save_df.drop(columns=["advantage"], inplace=True)

    continuous = save_df["advantage_continuous"].to_numpy(dtype=np.float64)
    if continuous.ndim != 1 or not np.all(np.isfinite(continuous)):
        raise ValueError("advantage_continuous must be a finite 1-D array")

    labels, label_audit = load_intervention_labels(Path(dataset_path))
    merged = save_df.merge(labels, on=_KEY_COLUMNS, how="outer", validate="one_to_one", indicator=True)
    if len(merged) != len(save_df) or not bool((merged["_merge"] == "both").all()):
        missing_in_data = merged.loc[merged["_merge"] == "left_only", _KEY_COLUMNS].head(5).to_dict("records")
        missing_in_adv = merged.loc[merged["_merge"] == "right_only", _KEY_COLUMNS].head(5).to_dict("records")
        raise ValueError(
            "Advantage/data key mismatch: "
            f"advantages_only={missing_in_data}, data_only={missing_in_adv}"
        )
    merged.drop(columns=["_merge"], inplace=True)

    order = save_df[_KEY_COLUMNS].copy()
    order["_row_order"] = np.arange(len(order), dtype=np.int64)
    merged = order.merge(merged, on=_KEY_COLUMNS, how="left", validate="one_to_one").sort_values("_row_order")
    merged.drop(columns=["_row_order"], inplace=True)
    merged.reset_index(drop=True, inplace=True)

    continuous = merged["advantage_continuous"].to_numpy(dtype=np.float64)
    threshold_positive = np.asarray(apply_boolean_label(continuous, float(threshold), inclusive=True), dtype=bool)
    forced_positive = merged["intervention_flag"].to_numpy(dtype=bool)
    is_sft = (dataset_type or "").lower() == "sft"
    final_positive = (
        np.ones(len(merged), dtype=bool)
        if is_sft
        else np.asarray(apply_forced_positive_override(threshold_positive, forced_positive), dtype=bool)
    )
    if bool(np.any(forced_positive & ~final_positive)):
        raise AssertionError("An intervention frame became negative after forced-positive override")

    merged["label_threshold"] = float(threshold)
    merged["threshold_positive"] = threshold_positive
    merged["forced_positive"] = forced_positive
    merged["advantage"] = final_positive
    if is_sft:
        merged["positive_reason"] = np.where(forced_positive, "sft+intervention", "sft")
    else:
        reason = np.full(len(merged), "negative", dtype=object)
        reason[threshold_positive & ~forced_positive] = "threshold"
        reason[~threshold_positive & forced_positive] = "intervention"
        reason[threshold_positive & forced_positive] = "threshold+intervention"
        merged["positive_reason"] = reason

    audit = {
        **label_audit,
        "dataset_type": dataset_type,
        "threshold": float(threshold),
        "threshold_positive_frames": int(threshold_positive.sum()),
        "forced_positive_frames": int(forced_positive.sum()),
        "forced_positive_uplift_frames": int((forced_positive & ~threshold_positive).sum()),
        "intervention_already_threshold_positive_frames": int((forced_positive & threshold_positive).sum()),
        "final_positive_frames": int(final_positive.sum()),
        "final_negative_frames": int((~final_positive).sum()),
        "intervention_negative_frames": int((forced_positive & ~final_positive).sum()),
    }
    return merged, audit


def validate_intervention_advantage_dataframe(
    dataset_path: Path,
    advantages_df: pd.DataFrame,
    *,
    dataset_type: str | None = None,
) -> dict[str, Any]:
    """Fail closed if a saved sidecar violates the intervention-label contract."""
    required = {
        *_KEY_COLUMNS,
        "advantage_continuous",
        "label_threshold",
        "threshold_positive",
        "intervention_flag",
        "forced_positive",
        "advantage",
        "positive_reason",
    }
    missing = required - set(advantages_df.columns)
    if missing:
        raise ValueError(f"Advantage sidecar missing columns: {sorted(missing)}")
    _validate_unique_keys(advantages_df, where="saved advantage sidecar")

    labels, label_audit = load_intervention_labels(Path(dataset_path))
    left = advantages_df.copy()
    for col in ("threshold_positive", "intervention_flag", "forced_positive", "advantage"):
        left[col] = left[col].map(_coerce_single_bool).astype(bool)
    if "action_source" in left.columns:
        left["action_source"] = left["action_source"].map(_coerce_single_int).astype(np.int64)
    if "source_segment_index" in left.columns:
        left["source_segment_index"] = left["source_segment_index"].map(_coerce_single_int).astype(np.int64)

    compare_cols = ["intervention_flag"]
    for optional in ("action_source", "source_segment_index"):
        if optional in left.columns:
            compare_cols.append(optional)
    merged = left.merge(
        labels[[*_KEY_COLUMNS, *compare_cols]],
        on=_KEY_COLUMNS,
        how="outer",
        validate="one_to_one",
        suffixes=("_sidecar", "_data"),
        indicator=True,
    )
    if len(merged) != len(labels) or not bool((merged["_merge"] == "both").all()):
        raise ValueError("Saved advantage sidecar key set does not exactly match dataset")
    for col in compare_cols:
        if bool((merged[f"{col}_sidecar"] != merged[f"{col}_data"]).any()):
            raise ValueError(f"Saved advantage {col} differs from dataset")
    if bool((merged["forced_positive"] != merged["intervention_flag_data"]).any()):
        raise ValueError("forced_positive must exactly equal intervention_flag")
    if bool((merged["intervention_flag_data"] & ~merged["advantage"]).any()):
        raise ValueError("Saved advantage sidecar contains negative intervention frames")

    thresholds = merged["label_threshold"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(thresholds)) or not np.all(thresholds == thresholds[0]):
        raise ValueError("label_threshold must be one finite constant for the entire sidecar")
    continuous = merged["advantage_continuous"].to_numpy(dtype=np.float64)
    recomputed_threshold_positive = continuous >= float(thresholds[0])
    if bool(np.any(recomputed_threshold_positive != merged["threshold_positive"].to_numpy(dtype=bool))):
        raise ValueError("threshold_positive is inconsistent with advantage_continuous/label_threshold")

    is_sft = (dataset_type or "").lower() == "sft"
    expected_final = (
        np.ones(len(merged), dtype=bool)
        if is_sft
        else np.asarray(
            apply_forced_positive_override(
                merged["threshold_positive"].to_numpy(dtype=bool),
                merged["forced_positive"].to_numpy(dtype=bool),
            ),
            dtype=bool,
        )
    )
    if bool(np.any(expected_final != merged["advantage"].to_numpy(dtype=bool))):
        raise ValueError("Final advantage is not threshold_positive OR forced_positive")

    expected_reason = np.empty(len(merged), dtype=object)
    intervention = merged["intervention_flag_data"].to_numpy(dtype=bool)
    threshold_positive = merged["threshold_positive"].to_numpy(dtype=bool)
    if is_sft:
        expected_reason[:] = "sft"
        expected_reason[intervention] = "sft+intervention"
    else:
        expected_reason[:] = "negative"
        expected_reason[threshold_positive & ~intervention] = "threshold"
        expected_reason[~threshold_positive & intervention] = "intervention"
        expected_reason[threshold_positive & intervention] = "threshold+intervention"
    if bool(np.any(expected_reason != merged["positive_reason"].astype(str).to_numpy())):
        raise ValueError("positive_reason is inconsistent with final RECAP labels")
    if not np.all(np.isfinite(continuous)):
        raise ValueError("Non-finite advantage_continuous in saved sidecar")

    return {
        **label_audit,
        "final_positive_frames": int(merged["advantage"].sum()),
        "final_negative_frames": int((~merged["advantage"]).sum()),
        "intervention_negative_frames": 0,
        "validation_passed": True,
    }


__all__ = [
    "build_intervention_aware_advantages",
    "has_intervention_contract",
    "load_intervention_labels",
    "select_threshold_calibration_scores",
    "validate_intervention_advantage_dataframe",
]
