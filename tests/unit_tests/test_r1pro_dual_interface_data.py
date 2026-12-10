# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Exercise the real R1 Pro staging, LeRobot export, and training loaders."""

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from omegaconf import OmegaConf

from datasets import config as hf_datasets_config
from examples.offline_rl.advantage_labeling.recap.process import (
    compute_advantages,
    compute_returns,
)
from myscripts.record_tools import finalize_lerobot_dataset as finalizer
from myscripts.record_tools.episode_staging_writer import EpisodeStagingWriter
from openpi import transforms as openpi_transforms
from openpi.models.tokenizer import PaligemmaTokenizer
from rlinf.algorithms.offline.process.recap_intervention import (
    build_intervention_aware_advantages,
    load_intervention_labels,
    validate_intervention_advantage_dataframe,
)
from rlinf.data.datasets.openpi_rlinf import build_openpi_rlinf_sft_dataloader
from rlinf.data.datasets.recap.value_dataset import ValueDataset
from rlinf.models.embodiment.value_model.recap.checkpoint_utils import (
    build_input_transforms,
)


def _stage(
    root: Path, *, native: bool, correction: bool = True, first_outcome: str = "success"
) -> Path:
    metadata = {"execute": True, "rate_hz": 15.0}
    if native:
        metadata.update(
            policy_action_layout="r1pro_16d_left_first",
            policy_action_dim=16,
            policy_torso_commanded=False,
            policy_torso_audit="feedback_only",
            raw_action_layout="r1pro_20d_right_first",
        )
    images = {
        "cam_high": np.full((36, 64, 3), 30, dtype=np.uint8),
        "cam_left_wrist": np.full((48, 64, 3), 60, dtype=np.uint8),
        "cam_right_wrist": np.full((48, 64, 3), 90, dtype=np.uint8),
    }
    writer = EpisodeStagingWriter(root)

    def sample(tick, generation, mono, offset):
        return {
            "images": images,
            "state20": np.arange(20, dtype=np.float32) + offset,
            "timestamp_ns": mono + 10_000_000_000,
            "monotonic_timestamp_ns": mono,
            "control_tick_index": tick,
            "control_generation": generation,
        }

    def policy(tick, generation, mono, offset):
        action = np.arange(20, dtype=np.float32) + offset + 100
        if native:
            action[16:] -= 100  # Native policy waist entries are feedback, not targets.
        writer.append_frame(
            **sample(tick, generation, mono, offset),
            action20=action,
            raw_action20=action + 500,
            policy_publish_monotonic_ns=mono + 1_000_000,
            safety="ok",
            action_chunk_index=0,
            policy_query_id=1,
        )

    writer.start(prompt="stack the plates", metadata=metadata)
    policy(0, 0, 1_000_000_000, 0)
    if correction:
        writer.start_intervention_segment(control_generation=1)
        writer.append_intervention_frame(
            **sample(1, 1, 2_000_000_000, 10),
            intervention_action20=np.arange(20, dtype=np.float32) + 200,
            intervention_action_timestamp_ns=1_999_000_000,
        )
        writer.end_intervention_segment()
        policy(2, 2, 3_000_000_000, 20)
    writer.pause_recording(outcome=first_outcome, reason="test")
    writer.finalize_accept(outcome=first_outcome)

    writer.start(prompt="stack the cups", metadata=metadata)
    policy(0, 0, 4_000_000_000, 30)
    writer.pause_recording(outcome="failure", reason="test")
    writer.finalize_accept(outcome="failure")
    return root / "accepted"


def _convert(staging, output, **kwargs):
    return finalizer.convert_dataset(
        staging, output, "test/r1pro", image_writer_threads=0, **kwargs
    )


@pytest.fixture(autouse=True)
def _isolated_arrow_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(
        hf_datasets_config, "HF_DATASETS_CACHE", tmp_path / "arrow_cache"
    )


@pytest.fixture
def native_export(tmp_path):
    staging = _stage(tmp_path / "staging", native=True)
    output = tmp_path / "lerobot"
    assert _convert(staging, output, action_layout="16d") == (2, 4)
    return output


@pytest.mark.parametrize("native", [False, True])
def test_r1pro_absolute_16d_export_keeps_behavior_order_and_outcomes(tmp_path, native):
    staging = _stage(tmp_path / "staging", native=native)
    output = tmp_path / "lerobot"
    assert _convert(staging, output, action_layout="16d") == (2, 4)

    info = json.loads((output / "meta/info.json").read_text())
    assert info["codebase_version"] == "v2.1"
    for key, prefix in (("observation.state", ""), ("action", "target_")):
        assert info["features"][key]["shape"] == [16]
        names = info["features"][key]["names"]
        assert [names[i] for i in (0, 7, 8, 15)] == [
            prefix + name
            for name in ("left_arm_j0", "left_gripper", "right_arm_j0", "right_gripper")
        ]

    reader = LeRobotDataset("test/r1pro", root=output, download_videos=False)
    left_first = np.array([8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7])
    for i, (state_offset, action_offset) in enumerate(
        [(0, 100), (10, 200), (20, 120), (30, 130)]
    ):
        row = reader[i]
        np.testing.assert_array_equal(
            row["observation.state"], left_first + state_offset
        )
        np.testing.assert_array_equal(row["action"], left_first + action_offset)
        assert row["action"].numpy().dtype == np.float32
        assert row["index"].item() == i
        assert row["episode_index"].item() == (i == 3)
        assert row["frame_index"].item() == i % 3
        assert row["timestamp"].item() == pytest.approx((i % 3) / 15)
        assert row["done"].item() is (i >= 2)
        assert row["is_success"].item() is (i < 3)
        assert row["intervention_flag"].item() is (i == 1)
        assert row["action_source"].item() == (i == 1)
        assert row["source_segment_index"].item() == i % 3
        assert row["task"] == ("stack the cups" if i == 3 else "stack the plates")
        for camera, height, color in (
            ("cam_high", 360, 30),
            ("cam_left_wrist", 480, 60),
            ("cam_right_wrist", 480, 90),
        ):
            pixels = row[f"observation.images.{camera}"]
            assert pixels.shape == (3, height, 640)
            np.testing.assert_allclose(pixels[:, 0, 0].numpy(), color / 255)

    provenance = json.loads((output / "meta/recap_provenance.json").read_text())
    assert provenance["raw_action_layout"] == "r1pro_20d_right_first"
    assert provenance["exported_action_layout"] == "r1pro_16d_left_first"
    assert (
        provenance["intervention_action_semantics"] == "absolute_robot_facing_target20"
    )
    temporal = [
        json.loads(line)
        for line in (output / "meta/recap_temporal_stitch.jsonl")
        .read_text()
        .splitlines()
    ]
    assert [row["transition_type"] for row in temporal] == [
        "none",
        "policy_to_intervention",
        "intervention_to_policy",
        "none",
    ]
    assert temporal[1]["transition_compressed_wait_ns"] > 900_000_000


def test_r1pro_native_16d_round_refuses_default_20d_export(tmp_path):
    # Place the native episodes after a valid old 20D success in discovery order.
    staging = _stage(tmp_path / "staging", native=False, correction=False)
    _stage(tmp_path / "staging", native=True)
    output = tmp_path / "lerobot"
    with pytest.raises(ValueError, match="16[Dd].*20[Dd]"):
        _convert(staging, output)
    assert not output.exists()


def test_r1pro_partial_native_manifest_cannot_fall_back_to_legacy(tmp_path):
    staging = _stage(tmp_path / "staging", native=True, correction=False)
    manifest_path = staging / "success/episode000/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    del manifest["metadata"]["policy_action_layout"]
    manifest_path.write_text(json.dumps(manifest))
    output = tmp_path / "lerobot"
    with pytest.raises(ValueError, match="Incomplete.*action layout metadata"):
        _convert(staging, output)
    assert not output.exists()


@pytest.mark.parametrize("has_core_layout", [False, True])
def test_r1pro_waist_audit_marker_cannot_export_20d(tmp_path, has_core_layout):
    staging = _stage(tmp_path / "staging", native=False, correction=False)
    manifest_path = staging / "success/episode000/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    metadata = manifest["metadata"]
    metadata["policy_torso_audit"] = "feedback_only"
    if has_core_layout:
        metadata.update(
            policy_action_layout="r1pro_20d_right_first",
            policy_action_dim=20,
            policy_torso_commanded=True,
            raw_action_layout="r1pro_20d_right_first",
        )
    manifest_path.write_text(json.dumps(manifest))
    output = tmp_path / "lerobot"
    with pytest.raises(ValueError, match="action layout metadata|policy_torso_audit"):
        _convert(staging, output)
    assert not output.exists()


def test_r1pro_legacy_default_export_keeps_20d_right_first_and_waist(tmp_path):
    staging = _stage(tmp_path / "staging", native=False)
    output = tmp_path / "lerobot"
    assert _convert(staging, output) == (2, 4)
    reader = LeRobotDataset("test/r1pro", root=output, download_videos=False)
    np.testing.assert_array_equal(reader[0]["action"], np.arange(100, 120))
    np.testing.assert_array_equal(reader[1]["action"], np.arange(200, 220))
    np.testing.assert_array_equal(reader[0]["observation.state"], np.arange(20))
    provenance = json.loads((output / "meta/recap_provenance.json").read_text())
    assert provenance["exported_action_layout"] == "r1pro_20d_right_first"


@pytest.mark.parametrize("fault", ["missing_audit", "layout_mismatch", "waist_target"])
def test_native_vr_audit_contract_fails_closed(tmp_path, fault):
    staging = _stage(tmp_path / "staging", native=True)
    episode = staging / "correction/success/episode000"
    manifest_path = episode / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["metadata"].update(
        intervention_action_layout="r1pro_16d_left_first",
        intervention_torso_audit="feedback_only",
    )
    if fault == "missing_audit":
        del manifest["metadata"]["intervention_torso_audit"]
    elif fault == "layout_mismatch":
        manifest["metadata"]["intervention_action_layout"] = "20d"
    manifest_path.write_text(json.dumps(manifest))
    # The fixture's intervention torso is a target, not matching its feedback.
    # Even correct native metadata must reject that as a forged audit contract.
    with pytest.raises(
        ValueError, match="intervention.*(audit|layout)|torso.*feedback"
    ):
        finalizer.load_episode(episode)


def test_r1pro_native_value_loader_joins_rollout_returns(native_export):
    compute_returns.process_dataset(
        native_export, None, "rollout", gamma=0.5, failure_reward=-5, num_workers=1
    )
    sidecar = pq.read_table(native_export / "meta/returns.parquet").to_pandas()
    np.testing.assert_array_equal(sidecar["return"], [-1.5, -1.0, 0.0, -5.0])
    dataset = ValueDataset(str(native_export), "r1pro_16d", "pi05", action_horizon=50)
    assert [dataset[i]["target_values"] for i in range(len(dataset))] == [
        -1.5,
        -1,
        0,
        -5,
    ]
    assert dataset[0]["prompt"] == "stack the plates"
    assert dataset[3]["prompt"] == "stack the cups"
    assert set(dataset[0]["images"]) == {
        "base_0_rgb",
        "left_wrist_0_rgb",
        "right_wrist_0_rgb",
    }
    with pytest.raises(ValueError, match="20D"):
        ValueDataset(str(native_export), "r1pro", "pi05")


def test_r1pro_native_advantage_obs_reaches_16d_critic_transform():
    sample = {
        **{
            f"observation.images.{camera}": np.zeros((8, 8, 3), dtype=np.uint8)
            for camera in ("cam_high", "cam_left_wrist", "cam_right_wrist")
        },
        "observation.state": np.arange(16, dtype=np.float32),
        "task": "stack the plates",
    }
    obs = compute_advantages.build_obs(sample, "r1pro_16d", {})
    transform = openpi_transforms.compose(
        build_input_transforms("r1pro_16d", "pi05", 32, None, None, False)
    )
    transformed = transform(obs)
    assert transformed["prompt"] == "stack the plates"
    assert set(transformed["image"]) == {
        "base_0_rgb",
        "left_wrist_0_rgb",
        "right_wrist_0_rgb",
    }
    np.testing.assert_array_equal(
        transformed["state"], np.r_[np.arange(16), np.zeros(16)]
    )
    with pytest.raises(ValueError, match="16"):
        transform({**obs, "state": np.arange(20, dtype=np.float32)})


def test_r1pro_native_critic_rejects_20d_norm_stats():
    norm_stats = {"state": openpi_transforms.NormStats(np.zeros(20), np.ones(20))}
    with pytest.raises(ValueError, match="16D.*norm.*state"):
        build_input_transforms("r1pro_16d", "pi05", 32, None, norm_stats, False)


def test_r1pro_native_critic_normalizes_using_state_only_stats():
    norm_stats = {"state": openpi_transforms.NormStats(np.ones(16), np.full(16, 2.0))}
    transform = openpi_transforms.compose(
        build_input_transforms("r1pro_16d", "pi0", 32, None, norm_stats, False)
    )
    obs = {
        "images": {"cam_high": np.zeros((8, 8, 3), dtype=np.uint8)},
        "state": np.full(16, 3.0),
    }
    np.testing.assert_allclose(
        transform(obs)["state"], np.r_[np.ones(16), np.zeros(16)], atol=1e-6
    )


@pytest.mark.parametrize("outcome", ["success", "failure"])
def test_r1pro_projected_advantage_join_keeps_intervention_positive(tmp_path, outcome):
    staging = _stage(tmp_path / "staging", native=True, first_outcome=outcome)
    native_export = tmp_path / "lerobot"
    assert _convert(staging, native_export, action_layout="16d") == (2, 4)
    # The converter visits autonomous failure before correction/failure.
    correction_episode = 0 if outcome == "success" else 1
    shard = sorted((native_export / "data").rglob("*.parquet"))[correction_episode]
    assert (
        pq.read_table(shard, columns=["is_success"])["is_success"].to_pylist()
        == [outcome == "success"] * 3
    )
    scores = pd.DataFrame(
        {
            "episode_index": [correction_episode] * 3 + [1 - correction_episode],
            "frame_index": [0, 1, 2, 0],
            "advantage_continuous": [-1.0]
            * 4,  # Explicit synthetic scores, not trained critic output.
        }
    )
    labels, _ = build_intervention_aware_advantages(
        native_export, scores, 0.0, dataset_type="rollout"
    )
    assert labels["advantage"].tolist() == [False, True, False, False]
    validate_intervention_advantage_dataframe(
        native_export, labels, dataset_type="rollout"
    )
    with pytest.raises(ValueError, match="key set"):
        validate_intervention_advantage_dataframe(
            native_export, labels.iloc[:-1], dataset_type="rollout"
        )
    with pytest.raises(ValueError, match="Duplicate"):
        validate_intervention_advantage_dataframe(
            native_export, pd.concat([labels, labels.iloc[:1]]), dataset_type="rollout"
        )
    (native_export / "meta/recap_temporal_stitch.jsonl").unlink()
    with pytest.raises(ValueError, match="missing temporal stitch sidecar"):
        load_intervention_labels(native_export)


@pytest.fixture
def _offline_sft_tokenizer(tmp_path, monkeypatch):
    # The real upstream tokenizer must be available offline; this test must never download it.
    cache = Path(os.getenv("OPENPI_DATA_HOME", "~/.cache/openpi")).expanduser()
    tokenizer_path = cache / "big_vision/paligemma_tokenizer.model"
    if not tokenizer_path.is_file():
        pytest.skip("cached PaliGemma tokenizer required for offline SFT integration")
    temp_cache = tmp_path / "openpi_cache"
    (temp_cache / "big_vision").mkdir(parents=True)
    shutil.copyfile(tokenizer_path, temp_cache / "big_vision/paligemma_tokenizer.model")
    monkeypatch.setenv("OPENPI_DATA_HOME", str(temp_cache))


def _identity_stats(width):
    return {
        name: {
            "mean": [0.0] * width,
            "std": [1.0] * width,
            "q01": [-1.0] * width,
            "q99": [1.0] * width,
        }
        for name in ("state", "actions")
    }


def _sft_config(tmp_path, config_name, stats):
    stats_dir = tmp_path / "stats"
    stats_dir.mkdir()
    (stats_dir / "norm_stats.json").write_text(json.dumps({"norm_stats": stats}))
    return OmegaConf.create(
        {
            "data": {"num_workers": 0},
            "actor": {
                "micro_batch_size": 1,
                "model": {
                    "model_type": "openpi_rlinf",
                    "model_path": str(tmp_path),
                    "num_action_chunks": 50,
                    "openpi": {
                        "config_name": config_name,
                        "model_action_dim": 32,
                    },
                    "openpi_data": {"norm_stats_path": str(stats_dir)},
                },
            },
        }
    )


@pytest.mark.parametrize(
    ("stats_case", "error_match"),
    [
        ("valid", None),
        ("wrong_layout", "16D.*norm.*state"),
        ("state_only", "16D.*norm.*actions"),
        ("action_key_typo", "16D.*norm.*actions"),
        ("nonfinite_quantile", "16D.*norm.*actions.q99.*finite"),
        ("missing_quantile", "16D.*norm.*actions.q01.*required"),
    ],
)
def test_r1pro_native_official_sft_loader_deltas_once_and_pads(
    native_export, tmp_path, _offline_sft_tokenizer, stats_case, error_match
):
    stats = _identity_stats(20 if stats_case == "wrong_layout" else 16)
    if stats_case == "state_only":
        del stats["actions"]
    elif stats_case == "action_key_typo":
        stats["action"] = stats.pop("actions")
    elif stats_case == "nonfinite_quantile":
        stats["actions"]["q99"][0] = float("nan")
    elif stats_case == "missing_quantile":
        del stats["actions"]["q01"]
    cfg = _sft_config(tmp_path, "pi05_r1pro_16d_delta", stats)
    if error_match is not None:
        with pytest.raises(ValueError, match=error_match):
            loader, _ = build_openpi_rlinf_sft_dataloader(
                cfg, 1, 0, native_export, eval_dataset=True
            )
            next(iter(loader))
        return
    loader, _ = build_openpi_rlinf_sft_dataloader(
        cfg, 1, 0, native_export, eval_dataset=True
    )
    batches = iter(loader)
    obs, actions = next(batches)
    assert obs.state.shape == (1, 32)
    assert actions.shape == (1, 50, 32)
    assert set(obs.images) == {"base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"}
    assert all(mask.item() for mask in obs.image_masks.values())
    assert obs.state[0, :16].tolist() == pytest.approx(
        [8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7], abs=1e-4
    )
    assert obs.state[0, 16:].count_nonzero().item() == 0
    tokens, _ = PaligemmaTokenizer(max_len=200).tokenize(
        "stack the plates", obs.state[0, :16].numpy()
    )
    assert np.array_equal(obs.tokenized_prompt[0], tokens)
    for step, (arm_delta, left_gripper, right_gripper) in enumerate(
        [(100, 115, 107), (200, 215, 207), (120, 135, 127)]
    ):
        assert actions[0, step, :16].tolist() == pytest.approx(
            [arm_delta] * 7 + [left_gripper] + [arm_delta] * 7 + [right_gripper],
            abs=2e-4,
        )
    assert actions[0, :, 16:].count_nonzero().item() == 0
    np.testing.assert_array_equal(
        actions[0, 2:].numpy(), actions[0, 2:3].numpy().repeat(48, axis=0)
    )
    next(batches)
    _, last_actions = next(batches)
    assert last_actions[0, -1, 0].item() == pytest.approx(100, abs=1e-4)


def test_r1pro_legacy_official_sft_loader_normalizes_waist_delta(
    tmp_path, _offline_sft_tokenizer
):
    staging = _stage(tmp_path / "staging", native=False)
    legacy_export = tmp_path / "lerobot"
    assert _convert(staging, legacy_export) == (2, 4)
    stats = _identity_stats(20)
    stats["state"]["q01"][16:] = [9.0] * 4
    stats["state"]["q99"][16:] = [13.0] * 4
    stats["actions"]["q01"][16:] = [80.0] * 4
    stats["actions"]["q99"][16:] = [120.0] * 4
    cfg = _sft_config(tmp_path, "pi05_r1pro", stats)
    loader, _ = build_openpi_rlinf_sft_dataloader(
        cfg, 1, 0, legacy_export, eval_dataset=True
    )
    batches = iter(loader)
    obs, actions = next(batches)
    assert obs.state.shape == (1, 32)
    assert actions.shape == (1, 50, 32)
    assert set(obs.images) == {"base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"}
    assert all(mask.item() for mask in obs.image_masks.values())
    assert obs.state[0, :20].tolist() == pytest.approx(
        [*range(16), 2.5, 3, 3.5, 4], abs=1e-4
    )
    assert obs.state[0, 20:].count_nonzero().item() == 0
    for step, (arm_delta, right_gripper, left_gripper, waist_scaled) in enumerate(
        [(100, 107, 115, 0.0), (200, 207, 215, 5.0), (120, 127, 135, 1.0)]
    ):
        assert actions[0, step, :20].tolist() == pytest.approx(
            [arm_delta] * 7
            + [right_gripper]
            + [arm_delta] * 7
            + [left_gripper]
            + [waist_scaled] * 4,
            abs=2e-4,
        )
    assert actions[0, :, 20:].count_nonzero().item() == 0
    np.testing.assert_array_equal(
        actions[0, 2:].numpy(), actions[0, 2:3].numpy().repeat(48, axis=0)
    )
    next(batches)
    _, last_actions = next(batches)
    assert last_actions[0, -1, 0].item() == pytest.approx(100, abs=1e-4)
