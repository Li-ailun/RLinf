# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Local, transactional continuation of real v2.1 exports; never real recordings."""

import hashlib
import json
import os
import shutil

import av
import cv2
import pyarrow.parquet as pq
import pytest
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from test_r1pro_dual_interface_data import (
    _identity_stats,
    _offline_sft_tokenizer,  # noqa: F401 -- shared offline pytest fixture
    _sft_config,
    _stage,
)

from datasets import config as hf_datasets_config
from examples.offline_rl.advantage_labeling.recap.process import compute_returns
from myscripts.record_tools import finalize_lerobot_dataset as finalizer
from myscripts.record_tools import recap_export_transaction as transaction
from rlinf.data.datasets.openpi_rlinf import (
    build_openpi_rlinf_sft_dataloader,
    get_official_openpi_sft_num_batches,
)
from rlinf.data.datasets.recap.value_dataset import ValueDataset


def _digest_tree(root):
    return {
        str(path.relative_to(root)): (
            hashlib.sha256(path.read_bytes()).hexdigest(),
            path.stat().st_mtime_ns,
        )
        for path in root.rglob("*")
        if path.is_file()
    }


def _resize_raw(root):
    for path in root.rglob("*.jpg"):
        assert cv2.imwrite(str(path), cv2.resize(cv2.imread(str(path)), (96, 64)))


@pytest.fixture
def raw(tmp_path, monkeypatch):
    monkeypatch.setattr(hf_datasets_config, "HF_DATASETS_CACHE", tmp_path / "arrow")
    root = _stage(tmp_path / "raw", native=False)
    _resize_raw(root)
    return root


def _add_episode(raw, tmp_path, name="aaa", prompt="a third task"):
    seed = _stage(tmp_path / f"seed_{name}", native=False, correction=False)
    source = finalizer.discover_episodes(seed)[0]
    destination = raw / "success" / name
    shutil.copytree(source, destination)
    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["prompt"] = prompt
    manifest_path.write_text(json.dumps(manifest))
    _resize_raw(destination)
    return destination


def _convert(raw, output, **kwargs):
    return finalizer.convert_dataset(
        raw, output, "test/incremental", image_writer_threads=2, **kwargs
    )


@pytest.mark.parametrize("storage", ["image", "video"])
@pytest.mark.parametrize("layout", ["16d", "20d"])
def test_append_preserves_old_media_and_indices_and_is_idempotent(
    raw, tmp_path, monkeypatch, storage, layout
):
    output = tmp_path / "export"
    options = {"action_layout": layout, "image_storage": storage}
    assert _convert(raw, output, **options) == (2, 4)
    before = _digest_tree(output)
    old_sidecar = (output / "meta/recap_temporal_stitch.jsonl").read_bytes()
    old_tasks = (output / "meta/tasks.jsonl").read_bytes()
    _add_episode(raw, tmp_path)  # Sorts BEFORE old correction/success and failure.
    assert _convert(raw, output, **options) == (3, 5)
    after = _digest_tree(output)
    for name, identity in before.items():
        if name.startswith(("data/", "videos/", "images/")):
            assert after[name] == identity
    assert (
        (output / "meta/recap_temporal_stitch.jsonl")
        .read_bytes()
        .startswith(old_sidecar)
    )
    assert (output / "meta/tasks.jsonl").read_bytes().startswith(old_tasks)
    info = json.loads((output / "meta/info.json").read_text())
    assert (info["total_episodes"], info["total_frames"], info["total_tasks"]) == (
        3,
        5,
        3,
    )
    assert info["splits"] == {"train": "0:3"}
    rows = pq.read_table(output / "data/chunk-000/episode_000002.parquet")
    assert rows["episode_index"].to_pylist() == [2]
    assert rows["index"].to_pylist() == [4]
    assert rows["frame_index"].to_pylist() == [0]
    assert rows["task_index"].to_pylist() == [2]
    assert rows["timestamp"].to_pylist() == [0.0]
    assert rows["done"].to_pylist() == [True]
    assert rows["is_success"].to_pylist() == [True]
    reader = LeRobotDataset("test/incremental", root=output, download_videos=False)
    assert len(reader) == 5
    assert reader[4]["observation.state"].shape == (int(layout[:-1]),)
    assert all(
        reader[4][key].shape == (3, 64, 96)
        for key in finalizer.CAMERA_FEATURES.values()
    )
    assert reader.meta.stats["action"]["count"].item() == 5

    # A no-op must neither re-encode nor rewrite metadata, media or the new index.
    def no_encoding(*args, **kwargs):
        raise AssertionError("idempotent conversion must not inspect the AV1 encoder")

    monkeypatch.setattr(av, "Codec", no_encoding)
    assert _convert(raw, output, **options) == (3, 5)
    assert _digest_tree(output) == after


def test_legacy_output_adopts_old_indices_without_an_incremental_index(raw, tmp_path):
    output = tmp_path / "export"
    _convert(raw, output, action_layout="16d")
    (output / "meta/recap_export_index.json").unlink(missing_ok=True)
    old_payload = (output / "data/chunk-000/episode_000001.parquet").read_bytes()
    # basename episode000 is already used by old correction/success and failure.
    _add_episode(raw, tmp_path, name="episode000")
    assert _convert(raw, output, action_layout="16d") == (3, 5)
    assert (
        output / "data/chunk-000/episode_000001.parquet"
    ).read_bytes() == old_payload
    index = json.loads((output / "meta/recap_export_index.json").read_text())
    assert [entry["episode_index"] for entry in index["episodes"]] == [0, 1, 2]
    assert len({entry["raw_episode_path"] for entry in index["episodes"]}) == 3


@pytest.mark.parametrize("legacy", [False, True])
def test_changed_known_raw_action_is_rejected_without_output_mutation(
    raw, tmp_path, legacy
):
    output = tmp_path / "export"
    _convert(raw, output, action_layout="16d")
    if legacy:
        (output / "meta/recap_export_index.json").unlink(missing_ok=True)
    before = _digest_tree(output)
    episode = finalizer.discover_episodes(raw)[0]
    path = episode / "frames.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    records[0]["action20"][0] += 1
    path.write_text("".join(json.dumps(row) + "\n" for row in records))
    with pytest.raises(ValueError, match="changed|mismatch|fingerprint"):
        _convert(raw, output, action_layout="16d")
    assert _digest_tree(output) == before


def test_append_rejects_derived_returns_without_removing_them(raw, tmp_path):
    output = tmp_path / "export"
    _convert(raw, output, action_layout="16d")
    compute_returns.process_dataset(
        output, None, "rollout", gamma=1.0, failure_reward=-300, num_workers=1
    )
    before = _digest_tree(output)
    assert _convert(raw, output, action_layout="16d") == (2, 4)
    _add_episode(raw, tmp_path)
    with pytest.raises(ValueError, match="returns|derived|frozen"):
        _convert(raw, output, action_layout="16d")
    assert _digest_tree(output) == before


def test_failed_append_keeps_previous_dataset_and_retry_appends_once(
    raw, tmp_path, monkeypatch
):
    output = tmp_path / "export"
    _convert(raw, output, action_layout="16d", image_storage="video")
    before = _digest_tree(output)
    _add_episode(raw, tmp_path, name="aaa")
    _add_episode(raw, tmp_path, name="bbb")
    encode = LeRobotDataset.encode_episode_videos

    def fail_second_new(self, episode_index):
        if episode_index == 3:
            raise RuntimeError("second new episode failed")
        return encode(self, episode_index)

    with monkeypatch.context() as patch:
        patch.setattr(LeRobotDataset, "encode_episode_videos", fail_second_new)
        with pytest.raises(RuntimeError, match="second new episode"):
            _convert(raw, output, action_layout="16d", image_storage="video")
    # The first new episode is an independent durable commit, even though the
    # second one failed. Previously published media are never rewritten.
    after = _digest_tree(output)
    for name, identity in before.items():
        if name.startswith(("data/", "videos/", "images/")):
            assert after[name] == identity
    assert len(LeRobotDataset("test/incremental", root=output)) == 5
    first_new = after["data/chunk-000/episode_000002.parquet"]
    assert _convert(raw, output, action_layout="16d", image_storage="video") == (4, 6)
    assert _digest_tree(output)["data/chunk-000/episode_000002.parquet"] == first_new


@pytest.mark.parametrize(
    "override",
    [
        {"fps": 30},
        {"action_layout": "20d"},
        {"image_storage": "video"},
        {"action_horizon": 20},
        {"temporal_max_jitter_ms": 40},
    ],
)
def test_incompatible_conversion_options_are_rejected_before_writing(
    raw, tmp_path, override
):
    output = tmp_path / "export"
    _convert(raw, output, action_layout="16d")
    _add_episode(raw, tmp_path)
    before = _digest_tree(output)
    with pytest.raises(ValueError, match="mismatch"):
        _convert(raw, output, **{"action_layout": "16d", **override})
    assert _digest_tree(output) == before


@pytest.mark.parametrize(
    "mutation", ["timestamp_dtype", "duplicate_tasks", "extra_data"]
)
def test_corrupt_existing_metadata_is_rejected_before_writer_creation(
    raw, tmp_path, monkeypatch, mutation
):
    output = tmp_path / "export"
    _convert(raw, output, action_layout="16d")
    _add_episode(raw, tmp_path)
    if mutation == "timestamp_dtype":
        path = output / "meta/info.json"
        info = json.loads(path.read_text())
        info["features"]["timestamp"]["dtype"] = "float64"
        path.write_text(json.dumps(info))
    elif mutation == "duplicate_tasks":
        path = output / "meta/tasks.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[1]["task"] = rows[0]["task"]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    else:
        shutil.copyfile(
            output / "data/chunk-000/episode_000000.parquet",
            output / "data/extra.parquet",
        )
    before = _digest_tree(output)

    def no_writer(*args, **kwargs):
        raise AssertionError("corrupt export must be rejected before writer creation")

    monkeypatch.setattr(finalizer, "_write_dataset", no_writer)
    with pytest.raises(ValueError, match="mismatch|unindexed|duplicate"):
        _convert(raw, output, action_layout="16d")
    assert _digest_tree(output) == before


def test_publication_failure_preserves_old_export_and_can_retry(
    raw, tmp_path, monkeypatch
):
    output = tmp_path / "export"
    _convert(raw, output, action_layout="16d")
    before = _digest_tree(output)
    _add_episode(raw, tmp_path)

    def fail(*args, **kwargs):
        raise OSError("atomic publication unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(transaction, "_publish_directory", fail)
        with pytest.raises(OSError, match="publication"):
            _convert(raw, output, action_layout="16d")
    assert _digest_tree(output) == before
    assert _convert(raw, output, action_layout="16d") == (3, 5)


def test_same_output_lock_rejects_concurrent_converter(raw, tmp_path):
    output = tmp_path / "export"
    _convert(raw, output, action_layout="16d")
    before = _digest_tree(output)
    with transaction.export_lock(output):
        with pytest.raises(RuntimeError, match="Another conversion"):
            _convert(raw, output, action_layout="16d")
    assert _digest_tree(output) == before


@pytest.mark.parametrize("mutation", ["image", "missing", "duplicate_id", "repo_id"])
def test_source_identity_conflicts_preserve_export(raw, tmp_path, mutation):
    output = tmp_path / "export"
    _convert(raw, output, action_layout="16d")
    before = _digest_tree(output)
    old_episode = finalizer.discover_episodes(raw)[0]
    if mutation == "image":
        image = next(old_episode.rglob("*.jpg"))
        image.write_bytes(image.read_bytes() + b"modified")
    elif mutation == "missing":
        shutil.move(str(old_episode), tmp_path / "removed_episode")
    elif mutation == "duplicate_id":
        shutil.copytree(old_episode, old_episode.with_name("duplicate"))
    with pytest.raises(ValueError, match="changed|missing|Duplicate|repo_id"):
        if mutation == "repo_id":
            finalizer.convert_dataset(raw, output, "test/wrong", action_layout="16d")
        else:
            _convert(raw, output, action_layout="16d")
    assert _digest_tree(output) == before


def test_first_conversion_failure_does_not_expose_partial_output(
    raw, tmp_path, monkeypatch
):
    output = tmp_path / "export"

    def fail(*args, **kwargs):
        raise RuntimeError("initial video failed")

    monkeypatch.setattr(LeRobotDataset, "encode_episode_videos", fail)
    with pytest.raises(RuntimeError, match="initial video"):
        _convert(raw, output, action_layout="16d", image_storage="video")
    assert not output.exists()


@pytest.mark.parametrize(
    "mutation",
    [
        "absolute_data",
        "absolute_video",
        "chunk_size",
        "future_image",
        "missing_stats",
        "wrong_stats_count",
    ],
)
def test_append_preflight_rejects_unsafe_paths_and_stats(
    raw, tmp_path, monkeypatch, mutation
):
    output = tmp_path / "export"
    options = {"action_layout": "16d", "image_storage": "video"}
    _convert(raw, output, **options)
    _add_episode(raw, tmp_path)
    if mutation in {"absolute_data", "absolute_video", "chunk_size"}:
        path = output / "meta/info.json"
        info = json.loads(path.read_text())
        if mutation == "chunk_size":
            info["chunks_size"] = 0
        else:
            key = "data_path" if mutation == "absolute_data" else "video_path"
            info[key] = str(output / info[key])
        path.write_text(json.dumps(info))
    elif mutation == "future_image":
        path = (
            output
            / "images/observation.images.cam_high/episode_000002/frame_000000.png"
        )
        path.parent.mkdir(parents=True)
        shutil.copyfile(next(raw.rglob("*.jpg")), path)
    else:
        path = output / "meta/episodes_stats.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if mutation == "missing_stats":
            del rows[0]["stats"]["action"]
        else:
            rows[0]["stats"]["action"]["count"] = [999]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    before = _digest_tree(output)

    def no_writer(*args, **kwargs):
        raise AssertionError("unsafe export must be rejected before writer creation")

    monkeypatch.setattr(finalizer, "_write_dataset", no_writer)
    with pytest.raises(ValueError, match="path|chunks|residual|stats"):
        _convert(raw, output, **options)
    assert _digest_tree(output) == before


def _set_round(episode, metadata):
    path = episode / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["metadata"].pop("round_id", None)
    manifest["metadata"].pop("policy_id", None)
    manifest["metadata"].update(metadata)
    path.write_text(json.dumps(manifest))


@pytest.mark.parametrize(
    "metadata",
    [{}, {"round_id": 1}, {"policy_id": "base"}, {"round_id": 2, "policy_id": "base"}],
)
def test_append_rejects_missing_or_different_round_policy_labels(
    raw, tmp_path, metadata
):
    output = tmp_path / "export"
    for episode in finalizer.discover_episodes(raw):
        _set_round(episode, {"round_id": 1, "policy_id": "base"})
    _convert(raw, output, action_layout="16d")
    before = _digest_tree(output)
    _set_round(_add_episode(raw, tmp_path), metadata)
    with pytest.raises(ValueError, match="round|policy"):
        _convert(raw, output, action_layout="16d")
    assert _digest_tree(output) == before


def test_legacy_adoption_rejects_changed_round_identity(raw, tmp_path):
    output = tmp_path / "export"
    _convert(raw, output, action_layout="16d")
    (output / "meta/recap_export_index.json").unlink()
    before = _digest_tree(output)
    for episode in finalizer.discover_episodes(raw):
        _set_round(episode, {"round_id": 2, "policy_id": "new"})
    with pytest.raises(ValueError, match="round|policy"):
        _convert(raw, output, action_layout="16d")
    assert _digest_tree(output) == before


@pytest.mark.parametrize(
    "reference", ["image_absolute", "image_parent", "segment_absolute"]
)
def test_source_references_must_stay_inside_fingerprinted_episode(
    raw, tmp_path, reference
):
    episode = finalizer.discover_episodes(raw)[0]
    if reference.startswith("image"):
        path = episode / "frames.jsonl"
        frames = [json.loads(line) for line in path.read_text().splitlines()]
        outside = tmp_path / "outside.jpg"
        shutil.copyfile(episode / frames[0]["images"]["cam_high"], outside)
        frames[0]["images"]["cam_high"] = (
            str(outside)
            if reference == "image_absolute"
            else os.path.relpath(outside, episode)
        )
        path.write_text("".join(json.dumps(row) + "\n" for row in frames))
    else:
        path = episode / "manifest.json"
        manifest = json.loads(path.read_text())
        relative = manifest["intervention_segments"][0]["relative_path"]
        outside = tmp_path / "outside_segment"
        shutil.copytree(episode / relative, outside)
        manifest["intervention_segments"][0]["relative_path"] = str(outside)
        path.write_text(json.dumps(manifest))
        timeline = episode / "timeline.jsonl"
        timeline.write_text(
            timeline.read_text().replace(
                relative + "/frames.jsonl", str(outside) + "/frames.jsonl"
            )
        )
    output = tmp_path / "export"
    with pytest.raises(ValueError, match="relative|escape|outside"):
        _convert(raw, output, action_layout="16d")
    assert not output.exists()


@pytest.mark.parametrize("version", ["0fc8062c", "228a9f67"])
def test_historical_v4_exports_append_without_rewriting_old_audit(
    raw, tmp_path, version
):
    output = tmp_path / "export"
    layout = "20d" if version == "228a9f67" else "16d"
    _convert(raw, output, action_layout=layout)
    (output / "meta/recap_export_index.json").unlink()
    missing_provenance = {"source_intervention_action_layouts"}
    missing_audit = {"intervention_action_layout", "intervention_torso_audit"}
    if version == "228a9f67":
        missing_provenance |= {
            "exported_action_layout",
            "exported_action_semantics",
            "image_storage",
            "raw_action_layout",
            "source_policy_action_layouts",
        }
        missing_audit |= {"policy_action_layout", "policy_torso_commanded"}
    path = output / "meta/recap_provenance.json"
    provenance = json.loads(path.read_text())
    path.write_text(
        json.dumps({k: v for k, v in provenance.items() if k not in missing_provenance})
    )
    audit = output / "meta/recap_temporal_stitch.jsonl"
    rows = [json.loads(line) for line in audit.read_text().splitlines()]
    audit.write_text(
        "".join(
            json.dumps({k: v for k, v in row.items() if k not in missing_audit}) + "\n"
            for row in rows
        )
    )
    old_audit = audit.read_bytes()
    _add_episode(raw, tmp_path)
    assert _convert(raw, output, action_layout=layout) == (3, 5)
    assert audit.read_bytes().startswith(old_audit)
    after = _digest_tree(output)
    assert _convert(raw, output, action_layout=layout) == (3, 5)
    assert _digest_tree(output) == after


@pytest.mark.parametrize("isolated", [False, True])
def test_historical_mixed_source_layouts_survive_worker_reload(raw, tmp_path, isolated):
    output = tmp_path / "export"
    _convert(raw, output, action_layout="16d")
    (output / "meta/recap_export_index.json").unlink()
    path = output / "meta/recap_provenance.json"
    provenance = json.loads(path.read_text())
    provenance.pop("source_intervention_action_layouts")
    path.write_text(json.dumps(provenance))
    audit = output / "meta/recap_temporal_stitch.jsonl"
    rows = [json.loads(line) for line in audit.read_text().splitlines()]
    audit.write_text(
        "".join(
            json.dumps(
                {
                    k: v
                    for k, v in row.items()
                    if k
                    not in {"intervention_action_layout", "intervention_torso_audit"}
                }
            )
            + "\n"
            for row in rows
        )
    )
    # Add native16 correction/failure episodes after the old robot20 sources.
    previous_sources = set(finalizer.discover_episodes(raw))
    _stage(raw.parent, native=True)
    for episode in set(finalizer.discover_episodes(raw)) - previous_sources:
        manifest_path = episode / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["metadata"]["intervention_action_layout"] = "r1pro_16d_left_first"
        manifest["metadata"]["intervention_torso_audit"] = "feedback_only"
        manifest_path.write_text(json.dumps(manifest))
        for segment in manifest.get("intervention_segments", []):
            frames_path = episode / segment["relative_path"] / "frames.jsonl"
            frames = [json.loads(line) for line in frames_path.read_text().splitlines()]
            for frame in frames:
                frame["intervention_action20"][16:] = frame["state20"][16:]
            frames_path.write_text(
                "".join(json.dumps(frame) + "\n" for frame in frames)
            )
        _resize_raw(episode)
    assert _convert(raw, output, action_layout="16d", isolate_episodes=isolated) == (
        4,
        8,
    )
    provenance = json.loads(path.read_text())
    assert provenance["source_intervention_action_layouts"] == [
        "r1pro_16d_left_first",
        "r1pro_20d_right_first",
    ]
    _add_episode(raw, tmp_path)
    assert _convert(raw, output, action_layout="16d") == (5, 9)


@pytest.mark.parametrize("storage", ["image", "video"])
@pytest.mark.parametrize("layout", ["16d", "20d"])
@pytest.mark.usefixtures("_offline_sft_tokenizer")
def test_appended_dataset_returns_value_and_official_sft_loaders(
    raw, tmp_path, layout, storage
):
    output = tmp_path / "export"
    options = {"action_layout": layout, "image_storage": storage}
    _convert(raw, output, **options)
    _add_episode(raw, tmp_path)
    _convert(raw, output, **options)
    compute_returns.process_dataset(
        output, None, "rollout", gamma=1.0, failure_reward=-300, num_workers=1
    )
    sidecar = pq.read_table(output / "meta/returns.parquet").to_pandas()
    assert sidecar["return"].tolist() == [-2, -1, 0, -300, 0]
    assert not sidecar.duplicated(["episode_index", "frame_index"]).any()
    value = ValueDataset(
        str(output),
        "r1pro_16d" if layout == "16d" else "r1pro",
        "pi05",
        action_horizon=50,
    )
    assert [value[i]["target_values"] for i in range(len(value))] == [
        -2,
        -1,
        0,
        -300,
        0,
    ]
    assert value[4]["prompt"] == "a third task"
    assert set(value[4]["images"]) == {
        "base_0_rgb",
        "left_wrist_0_rgb",
        "right_wrist_0_rgb",
    }
    config_name = "pi05_r1pro_16d_delta" if layout == "16d" else "pi05_r1pro"
    cfg = _sft_config(tmp_path, config_name, _identity_stats(int(layout[:-1])))
    loader, _ = build_openpi_rlinf_sft_dataloader(cfg, 1, 0, output, eval_dataset=True)
    # The official training iterator cycles forever, including eval shuffle=False.
    assert get_official_openpi_sft_num_batches(loader) == 5
    iterator = iter(loader)
    batches = [next(iterator) for _ in range(5)]
    assert len(batches) == 5
    for observation, actions in batches:
        assert observation.state.shape == (1, 32)
        assert actions.shape == (1, 50, 32)
        assert set(observation.images) == {
            "base_0_rgb",
            "left_wrist_0_rgb",
            "right_wrist_0_rgb",
        }
