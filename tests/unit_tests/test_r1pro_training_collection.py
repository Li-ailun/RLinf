# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Collection tests use tiny real metadata trees, never formal recorded data."""

import copy
import json
import os
import subprocess
from pathlib import Path

import pytest
from omegaconf import OmegaConf


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def export_fixture(parent, name, round_id=1, task="hang screwdriver on tool rack"):
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = parent / name
    raw_path = f"/raw/task/round_{round_id:03d}/accepted/episode_0"
    cameras = [
        "observation.images.cam_high",
        "observation.images.cam_left_wrist",
        "observation.images.cam_right_wrist",
    ]
    names = [
        *(f"left_arm_j{i}" for i in range(7)),
        "left_gripper",
        *(f"right_arm_j{i}" for i in range(7)),
        "right_gripper",
    ]
    write_json(
        root / "meta/info.json",
        {
            "codebase_version": "v2.1",
            "fps": 15,
            "total_episodes": 1,
            "total_frames": 2,
            "total_tasks": 1,
            "total_videos": 3,
            "chunks_size": 1000,
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": {
                "observation.state": {
                    "dtype": "float32",
                    "shape": [16],
                    "names": names,
                },
                "action": {
                    "dtype": "float32",
                    "shape": [16],
                    "names": ["target_" + n for n in names],
                },
                **{
                    camera: {"dtype": "video", "shape": [3, 2, 2]} for camera in cameras
                },
            },
        },
    )
    write_json(root / "meta/tasks.jsonl", {"task_index": 0, "task": task})
    write_json(
        root / "meta/recap_provenance.json",
        {
            "schema": "recap_r1pro_provenance_v4_active_control_concat",
            "source_input": f"/raw/task/round_{round_id:03d}/accepted",
            "round_id": round_id,
            "policy_id": f"policy_{round_id}",
            "episodes": 1,
            "frames": 2,
            "fps": 15,
            "action_horizon": 50,
            "image_storage": "video",
            "temporal_stitch_sidecar": "recap_temporal_stitch.jsonl",
            "allow_dry_run": False,
            "allow_temporal_gaps": False,
            "timeline_semantics": "active_control_segments_concat",
            "transition_wait_recording": "excluded",
            "exported_action_layout": "r1pro_16d_left_first",
            "exported_action_semantics": "absolute_policy_facing_target16",
        },
    )
    write_json(
        root / "meta/recap_temporal_stitch_report.json",
        {
            "formal_conversion_passed": True,
            "episodes": [{"episode_index": 0, "episode_path": raw_path, "frames": 2}],
        },
    )
    write_json(
        root / "meta/recap_export_index.json",
        {
            "schema": "recap_r1pro_incremental_export_v1",
            "source_input": f"/raw/task/round_{round_id:03d}/accepted",
            "episodes": [
                {
                    "staging_episode_id": f"attempt_{round_id}",
                    "raw_episode_path": raw_path,
                    "sha256": str(round_id) * 64,
                    "episode_index": 0,
                    "frames": 2,
                }
            ],
        },
    )
    parquet = root / "data/chunk-000/episode_000000.parquet"
    parquet.parent.mkdir(parents=True)
    # Real Parquet footer, but no image/video decoding or model execution.
    pq.write_table(
        pa.table(
            {
                "observation.state": [[0.0] * 16] * 2,
                "action": [[0.0] * 16] * 2,
                "episode_index": [0, 0],
                "frame_index": [0, 1],
                "is_success": [True, True],
                "done": [False, True],
                "intervention_flag": [False, False],
            }
        ),
        parquet,
    )
    write_json(root / "meta/episodes.jsonl", {"episode_index": 0, "length": 2})
    write_json(root / "meta/episodes_stats.jsonl", {"episode_index": 0, "stats": {}})
    write_json(root / "meta/stats.json", {})
    write_json(root / "meta/recap_temporal_stitch.jsonl", {"episode_index": 0})
    for camera in cameras:
        video = root / f"videos/chunk-000/{camera}/episode_000000.mp4"
        video.parent.mkdir(parents=True)
        video.write_bytes(b"fixture-only-presence-and-inventory-no-video-decode")
    return root


def config_for(seed, tmp_path, **collection):
    return OmegaConf.create(
        {
            "r1pro_collection": {
                "mode": "all_rounds",
                "root": None,
                "manifest": str(tmp_path / "collection.json"),
                "cache_dir": str(tmp_path / "cache"),
                "tag": "round_002",
                "resolved": False,
                **collection,
            },
            "data": {
                "train_data_paths": [
                    {
                        "dataset_path": str(seed),
                        "type": "rollout",
                        "weight": 1.0,
                        "robot_type": "r1pro_16d",
                    }
                ],
                "eval_data_paths": [],
                "tag": "returns_v2",
                "advantage_tag": "round_002",
            },
            "advantage": {"returns_tag": "returns_v2", "tag": "round_002"},
        }
    )


def prepare(cfg, stage="returns", **kwargs):
    from rlinf.utils.r1pro_training_collection import prepare_collection

    return prepare_collection(cfg, stage, **kwargs)


def selected(result):
    return [Path(entry["dataset_path"]).name for entry in result["train_data_paths"]]


def test_discovers_all_rounds_but_not_other_tasks_layouts_or_temporary_exports(
    tmp_path,
):
    root = tmp_path / "data"
    r2 = export_fixture(root, "task_round_002", 2)
    export_fixture(root, "task_round_001", 1)
    export_fixture(root, "another_task", 3, "stack plates")
    twenty = export_fixture(root, "twenty_d", 4)
    p = twenty / "meta/recap_provenance.json"
    metadata = json.loads(p.read_text())
    metadata["exported_action_layout"] = "r1pro_20d_right_first"
    write_json(p, metadata)
    export_fixture(root, ".unfinished.export-xyz", 5)
    incomplete = root / "incomplete"
    write_json(incomplete / "meta/info.json", {})
    cfg = config_for(r2, tmp_path)
    before = OmegaConf.to_container(cfg, resolve=True)
    result = prepare(cfg)
    assert selected(result) == ["task_round_001", "task_round_002"]
    assert OmegaConf.to_container(cfg, resolve=True) == before
    assert not (tmp_path / "collection.json").exists()


@pytest.mark.parametrize("field", ["allow_dry_run", "allow_temporal_gaps"])
def test_unsafe_matching_exports_are_excluded_but_anchor_cannot_be_unsafe(
    tmp_path, field
):
    root = tmp_path / "data"
    seed = export_fixture(root, "r1")
    unsafe = export_fixture(root, "unsafe", 2)
    p = unsafe / "meta/recap_provenance.json"
    meta = json.loads(p.read_text())
    meta[field] = True
    write_json(p, meta)
    assert selected(prepare(config_for(seed, tmp_path))) == ["r1"]
    with pytest.raises(ValueError, match="anchor|provenance"):
        prepare(config_for(unsafe, tmp_path))


def test_eval_data_and_same_source_copies_are_excluded(tmp_path):
    root = tmp_path / "data"
    seed = export_fixture(root, "r1")
    evaluation = export_fixture(tmp_path / "heldout", "eval", 2)
    export_fixture(root, "eval_copy", 2)
    cfg = config_for(seed, tmp_path)
    cfg.data.eval_data_paths = [{"dataset_path": str(evaluation)}]
    assert selected(prepare(cfg)) == ["r1"]


@pytest.mark.parametrize(
    "missing",
    [
        "meta/episodes.jsonl",
        "meta/episodes_stats.jsonl",
        "meta/recap_temporal_stitch.jsonl",
        "videos/chunk-000/observation.images.cam_high/episode_000000.mp4",
    ],
)
def test_missing_export_members_are_excluded_and_invalidate_frozen_copy(
    tmp_path, missing
):
    seed = export_fixture(tmp_path / "data", "r1")
    incomplete = export_fixture(seed.parent, "r2", 2)
    cfg = config_for(seed, tmp_path)
    prepare(cfg, freeze=True)
    (incomplete / missing).unlink()
    with pytest.raises(ValueError):
        prepare(cfg)
    fresh = config_for(seed, tmp_path, manifest=str(tmp_path / "new.json"))
    assert selected(prepare(fresh)) == ["r1"]


@pytest.mark.parametrize("fault", ["not_parquet", "wrong_name", "wrong_rows"])
def test_incomplete_parquet_is_not_a_completed_export(tmp_path, fault):
    import pyarrow as pa
    import pyarrow.parquet as pq

    seed = export_fixture(tmp_path / "data", "r1")
    incomplete = export_fixture(seed.parent, "r2", 2)
    parquet = incomplete / "data/chunk-000/episode_000000.parquet"
    if fault == "not_parquet":
        parquet.write_bytes(b"truncated")
    elif fault == "wrong_name":
        parquet.rename(parquet.with_name("episode_000001.parquet"))
    else:
        pq.write_table(pa.table({"frame_index": [0]}), parquet)
    assert selected(prepare(config_for(seed, tmp_path))) == ["r1"]


@pytest.mark.parametrize("fault", ["empty", "schema", "wrong_count"])
def test_present_but_invalid_export_index_is_rejected(tmp_path, fault):
    seed = export_fixture(tmp_path / "data", "r1")
    path = seed / "meta/recap_export_index.json"
    index = json.loads(path.read_text())
    if fault == "empty":
        index["episodes"] = []
    elif fault == "schema":
        index["schema"] = "unknown"
    else:
        index["episodes"][0]["frames"] = 1
    write_json(path, index)
    with pytest.raises(ValueError, match="[Ii]ndex|[Ii]dentity"):
        prepare(config_for(seed, tmp_path))


def test_legacy_export_without_incremental_index_retains_raw_episode_identity(tmp_path):
    seed = export_fixture(tmp_path / "data", "r1")
    (seed / "meta/recap_export_index.json").unlink()
    plan = prepare(config_for(seed, tmp_path))
    assert plan["records"][0]["episode_ids"]
    assert selected(plan) == ["r1"]


@pytest.mark.parametrize("eval_copy", [False, True])
def test_legacy_and_indexed_overlap_use_raw_paths_as_well_as_staging_ids(
    tmp_path, eval_copy
):
    seed = export_fixture(tmp_path / "data", "r1")
    legacy = export_fixture(seed.parent, "legacy", 2)
    report = json.loads((seed / "meta/recap_temporal_stitch_report.json").read_text())
    write_json(legacy / "meta/recap_temporal_stitch_report.json", report)
    (legacy / "meta/recap_export_index.json").unlink()
    if eval_copy:
        third = export_fixture(seed.parent, "r3", 3)
        cfg = config_for(third, tmp_path)
        cfg.data.eval_data_paths = [{"dataset_path": str(legacy)}]
        assert selected(prepare(cfg)) == ["r3"]
    else:
        with pytest.raises(ValueError, match="[Dd]uplicate|[Oo]verlap"):
            prepare(config_for(seed, tmp_path))


@pytest.mark.parametrize("target", ["meta", "meta/returns_returns_v2.parquet"])
def test_external_metadata_symlink_cannot_be_selected_for_inplace_processing(
    tmp_path, target
):
    seed = export_fixture(tmp_path / "data", "r1")
    link = seed / target
    external = tmp_path / "external"
    if target == "meta":
        link.rename(external)
    else:
        external.write_bytes(b"must not overwrite")
    link.symlink_to(external, target_is_directory=target == "meta")
    with pytest.raises(ValueError, match="outside|[Ss]ymlink|[Cc]ontainment"):
        prepare(config_for(seed, tmp_path))


@pytest.mark.parametrize("overlap", ["source", "episode"])
def test_duplicate_sources_and_overlapping_episodes_are_rejected(tmp_path, overlap):
    root = tmp_path / "data"
    seed = export_fixture(root, "r1")
    second = export_fixture(root, "copy", 1 if overlap == "source" else 2)
    if overlap == "episode":
        index = json.loads((second / "meta/recap_export_index.json").read_text())
        index["episodes"][0]["staging_episode_id"] = "attempt_1"
        write_json(second / "meta/recap_export_index.json", index)
    with pytest.raises(ValueError, match="[Dd]uplicate|[Oo]verlap"):
        prepare(config_for(seed, tmp_path))


def test_symlink_alias_is_counted_once(tmp_path):
    seed = export_fixture(tmp_path / "data", "r1")
    (seed.parent / "alias").symlink_to(seed, target_is_directory=True)
    assert len(prepare(config_for(seed, tmp_path))["train_data_paths"]) == 1


def test_automatic_discovery_does_not_follow_symlinks_outside_training_root(tmp_path):
    seed = export_fixture(tmp_path / "data", "r1")
    external = export_fixture(tmp_path / "not_training", "r2", 2)
    (seed.parent / "external_alias").symlink_to(external, target_is_directory=True)
    plan = prepare(config_for(seed, tmp_path))
    assert selected(plan) == ["r1"]
    assert any("outside" in item["reason"] for item in plan["excluded"])


def test_explicit_mode_preserves_user_entries_and_weights(tmp_path):
    seed = export_fixture(tmp_path / "data", "r1")
    second = export_fixture(seed.parent, "r2", 2)
    export_fixture(seed.parent, "r3", 3)
    cfg = config_for(seed, tmp_path, mode="explicit")
    cfg.data.train_data_paths.append(
        {"dataset_path": str(second), "type": "rollout", "weight": 0.25}
    )
    result = prepare(cfg)
    assert selected(result) == ["r1", "r2"]
    assert result["train_data_paths"][1]["weight"] == 0.25


def test_explicit_duplicate_paths_cannot_silently_change_weight(tmp_path):
    seed = export_fixture(tmp_path / "data", "r1")
    alias = seed.parent / "alias"
    alias.symlink_to(seed, target_is_directory=True)
    cfg = config_for(seed, tmp_path, mode="explicit")
    cfg.data.train_data_paths.append({"dataset_path": str(alias), "weight": 0.2})
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        prepare(cfg)


def test_relative_training_and_eval_paths_use_data_root(tmp_path):
    seed = export_fixture(tmp_path / "data", "r1")
    export_fixture(seed.parent, "eval", 2)
    cfg = config_for(seed, tmp_path)
    cfg.data.data_root = str(seed.parent)
    cfg.data.train_data_paths[0].dataset_path = "r1"
    cfg.data.eval_data_paths = [{"dataset_path": "eval"}]
    assert selected(prepare(cfg)) == ["r1"]


def test_concurrent_publication_is_compared_not_silently_skipped(tmp_path, monkeypatch):
    from rlinf.utils import r1pro_training_collection as collection

    seed = export_fixture(tmp_path / "data", "r1")
    cfg = config_for(seed, tmp_path)
    check = collection._check_stage

    def concurrent_writer(plan, cfg, stage):
        check(plan, cfg, stage)
        competitor = copy.deepcopy(plan)
        competitor["train_data_paths"][0]["weight"] = 2
        write_json(Path(plan["manifest_path"]), competitor)

    monkeypatch.setattr(collection, "_check_stage", concurrent_writer)
    with pytest.raises(ValueError, match="concurrently"):
        prepare(cfg, freeze=True)


def test_frozen_collection_is_shared_across_stages_and_ignores_later_rounds(tmp_path):
    seed = export_fixture(tmp_path / "data", "r1")
    r2 = export_fixture(seed.parent, "r2", 2)
    cfg = config_for(seed, tmp_path)
    first = prepare(cfg, freeze=True)
    assert (tmp_path / "collection.json").is_file()
    export_fixture(seed.parent, "r3", 3)
    for path in (seed, r2):
        (path / "meta/returns_returns_v2.parquet").write_bytes(b"sidecar")
        (path / "meta/advantages_round_002.parquet").write_bytes(b"sidecar")
    for stage in ("returns", "value", "advantages", "cfg"):
        assert (
            prepare(cfg, stage, freeze=True)["train_data_paths"]
            == first["train_data_paths"]
        )


def test_returns_metadata_updates_do_not_invalidate_collection(tmp_path):
    seed = export_fixture(tmp_path / "data", "r1")
    cfg = config_for(seed, tmp_path)
    prepare(cfg, freeze=True)
    p = seed / "meta/info.json"
    info = json.loads(p.read_text())
    info["features"]["return"] = {"dtype": "float32", "shape": [1], "names": None}
    write_json(p, info)
    assert selected(prepare(cfg)) == ["r1"]


def test_v21_episode_stats_are_sufficient_without_aggregate_stats(tmp_path):
    seed = export_fixture(tmp_path / "data", "r1")
    (seed / "meta/stats.json").unlink()
    cfg = config_for(seed, tmp_path)
    prepare(cfg, freeze=True)
    # compute_returns may add aggregate stats later; raw collection is unchanged.
    write_json(seed / "meta/stats.json", {"return": {"min": [-1], "max": [0]}})
    assert selected(prepare(cfg)) == ["r1"]


@pytest.mark.parametrize(
    "mutation", ["data", "metadata", "exclusion", "tag", "entries"]
)
def test_frozen_collection_rejects_changed_inputs(tmp_path, mutation):
    seed = export_fixture(tmp_path / "data", "r1")
    cfg = config_for(seed, tmp_path)
    prepare(cfg, freeze=True)
    if mutation == "data":
        next((seed / "data").rglob("*.parquet")).write_bytes(b"changed")
    elif mutation == "metadata":
        p = seed / "meta/recap_provenance.json"
        value = json.loads(p.read_text())
        value["frames"] += 1
        write_json(p, value)
    elif mutation == "exclusion":
        cfg.data.eval_data_paths = [{"dataset_path": str(seed)}]
    elif mutation == "tag":
        cfg.r1pro_collection.tag = "round_003"
    else:
        cfg.data.train_data_paths[0].weight = 0.1
    with pytest.raises(ValueError, match="[Cc]hanged|[Ff]rozen|[Ee]valuation|count"):
        prepare(cfg)


@pytest.mark.parametrize(
    "stage,name",
    [
        ("value", "returns_returns_v2.parquet"),
        ("advantages", "returns_returns_v2.parquet"),
        ("cfg", "advantages_round_002.parquet"),
    ],
)
def test_missing_sidecar_stops_before_freezing(tmp_path, stage, name):
    seed = export_fixture(tmp_path / "data", "r1")
    cfg = config_for(seed, tmp_path)
    with pytest.raises(ValueError, match=name):
        prepare(cfg, stage, freeze=True)
    assert not (tmp_path / "collection.json").exists()


def test_new_tag_builds_new_collection_without_touching_old_manifest(tmp_path):
    seed = export_fixture(tmp_path / "data", "r1")
    cfg = config_for(seed, tmp_path, manifest=None)
    first = prepare(cfg, freeze=True)
    saved = Path(first["manifest_path"]).read_bytes()
    export_fixture(seed.parent, "r2", 2)
    cfg.r1pro_collection.tag = "round_003"
    second = prepare(cfg, freeze=True)
    assert selected(second) == ["r1", "r2"]
    assert first["manifest_path"] != second["manifest_path"]
    assert Path(first["manifest_path"]).read_bytes() == saved


def test_default_manifest_cannot_silently_change_weights_with_same_tag(tmp_path):
    seed = export_fixture(tmp_path / "data", "r1")
    cfg = config_for(seed, tmp_path, manifest=None)
    prepare(cfg, freeze=True)
    cfg.data.train_data_paths[0].weight = 0.25
    with pytest.raises(ValueError, match="[Ff]rozen"):
        prepare(cfg, freeze=True)


def test_frozen_collection_rejects_changed_return_tag(tmp_path):
    seed = export_fixture(tmp_path / "data", "r1")
    cfg = config_for(seed, tmp_path)
    prepare(cfg, freeze=True)
    cfg.data.tag = "another_version"
    with pytest.raises(ValueError, match="[Tt]ag|[Ff]rozen"):
        prepare(cfg, freeze=True)


@pytest.mark.parametrize("stage", ["returns", "value", "advantages", "cfg"])
def test_real_launcher_previews_all_rounds_without_writing_or_starting_training(
    tmp_path, stage
):
    root = Path(__file__).resolve().parents[2]
    seed = export_fixture(tmp_path / "datasets with spaces", "r1")
    second = export_fixture(seed.parent, "r2", 2)
    for dataset in (seed, second):
        (dataset / "meta/returns_round_002.parquet").write_bytes(b"sidecar")
        (dataset / "meta/advantages_round_002.parquet").write_bytes(b"sidecar")
    env = dict(
        os.environ,
        RLINF_NATIVE_DATASET_PATH=str(seed),
        RLINF_RECAP_TAG="round_002",
        RLINF_LOG_ROOT=str(tmp_path / "logs"),
        RLINF_PYTHON=str(root / ".venv/bin/python"),
    )
    result = subprocess.run(
        [
            "bash",
            str(root / "toolkits/recap_r1pro/run_native16_recap.sh"),
            stage,
            "--list-datasets",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert selected(plan) == ["r1", "r2"]
    assert not (tmp_path / "logs").exists()


def test_launcher_explicit_override_does_not_expand_user_list(tmp_path):
    root = Path(__file__).resolve().parents[2]
    seed = export_fixture(tmp_path / "datasets", "r1")
    export_fixture(seed.parent, "r2", 2)
    env = dict(
        os.environ,
        RLINF_NATIVE_DATASET_PATH=str(seed),
        RLINF_LOG_ROOT=str(tmp_path / "logs"),
        RLINF_PYTHON=str(root / ".venv/bin/python"),
    )
    override = (
        f'data.train_data_paths=[{{dataset_path:"{seed}",type:rollout,weight:0.25}}]'
    )
    result = subprocess.run(
        [
            "bash",
            str(root / "toolkits/recap_r1pro/run_native16_recap.sh"),
            "returns",
            "--list-datasets",
            override,
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert selected(plan) == ["r1"]
    assert plan["train_data_paths"][0]["weight"] == 0.25


def test_launcher_return_range_uses_all_selected_sidecars(tmp_path):
    import pandas as pd

    root = Path(__file__).resolve().parents[2]
    seed = export_fixture(tmp_path / "datasets", "r1")
    second = export_fixture(seed.parent, "r2", 2)
    for dataset, values in ((seed, [-9.0, 0.0]), (second, [-400.0, -300.0])):
        pd.DataFrame({"return": values}).to_parquet(
            dataset / "meta/returns_round_002.parquet"
        )
    env = dict(
        os.environ,
        RLINF_NATIVE_DATASET_PATH=str(seed),
        RLINF_RECAP_TAG="round_002",
        RLINF_LOG_ROOT=str(tmp_path / "logs"),
        RLINF_PYTHON=str(root / ".venv/bin/python"),
    )
    result = subprocess.run(
        [
            "bash",
            str(root / "toolkits/recap_r1pro/run_native16_recap.sh"),
            "returns",
            "--return-range",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "export RLINF_RETURN_MIN=-400.0" in result.stdout
    assert "export RLINF_RETURN_MAX=0.0" in result.stdout
    assert not (tmp_path / "logs").exists()


def test_direct_entrypoint_guard_requires_frozen_expanded_list(tmp_path):
    from rlinf.utils.r1pro_training_collection import require_prepared_collection

    seed = export_fixture(tmp_path / "data", "r1")
    cfg = config_for(seed, tmp_path)
    with pytest.raises(ValueError, match="launcher|run_native16_recap"):
        require_prepared_collection(cfg, "returns")
    result = prepare(cfg, freeze=True)
    cfg.r1pro_collection.resolved = True
    cfg.r1pro_collection.manifest = result["manifest_path"]
    cfg.data.train_data_paths = result["train_data_paths"]
    require_prepared_collection(cfg, "returns")
    changed = copy.deepcopy(cfg)
    changed.data.train_data_paths[0].weight = 2
    with pytest.raises(ValueError, match="[Ff]rozen|[Cc]hanged"):
        require_prepared_collection(changed, "returns")


def test_direct_entrypoint_guard_rechecks_evaluation_exclusions(tmp_path):
    from rlinf.utils.r1pro_training_collection import require_prepared_collection

    seed = export_fixture(tmp_path / "data", "r1")
    cfg = config_for(seed, tmp_path)
    plan = prepare(cfg, freeze=True)
    cfg.r1pro_collection.resolved = True
    cfg.r1pro_collection.manifest = plan["manifest_path"]
    cfg.data.train_data_paths = plan["train_data_paths"]
    cfg.data.eval_data_paths = [{"dataset_path": str(seed)}]
    with pytest.raises(ValueError, match="[Ee]valuation|[Ee]xclusion"):
        require_prepared_collection(cfg, "returns")
