# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Metadata-only, frozen training collections for the native16 RECAP launcher.

This module never changes the supplied Hydra config or dataset files. Dataset
expansion is emitted as explicit launcher overrides, not performed by workers.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
from pathlib import Path

from omegaconf import OmegaConf

logger = logging.getLogger(__name__)
_SCHEMA = "r1pro_native16_training_collection_v1"
_LAYOUT = "r1pro_16d_left_first"


def _json(path: Path) -> dict:
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read completed dataset metadata: {path}") from exc
    if not isinstance(result, dict):
        raise ValueError(f"Expected metadata object: {path}")
    return result


def _tasks(root: Path) -> list[str]:
    try:
        rows = [
            json.loads(line)
            for line in (root / "meta/tasks.jsonl").read_text().splitlines()
            if line.strip()
        ]
        tasks = sorted({row["task"].strip() for row in rows})
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"Invalid task metadata: {root}") from exc
    if not tasks or any(not task for task in tasks):
        raise ValueError(f"Empty task metadata: {root}")
    return tasks


def _source_identity(root: Path) -> tuple[str, list[str]]:
    provenance = _json(root / "meta/recap_provenance.json")
    source = provenance.get("source_input")
    if not isinstance(source, str) or not source:
        raise ValueError(f"Missing source_input: {root}")
    # Raw collection need not still exist on the training machine.
    source_key = os.path.normpath(source)
    summaries = _json(root / "meta/recap_temporal_stitch_report.json").get("episodes")
    count = provenance.get("episodes")
    if (
        type(count) is not int
        or count <= 0
        or not isinstance(summaries, list)
        or len(summaries) != count
    ):
        raise ValueError(f"Incomplete episode identity report: {root}")
    identities, raw_paths = [], []
    for i, episode in enumerate(summaries):
        raw = episode.get("episode_path")
        if (
            not isinstance(raw, str)
            or not Path(raw).is_absolute()
            or episode.get("episode_index") != i
            or type(episode.get("frames")) is not int
            or episode["frames"] <= 0
        ):
            raise ValueError(f"Invalid episode identity report: {root}")
        raw_paths.append(os.path.normpath(raw))
    identities.extend("path:" + raw for raw in raw_paths)
    index_path = root / "meta/recap_export_index.json"
    if index_path.is_file():
        index = _json(index_path)
        episodes = index.get("episodes")
        if (
            index.get("schema") != "recap_r1pro_incremental_export_v1"
            or index.get("source_input") != source
            or not isinstance(episodes, list)
            or len(episodes) != count
        ):
            raise ValueError(f"Invalid export index schema/source/count: {root}")
        for i, episode in enumerate(episodes):
            if (
                episode.get("raw_episode_path") != summaries[i]["episode_path"]
                or episode.get("frames") != summaries[i]["frames"]
                or episode.get("episode_index") != i
            ):
                raise ValueError(f"Export index identity does not match report: {root}")
            identity = episode.get("staging_episode_id")
            if identity is not None:
                if not isinstance(identity, str) or not identity:
                    raise ValueError(f"Invalid staging episode identity: {root}")
                identities.append("id:" + identity)
    if len(set(identities)) != len(identities):
        raise ValueError(f"Duplicate episode identity within {root}")
    return source_key, identities


def _rows(path: Path, index_key: str, count: int) -> list[dict]:
    try:
        rows = [
            json.loads(line) for line in path.read_text().splitlines() if line.strip()
        ]
        if len(rows) != count or [row.get(index_key) for row in rows] != list(
            range(count)
        ):
            raise ValueError("metadata index/count mismatch")
    except (OSError, ValueError, AttributeError) as exc:
        raise ValueError(f"Incomplete metadata: {path}") from exc
    return rows


def _inventory(root: Path, info: dict, provenance: dict, report: dict) -> dict:
    """Validate the export's inventory and Parquet footers, never decode frames."""
    import pyarrow.parquet as pq

    def member(path: Path) -> list:
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"Dataset member points outside dataset: {path}")
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing completed export member: {path}")
        stat = path.stat()
        return [str(path.relative_to(root)), stat.st_size, stat.st_mtime_ns]

    count = info["total_episodes"]
    episodes = _rows(root / "meta/episodes.jsonl", "episode_index", count)
    episode_stats = _rows(root / "meta/episodes_stats.jsonl", "episode_index", count)
    tasks = _rows(root / "meta/tasks.jsonl", "task_index", info["total_tasks"])
    # v2.1 derives aggregate stats from episodes_stats.jsonl. compute_returns
    # creates stats.json later; it is not a prerequisite for a completed export.
    if (root / "meta/stats.json").exists():
        _json(root / "meta/stats.json")
    summaries = report.get("episodes", [])
    if len(summaries) != count:
        raise ValueError(f"Incomplete temporal report count: {root}")
    chunk_size = info.get("chunks_size")
    if (
        type(chunk_size) is not int
        or chunk_size <= 0
        or info.get("data_path")
        != ("data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet")
    ):
        raise ValueError(f"Invalid v2.1 data path/chunk template: {root}")
    cameras = [
        "observation.images." + name
        for name in ("cam_high", "cam_left_wrist", "cam_right_wrist")
    ]
    storage = provenance.get("image_storage")
    if storage not in ("image", "video") or any(
        info["features"].get(camera, {}).get("dtype") != storage for camera in cameras
    ):
        raise ValueError(f"Incomplete three-camera schema: {root}")
    video_template = (
        "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    )
    if info.get("video_path") != (video_template if storage == "video" else None):
        raise ValueError(f"Invalid v2.1 video path template: {root}")
    files, expected_parquets, frame_count = [], set(), 0
    for i, episode in enumerate(episodes):
        length = episode.get("length")
        if (
            type(length) is not int
            or length <= 0
            or summaries[i].get("frames") != length
        ):
            raise ValueError(f"Incomplete episode length metadata: {root}")
        fields = {"episode_index": i, "episode_chunk": i // chunk_size}
        parquet = root / info["data_path"].format(**fields)
        files.append(member(parquet))
        expected_parquets.add(parquet)
        try:
            footer = pq.ParquetFile(parquet)
            if footer.metadata.num_rows != length:
                raise ValueError("footer row count mismatch")
        except (OSError, ValueError) as exc:
            raise ValueError(f"Incomplete/changed episode parquet: {parquet}") from exc
        frame_count += length
        if storage == "video":
            for camera in cameras:
                files.append(
                    member(root / video_template.format(**fields, video_key=camera))
                )
    if frame_count != info["total_frames"] or expected_parquets != set(
        (root / "data").glob("chunk-*/*.parquet")
    ):
        raise ValueError(f"Incomplete episode file/frame count: {root}")
    if info.get("total_videos") != (count * 3 if storage == "video" else 0):
        raise ValueError(f"Incomplete video count: {root}")
    files.append(
        member(
            root
            / "meta"
            / provenance.get("temporal_stitch_sidecar", "recap_temporal_stitch.jsonl")
        )
    )
    return {
        "files": files,
        "episodes": episodes,
        "episode_stats": episode_stats,
        "tasks": tasks,
    }


def _record(root: Path) -> dict:
    from rlinf.data.datasets.recap.native_cfg import validate_native_cfg_dataset

    root = root.resolve()
    if any(part.startswith(".") for part in root.parts):
        raise ValueError(
            f"Hidden/temporary dataset cannot be a training anchor: {root}"
        )
    meta = root / "meta"
    if not meta.resolve().is_relative_to(root) or any(
        not path.resolve().is_relative_to(root) for path in meta.iterdir()
    ):
        raise ValueError(f"Metadata symlink points outside dataset: {root}")
    validate_native_cfg_dataset(root)
    info = _json(root / "meta/info.json")
    provenance = _json(root / "meta/recap_provenance.json")
    report = _json(root / "meta/recap_temporal_stitch_report.json")
    if report.get("formal_conversion_passed") is not True:
        raise ValueError(f"Incomplete formal export: {root}")
    if info.get("codebase_version") != "v2.1":
        raise ValueError(f"Expected LeRobot v2.1: {root}")
    for info_key, provenance_key in (
        ("total_frames", "frames"),
        ("total_episodes", "episodes"),
    ):
        count = info.get(info_key)
        if (
            type(count) is not int
            or count <= 0
            or count != provenance.get(provenance_key)
        ):
            raise ValueError(f"Changed or inconsistent {info_key} count: {root}")
    round_id = provenance.get("round_id")
    if type(round_id) is not int or round_id < 1:
        raise ValueError(f"Missing positive round_id: {root}")
    source, episodes = _source_identity(root)
    inventory = _inventory(root, info, provenance, report)
    # Returns legitimately adds info.features and rewrites stats.json. Those
    # derived fields must not invalidate this immutable raw-data identity.
    stable_info = {
        key: info[key]
        for key in ("codebase_version", "fps", "total_frames", "total_episodes")
    }
    stable_info["features"] = {
        key: value
        for key, value in info["features"].items()
        if key in ("action", "observation.state")
        or key.startswith("observation.images.")
    }
    payload = {
        "info": stable_info,
        "provenance": provenance,
        "tasks": _tasks(root),
        "report": report,
        "episodes": episodes,
        "inventory": inventory,
    }
    return {
        "dataset_path": str(root),
        "round_id": round_id,
        "source": source,
        "episode_ids": episodes,
        "frames": info["total_frames"],
        "episodes": info["total_episodes"],
        "tasks": payload["tasks"],
        "fingerprint": hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()
        ).hexdigest(),
    }


def _entries(cfg, key: str) -> list[dict]:
    entries = cfg.data.get(key, []) or []
    result = [
        OmegaConf.to_container(entry, resolve=True)
        if OmegaConf.is_config(entry)
        else dict(entry)
        for entry in entries
    ]
    for entry in result:
        path = Path(entry["dataset_path"])
        if not path.is_absolute() and cfg.data.get("data_root"):
            path = Path(cfg.data.data_root) / path
        entry["dataset_path"] = str(path.resolve())
    return result


def _exclusions(cfg) -> dict:
    paths, sources, episodes = set(), set(), set()
    for entry in _entries(cfg, "eval_data_paths"):
        path = Path(entry["dataset_path"])
        source, identities = _source_identity(path)
        paths.add(str(path))
        sources.add(source)
        episodes.update(identities)
    return {
        "excluded_paths": sorted(paths),
        "excluded_sources": sorted(sources),
        "excluded_episodes": sorted(episodes),
    }


def _tag(value, name: str) -> str | None:
    if value is not None and (
        not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", value)
    ):
        raise ValueError(f"Invalid {name}: {value!r}")
    return value


def _return_tag(cfg, stage: str):
    if stage in ("returns", "value"):
        return _tag(cfg.data.get("tag"), "returns tag")
    if stage == "advantages":
        return _tag(cfg.advantage.get("returns_tag"), "returns tag")
    return _tag(
        cfg.r1pro_collection.get("returns_tag", cfg.data.get("tag")), "returns tag"
    )


def _check_stage(result: dict, cfg, stage: str) -> None:
    if _return_tag(cfg, stage) != result["scope"]["returns_tag"]:
        raise ValueError("Returns tag changed from the frozen collection")
    if stage in ("cfg", "advantages"):
        adv_tag = (
            cfg.data.get("advantage_tag")
            if stage == "cfg"
            else cfg.advantage.get("tag")
        )
        if adv_tag != result["scope"]["tag"]:
            raise ValueError("Advantage tag must match the frozen collection tag")
    if stage == "returns":
        return
    if stage == "cfg":
        kind, tag = "advantages", cfg.data.get("advantage_tag")
    elif stage == "value":
        kind, tag = "returns", cfg.data.get("tag")
    elif stage == "advantages":
        kind, tag = "returns", cfg.advantage.get("returns_tag")
    else:
        raise ValueError(f"Unknown RECAP stage: {stage}")
    tag = _tag(tag, kind + " tag")
    name = f"{kind}_{tag}.parquet" if tag else f"{kind}.parquet"
    for entry in result["train_data_paths"]:
        path = Path(entry["dataset_path"]) / "meta" / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(
                f"Missing stage input {path}; prepare ALL frozen datasets with the same tag first"
            )


def _save_new(path: Path, value: dict) -> None:
    """Publish a complete manifest atomically; never replace an existing one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".collection-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if _json(path) != value:
                raise ValueError(
                    f"Frozen collection was created concurrently with different data: {path}"
                ) from None
    finally:
        Path(temporary).unlink()


def _verify_records(result: dict) -> None:
    if result.get("schema") != _SCHEMA:
        raise ValueError("Unsupported frozen collection schema")
    for saved in result["records"]:
        current = _record(Path(saved["dataset_path"]))
        if current != saved:
            raise ValueError(
                f"Frozen dataset changed: {saved['dataset_path']}; create a new collection tag"
            )


def prepare_collection(cfg, stage: str, *, freeze: bool = False) -> dict:
    """Select/reuse all compatible rounds without mutating cfg or dataset files.

    ``freeze=False`` is a read-only preview. Existing manifests always take
    precedence over discovery; new rounds require a new collection tag/path.
    """
    options = cfg.r1pro_collection
    mode = options.get("mode", "all_rounds")
    if mode not in ("all_rounds", "explicit"):
        raise ValueError("r1pro_collection.mode must be all_rounds or explicit")
    entries = _entries(cfg, "train_data_paths")
    if not entries:
        raise ValueError("Provide a native16 training anchor in data.train_data_paths")
    if len({entry["dataset_path"] for entry in entries}) != len(entries):
        raise ValueError("Duplicate canonical dataset paths in explicit training list")
    for entry in entries:
        if entry.get("type", "rollout") != "rollout":
            raise ValueError("Native16 collections require rollout data")
        entry["dataset_path"] = str(Path(entry["dataset_path"]).resolve())
        for key, value in {
            "type": "rollout",
            "weight": 1.0,
            "robot_type": "r1pro_16d",
            "model_type": "pi05",
        }.items():
            entry.setdefault(key, value)
    anchor = _record(Path(entries[0]["dataset_path"]))
    root = Path(options.get("root") or Path(anchor["dataset_path"]).parent).resolve()
    if not root.is_dir():
        raise ValueError(f"Training collection root does not exist: {root}")
    if mode == "all_rounds" and len(entries) != 1:
        # A supplied multi-dataset list is authoritative, never silently expanded.
        mode = "explicit"
    exclusions = _exclusions(cfg)
    excluded_paths = set(exclusions["excluded_paths"])
    excluded_sources = set(exclusions["excluded_sources"])
    excluded_episodes = set(exclusions["excluded_episodes"])
    scope = {
        "mode": mode,
        "root": str(root),
        "tasks": anchor["tasks"],
        "tag": _tag(options.get("tag"), "collection tag"),
        "returns_tag": _return_tag(cfg, stage),
        **exclusions,
        "requested": entries
        if mode == "explicit"
        else [
            {key: value for key, value in entries[0].items() if key != "dataset_path"}
        ],
    }
    # Changing weights/exclusions/tags within a run must not silently select a
    # different manifest. Identity is ONLY the task/root plus collection tag.
    identity = {key: scope[key] for key in ("root", "tasks")}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[
        :16
    ]
    manifest = Path(
        options.get("manifest")
        or Path(options.cache_dir) / f"{scope['tag'] or 'untagged'}-{digest}.json"
    ).resolve()
    existing_manifest = manifest.is_file()
    if existing_manifest:
        result = _json(manifest)
        if result.get("scope") != scope:
            raise ValueError(
                f"Frozen collection inputs changed: {manifest}; use a new tag/manifest"
            )
        if anchor["dataset_path"] not in {
            entry["dataset_path"] for entry in result["train_data_paths"]
        }:
            raise ValueError(f"Anchor is not in the frozen collection: {manifest}")
        _verify_records(result)
    else:
        requested_paths = {entry["dataset_path"] for entry in entries}
        candidates = [Path(entry["dataset_path"]) for entry in entries]
        if mode == "all_rounds":
            candidates.extend(
                sorted(
                    child
                    for child in root.iterdir()
                    if child.is_dir() and not child.name.startswith(".")
                )
            )
        records, seen_paths, sources, episode_ids, skipped = [], set(), set(), set(), []
        for candidate in candidates:
            path = candidate.resolve()
            if str(path) in seen_paths:
                continue
            seen_paths.add(str(path))
            required = str(path) in requested_paths
            if not required and not path.is_relative_to(root):
                skipped.append(
                    {
                        "path": str(path),
                        "reason": "symlink target outside training root",
                    }
                )
                continue
            try:
                if _tasks(path) != anchor["tasks"]:
                    raise ValueError("different task")
                provenance = _json(path / "meta/recap_provenance.json")
                if provenance.get("exported_action_layout") != _LAYOUT:
                    raise ValueError("different action layout")
                record = _record(path)
            except (ValueError, OSError, KeyError, TypeError) as exc:
                if required:
                    raise ValueError(f"Invalid training anchor {path}: {exc}") from exc
                skipped.append({"path": str(path), "reason": str(exc)})
                continue
            held_out = (
                str(path) in excluded_paths
                or record["source"] in excluded_sources
                or bool(set(record["episode_ids"]) & excluded_episodes)
            )
            if held_out:
                if required:
                    raise ValueError(
                        f"Evaluation data overlaps requested training anchor: {path}"
                    )
                skipped.append(
                    {"path": str(path), "reason": "evaluation data or same-source copy"}
                )
                continue
            if record["source"] in sources or set(record["episode_ids"]) & episode_ids:
                raise ValueError(
                    f"Duplicate source / overlapping episodes: {path}; keep one training copy per source"
                )
            sources.add(record["source"])
            episode_ids.update(record["episode_ids"])
            records.append(record)
        if mode == "all_rounds":
            records.sort(
                key=lambda record: (record["round_id"], record["dataset_path"])
            )
        by_path = {entry["dataset_path"]: entry for entry in entries}
        selected = [
            {
                **by_path.get(record["dataset_path"], entries[0]),
                "dataset_path": record["dataset_path"],
            }
            for record in records
        ]
        result = {
            "schema": _SCHEMA,
            "scope": scope,
            "manifest_path": str(manifest),
            "train_data_paths": selected,
            "records": records,
            "excluded": skipped,
        }
    _check_stage(result, cfg, stage)
    if freeze and not existing_manifest:
        _save_new(manifest, result)
    return result


def require_prepared_collection(cfg, stage: str) -> None:
    """Fail closed if an automatic recipe bypassed launcher preflight."""
    if "r1pro_collection" not in cfg:
        return
    options = cfg.r1pro_collection
    manifest = options.get("manifest")
    if options.get("resolved") is not True or not manifest:
        raise ValueError(
            "Use the run_native16_recap.sh launcher to freeze/resolve the dataset collection first"
        )
    result = _json(Path(manifest))
    if _entries(cfg, "train_data_paths") != result.get("train_data_paths"):
        raise ValueError("Training list changed from the frozen collection")
    if options.get("tag") != result.get("scope", {}).get("tag"):
        raise ValueError("Collection tag changed from the frozen collection")
    if any(
        result["scope"].get(key) != value for key, value in _exclusions(cfg).items()
    ):
        raise ValueError("Evaluation exclusions changed from the frozen collection")
    _verify_records(result)
    _check_stage(result, cfg, stage)
