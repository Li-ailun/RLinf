#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Create an R1 Pro ReCap smoke dataset from complete episodes."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def _read_jsonl(path: Path) -> list[dict]:
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def _bool_stats(value: bool, count: int) -> dict:
    number = int(value)
    return {
        "min": [number],
        "max": [number],
        "mean": [float(number)],
        "std": [0.0],
        "count": [count],
    }


def create_smoke_dataset(
    source: Path,
    output: Path,
    episodes: list[int],
    failure_episodes: set[int] | None = None,
) -> None:
    """Copy complete episodes and add explicit rollout success labels."""
    source = source.resolve()
    output = output.resolve()
    failure_episodes = failure_episodes or set()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if episodes != list(range(len(episodes))):
        raise ValueError("Smoke episodes must be contiguous and start at 0")
    unknown_failures = failure_episodes - set(episodes)
    if unknown_failures:
        raise ValueError(
            f"Failure episodes must be selected episodes: {sorted(unknown_failures)}"
        )

    source_meta = source / "meta"
    output_meta = output / "meta"
    output_data = output / "data" / "chunk-000"
    output_meta.mkdir(parents=True)
    output_data.mkdir(parents=True)

    episode_records = {
        record["episode_index"]: record
        for record in _read_jsonl(source_meta / "episodes.jsonl")
    }
    stats_records = {
        record["episode_index"]: record
        for record in _read_jsonl(source_meta / "episodes_stats.jsonl")
    }

    selected_episodes = []
    selected_stats = []
    total_frames = 0
    for episode_index in episodes:
        if episode_index not in episode_records:
            raise KeyError(f"Episode {episode_index} is absent from source metadata")
        source_parquet = (
            source
            / "data"
            / f"chunk-{episode_index // 1000:03d}"
            / f"episode_{episode_index:06d}.parquet"
        )
        table = pq.read_table(source_parquet)
        frame_count = table.num_rows
        is_success = episode_index not in failure_episodes
        success = pa.array([is_success] * frame_count, type=pa.bool_())
        done = pa.array(
            [False] * (frame_count - 1) + [True],
            type=pa.bool_(),
        )
        table = table.append_column("is_success", success).append_column("done", done)
        pq.write_table(
            table,
            output_data / f"episode_{episode_index:06d}.parquet",
            compression="zstd",
        )

        selected_episodes.append(episode_records[episode_index])
        stats_record = stats_records[episode_index]
        stats_record["stats"]["is_success"] = _bool_stats(is_success, frame_count)
        stats_record["stats"]["done"] = {
            "min": [0],
            "max": [1],
            "mean": [1.0 / frame_count],
            "std": [(frame_count - 1) ** 0.5 / frame_count],
            "count": [frame_count],
        }
        selected_stats.append(stats_record)
        total_frames += frame_count

    with (source_meta / "info.json").open() as file:
        info = json.load(file)
    info.update(
        total_episodes=len(episodes),
        total_frames=total_frames,
        splits={"train": f"0:{len(episodes)}"},
    )
    info["features"]["is_success"] = {
        "dtype": "bool",
        "shape": [1],
        "names": None,
    }
    info["features"]["done"] = {
        "dtype": "bool",
        "shape": [1],
        "names": None,
    }

    with (output_meta / "info.json").open("w") as file:
        json.dump(info, file, ensure_ascii=False, indent=4)
        file.write("\n")
    _write_jsonl(output_meta / "episodes.jsonl", selected_episodes)
    _write_jsonl(output_meta / "episodes_stats.jsonl", selected_stats)
    shutil.copy2(source_meta / "tasks.jsonl", output_meta / "tasks.jsonl")
    if failure_episodes:
        provenance = {
            "synthetic": True,
            "purpose": "ReCap failure-branch pipeline validation only",
            "source_dataset": str(source),
            "failure_episodes": sorted(failure_episodes),
        }
        with (output_meta / "synthetic_failures.json").open("w") as file:
            json.dump(provenance, file, ensure_ascii=False, indent=4)
            file.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--episodes", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--failure-episodes",
        type=int,
        nargs="*",
        default=[],
        help="Selected episodes to label as synthetic failures.",
    )
    args = parser.parse_args()
    create_smoke_dataset(
        args.source,
        args.output,
        args.episodes,
        set(args.failure_episodes),
    )


if __name__ == "__main__":
    main()
