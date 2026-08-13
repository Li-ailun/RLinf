#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Convert accepted R1 Pro staging episodes into a mixed LeRobot dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

CAMERA_FEATURES = {
    "cam_high": "observation.images.cam_high",
    "cam_left_wrist": "observation.images.cam_left_wrist",
    "cam_right_wrist": "observation.images.cam_right_wrist",
}
STATE_NAMES = [
    *(f"right_arm_j{i}" for i in range(7)),
    "right_gripper",
    *(f"left_arm_j{i}" for i in range(7)),
    "left_gripper",
    *(f"torso_j{i}" for i in range(4)),
]
ACTION_NAMES = [f"target_{name}" for name in STATE_NAMES]


def parse_args() -> argparse.Namespace:
    """Parse staging-to-LeRobot conversion arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--image-writer-threads", type=int, default=8)
    parser.add_argument(
        "--allow-dry-run",
        action="store_true",
        help="Allow accepted episodes with metadata.execute != true (testing only).",
    )
    return parser.parse_args()


def discover_episodes(input_root: Path) -> list[Path]:
    """Return accepted success and failure directories in recording order."""
    episodes = []
    for decision in ("success", "failure"):
        directory = input_root / decision
        if directory.is_dir():
            episodes.extend(path for path in directory.iterdir() if path.is_dir())
    episodes.sort(key=lambda path: path.name)
    if not episodes:
        raise ValueError(f"No accepted success/failure episodes under {input_root}")
    return episodes


def load_episode(
    episode_dir: Path,
    *,
    allow_dry_run: bool = False,
) -> tuple[dict, list[dict]]:
    """Load and strictly validate one finalized staging episode."""
    manifest_path = episode_dir / "manifest.json"
    frames_path = episode_dir / "frames.jsonl"
    if not manifest_path.is_file() or not frames_path.is_file():
        raise FileNotFoundError(f"Incomplete finalized episode: {episode_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    decision = manifest.get("decision")
    if decision not in {"success", "failure"}:
        raise ValueError(f"Accepted episode has invalid decision: {episode_dir}")
    expected_success = decision == "success"
    if manifest.get("is_success") is not expected_success:
        raise ValueError(f"Manifest label mismatch: {episode_dir}")

    execute = manifest.get("metadata", {}).get("execute")
    if execute is not True and not allow_dry_run:
        raise ValueError(
            f"Refusing dry-run/non-executed accepted episode: {episode_dir}. "
            "Formal RECAP conversion requires metadata.execute=true."
        )

    with open(frames_path, encoding="utf-8") as stream:
        frames = [json.loads(line) for line in stream if line.strip()]
    if not frames or len(frames) != int(manifest.get("frame_count", -1)):
        raise ValueError(f"Frame count mismatch: {episode_dir}")
    for expected_index, frame in enumerate(frames):
        if int(frame.get("frame_index", -1)) != expected_index:
            raise ValueError(f"Non-contiguous frame indices: {episode_dir}")
        for key in ("state20", "action20"):
            value = np.asarray(frame.get(key), dtype=np.float32)
            if value.shape != (20,) or not np.all(np.isfinite(value)):
                raise ValueError(f"Invalid {key} at frame {expected_index}")
        if set(frame.get("images", {})) != set(CAMERA_FEATURES):
            raise ValueError(f"Camera set mismatch at frame {expected_index}")
        for relative in frame["images"].values():
            if not (episode_dir / relative).is_file():
                raise FileNotFoundError(episode_dir / relative)
    return manifest, frames


def read_rgb(path: Path) -> np.ndarray:
    """Read one staging JPEG in RGB order."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"Cannot decode staging image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def infer_image_shapes(episode_dir: Path, frame: dict) -> dict[str, tuple[int, ...]]:
    """Infer and freeze the camera contracts from the first retained frame."""
    return {
        camera: read_rgb(episode_dir / frame["images"][camera]).shape
        for camera in CAMERA_FEATURES
    }


def build_features(image_shapes: dict[str, tuple[int, ...]]) -> dict:
    """Build the exact 3-camera, 20D R1 Pro LeRobot feature schema."""
    features = {
        feature: {
            "dtype": "image",
            "shape": image_shapes[camera],
            "names": ["height", "width", "channel"],
        }
        for camera, feature in CAMERA_FEATURES.items()
    }
    features.update(
        {
            "observation.state": {
                "dtype": "float32",
                "shape": (20,),
                "names": STATE_NAMES,
            },
            "action": {
                "dtype": "float32",
                "shape": (20,),
                "names": ACTION_NAMES,
            },
            "is_success": {"dtype": "bool", "shape": (1,), "names": None},
            "done": {"dtype": "bool", "shape": (1,), "names": None},
        }
    )
    return features


def convert_dataset(
    input_root: Path,
    output_root: Path,
    repo_id: str,
    *,
    fps: int = 15,
    image_writer_threads: int = 8,
    allow_dry_run: bool = False,
) -> tuple[int, int]:
    """Convert all accepted episodes without modifying staging data."""
    input_root = input_root.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    if output_root.exists():
        raise FileExistsError(
            f"Output already exists; refusing to overwrite it: {output_root}"
        )
    if fps <= 0:
        raise ValueError("fps must be positive")

    episode_dirs = discover_episodes(input_root)
    first_manifest, first_frames = load_episode(
        episode_dirs[0], allow_dry_run=allow_dry_run
    )
    del first_manifest
    image_shapes = infer_image_shapes(episode_dirs[0], first_frames[0])
    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        root=output_root,
        robot_type="r1pro",
        fps=fps,
        features=build_features(image_shapes),
        use_videos=False,
        image_writer_threads=image_writer_threads,
    )

    round_ids: set[int] = set()
    policy_ids: set[str] = set()
    total_frames = 0
    for episode_dir in episode_dirs:
        manifest, frames = load_episode(
            episode_dir, allow_dry_run=allow_dry_run
        )
        metadata = manifest.get("metadata", {})
        if "round_id" in metadata:
            round_ids.add(int(metadata["round_id"]))
        if metadata.get("policy_id"):
            policy_ids.add(str(metadata["policy_id"]))
        is_success = bool(manifest["is_success"])
        prompt = str(manifest["prompt"])
        for index, frame in enumerate(frames):
            images = {
                feature: read_rgb(episode_dir / frame["images"][camera])
                for camera, feature in CAMERA_FEATURES.items()
            }
            for camera, feature in CAMERA_FEATURES.items():
                if images[feature].shape != image_shapes[camera]:
                    raise ValueError(
                        f"Image shape changed for {camera} in {episode_dir}: "
                        f"expected {image_shapes[camera]}, got {images[feature].shape}"
                    )
            dataset.add_frame(
                {
                    **images,
                    "observation.state": np.asarray(
                        frame["state20"],
                        dtype=np.float32,
                    ),
                    "action": np.asarray(frame["action20"], dtype=np.float32),
                    "is_success": np.asarray([is_success], dtype=np.bool_),
                    "done": np.asarray(
                        [index == len(frames) - 1],
                        dtype=np.bool_,
                    ),
                },
                task=prompt,
                timestamp=index / fps,
            )
        dataset.save_episode()
        total_frames += len(frames)

    if len(round_ids) > 1:
        raise ValueError(f"Mixed round IDs in one conversion: {sorted(round_ids)}")
    if len(policy_ids) > 1:
        raise ValueError(f"Mixed policy IDs in one conversion: {sorted(policy_ids)}")

    provenance = {
        "source_input": str(input_root),
        "round_id": next(iter(round_ids), None),
        "policy_id": next(iter(policy_ids), None),
        "episodes": len(episode_dirs),
        "frames": total_frames,
        "fps": int(fps),
        "allow_dry_run": bool(allow_dry_run),
    }
    provenance_path = output_root / "meta" / "recap_provenance.json"
    provenance_path.parent.mkdir(parents=True, exist_ok=True)
    provenance_path.write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return len(episode_dirs), total_frames


def main() -> None:
    """Run the staging conversion and print its auditable totals."""
    args = parse_args()
    episodes, frames = convert_dataset(
        args.input,
        args.output,
        args.repo_id,
        fps=args.fps,
        image_writer_threads=args.image_writer_threads,
        allow_dry_run=args.allow_dry_run,
    )
    print(f"Converted episodes={episodes}, frames={frames}, output={args.output}")


if __name__ == "__main__":
    main()
