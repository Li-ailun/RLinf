#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Offline R1 Pro replay: OpenPI-style keyboard controls, three cameras and curves.

Inspired by OpenPI's replay_lerobot_v21_parquet_images_keyboard.py. This entry is
self-contained within RLinf; it never publishes ROS commands or contacts a hub.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shlex
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from myscripts.lerobots_tools.r1pro_replay_io import (  # noqa: E402
    EpisodeMedia,
    ReplayDataset,
    ReplayEpisode,
)

HELP = """Terminal (press Enter):
  h / ls             help / list episode IDs
  p                   pause/resume (also Space in the image window)
  n / b               next/previous episode
  g N / i N           go to episode ID / list position (zero based)
  r / s / q           replay / stop / quit
  rate 0.5            change speed and replay current episode
  seek N              show frame N and pause (zero based)
  , / .               previous/next frame and pause
Window shortcuts: p Space n b r s q h , .; Esc quits.
End of episode: hold the final frame; press n or r (or --loop to repeat).
"""
ACTION_COLOR = (50, 170, 255)
STATE_COLOR = (255, 200, 70)


@dataclass(frozen=True)
class CurveChannel:
    name: str
    state_index: int
    action_index: int


def _semantic_name(name: str) -> str:
    name = str(name).removeprefix("target_")
    return re.sub(r"_(?:j|joint_?)(\d+)$", r"_joint\1", name)


def resolve_channels(info: dict) -> list[CurveChannel]:
    """Resolve action/state columns independently; never infer sides from source policy."""
    features = info["features"]
    shape = features["action"]["shape"]
    if shape not in ([16], [20]) or features["observation.state"]["shape"] != shape:
        raise ValueError("Expected matching 16D/20D physical state and action")
    dim = shape[0]
    arms = ("left", "right") if dim == 16 else ("right", "left")
    canonical = []
    for arm in arms:
        canonical.extend([f"{arm}_arm_joint{i}" for i in range(7)] + [f"{arm}_gripper"])
    if dim == 20:
        canonical.extend(f"torso_joint{i}" for i in range(4))
    requested = ["left_gripper", "right_gripper", "left_arm_joint0", "right_arm_joint0"]
    if dim == 20:
        requested.append("torso_joint0")
    maps = {}
    for key in ("observation.state", "action"):
        names = features[key].get("names")
        if names is None:
            names = canonical
        if len(names) != dim:
            raise ValueError(f"{key}: names must have {dim} entries")
        names = [_semantic_name(name) for name in names]
        if len(set(names)) != dim or not set(requested).issubset(names):
            raise ValueError(f"{key}: ambiguous/missing joint names: {names}")
        maps[key] = {name: names.index(name) for name in requested}
    return [
        CurveChannel(name, maps["observation.state"][name], maps["action"][name])
        for name in requested
    ]


def positive_float(value):
    number = float(value)
    if not np.isfinite(number) or number <= 0:
        raise ValueError("Value must be finite and positive")
    return number


class ReplayControls:
    """Transport position always denotes the frame currently displayed."""

    def __init__(self, episodes, *, episode_index=0, rate=1.0, loop=False):
        self.episodes = list(episodes)
        if episode_index not in self.episodes:
            raise ValueError(
                f"Episode {episode_index} not found; available: {self.episodes}"
            )
        self.episode_index = episode_index
        self.position = 0
        self.rate = positive_float(rate)
        self.loop = loop
        self.paused = self.stopped = self.quit = False

    def command(self, command: str, *, length: int):
        parts = shlex.split(command)
        if not parts:
            return
        op = parts[0].lower()
        if op == "h":
            print(HELP, flush=True)
        elif op == "ls":
            print(
                "Episodes (list index -> episode ID): "
                + str(list(enumerate(self.episodes))),
                flush=True,
            )
        elif op == "q":
            self.quit = True
        elif op == "p":
            if self.stopped:
                self.position = 0
                self.stopped = self.paused = False
            else:
                self.paused = not self.paused
        elif op == "s":
            self.stopped = self.paused = True
        elif op in ("seek", ",", "."):
            position = (
                int(parts[1])
                if op == "seek" and len(parts) == 2
                else self.position + (1 if op == "." else -1)
            )
            if op == "seek" and len(parts) != 2:
                raise ValueError("Usage: seek FRAME")
            if op != "seek":
                position = max(0, min(length - 1, position))
            if not 0 <= position < length:
                raise ValueError(f"Frame must be in 0..{length - 1}")
            self.position, self.paused, self.stopped = position, True, False
        elif op in ("n", "b", "g", "i", "r", "rate"):
            index = self.episodes.index(self.episode_index)
            new_rate = self.rate
            if op in ("g", "i", "rate") and len(parts) != 2:
                raise ValueError(f"Usage: {op} NUMBER")
            if op == "n":
                index = min(index + 1, len(self.episodes) - 1)
            elif op == "b":
                index = max(0, index - 1)
            elif op == "g":
                index = self.episodes.index(int(parts[1]))
            elif op == "i":
                index = int(parts[1])
            elif op == "rate":
                new_rate = positive_float(parts[1])
            if not 0 <= index < len(self.episodes):
                raise ValueError(f"List index must be in 0..{len(self.episodes) - 1}")
            self.episode_index, self.position, self.rate = (
                self.episodes[index],
                0,
                new_rate,
            )
            self.paused = self.stopped = False
        else:
            raise ValueError(f"Unknown command {command!r}; type h for help")

    def advance(self, length: int):
        if self.paused or self.stopped:
            return
        if self.position + 1 < length:
            self.position += 1
        elif self.loop:
            self.position = 0
        else:
            self.paused = True


def put_text(image, text, xy, scale=0.55, color=(230, 230, 230)):
    cv2.putText(
        image, str(text), xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA
    )


class CurvePanel:
    """Cache all trajectories once; only current values and cursor move per frame."""

    def __init__(self, episode: ReplayEpisode, channels, width=640, height=840):
        self.episode, self.channels = episode, channels
        self.base = np.full((height, width, 3), 24, dtype=np.uint8)
        put_text(self.base, "ACTION", (12, 24), color=ACTION_COLOR)
        put_text(self.base, "STATE", (110, 24), color=STATE_COLOR)
        put_text(self.base, "VR: shaded | POLICY: dark", (214, 24), scale=0.46)
        self.left, self.right = 75, width - 20
        self.x = np.rint(np.linspace(self.left, self.right, len(episode))).astype(
            np.int32
        )
        row_height = (height - 42) // len(channels)
        self.rows = []
        for i, channel in enumerate(channels):
            top = 42 + i * row_height
            y1, y2 = top + 42, top + row_height - 27
            self.rows.append((top, y1, y2))
            changes = np.r_[
                0, np.flatnonzero(np.diff(episode.sources)) + 1, len(episode)
            ]
            for start, end in zip(changes[:-1], changes[1:]):
                if episode.sources[start] == 1:
                    last_x = self.x[end] if end < len(episode) else self.right
                    cv2.rectangle(
                        self.base,
                        (int(self.x[start]), y1),
                        (int(last_x), y2),
                        (55, 48, 30),
                        -1,
                    )
            values = (
                episode.actions[:, channel.action_index],
                episode.states[:, channel.state_index],
            )
            lo, hi = (
                min(float(v.min()) for v in values),
                max(float(v.max()) for v in values),
            )
            margin = max((hi - lo) * 0.08, 0.01)
            lo, hi = lo - margin, hi + margin
            for y in (y1, (y1 + y2) // 2, y2):
                cv2.line(self.base, (self.left, y), (self.right, y), (65, 65, 65), 1)
            put_text(self.base, f"{hi:.3g}", (4, y1 + 5), scale=0.43)
            put_text(self.base, f"{lo:.3g}", (4, y2), scale=0.43)
            for value, color in zip(values, (ACTION_COLOR, STATE_COLOR)):
                y = np.rint(y2 - (value - lo) / (hi - lo) * (y2 - y1)).astype(np.int32)
                points = np.column_stack((self.x, y))
                cv2.polylines(self.base, [points], False, color, 1, cv2.LINE_AA)
                if len(points) == 1:
                    cv2.circle(self.base, tuple(map(int, points[0])), 3, color, -1)
            put_text(self.base, "0s", (self.left, y2 + 19), scale=0.43)
            put_text(
                self.base,
                f"{episode.timestamps[-1]:.2f}s",
                (self.right - 55, y2 + 19),
                scale=0.43,
            )
            put_text(self.base, channel.name, (12, top + 16), scale=0.59)

    def render(self, position: int):
        canvas = self.base.copy()
        for channel, (top, y1, y2) in zip(self.channels, self.rows):
            a = self.episode.actions[position, channel.action_index]
            s = self.episode.states[position, channel.state_index]
            put_text(canvas, f"a={a:.4f}  s={s:.4f}", (210, top + 16), scale=0.46)
            cv2.line(
                canvas,
                (int(self.x[position]), y1),
                (int(self.x[position]), y2),
                (255, 255, 255),
                1,
            )
        return canvas


def camera_panel(frame: np.ndarray, width: int, height: int, name: str):
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    h, w = frame.shape[:2]
    scale = min(width / w, height / h)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    resized = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    x, y = (width - size[0]) // 2, (height - size[1]) // 2
    canvas[y : y + size[1], x : x + size[0]] = resized
    cv2.rectangle(canvas, (0, 0), (width, 31), (15, 15, 15), -1)
    put_text(canvas, name, (12, 22), scale=0.6)
    return canvas


def compose_canvas(frames, dataset, episode, controls, curves):
    """Use the same frame position for images, source labels and all curve cursors."""
    high, left, right = (frames[c] for c in dataset.cameras)
    info = np.full((360, 640, 3), 20, np.uint8)
    source = {0: "POLICY", 1: "VR / INTERVENTION", -1: "UNKNOWN"}[
        int(episode.sources[controls.position])
    ]
    status = (
        "STOPPED" if controls.stopped else "PAUSED" if controls.paused else "PLAYING"
    )
    lines = [
        f"episode_{episode.episode_index:06d}   {dataset.dimension}D   {episode.outcome.upper()}",
        f"{status}   source: {source}",
        f"frame {controls.position}/{len(episode) - 1}   t={episode.timestamps[controls.position]:.3f}s",
        f"data: {dataset.fps:g} Hz   playback: {controls.rate:g}x",
        f"task: {episode.prompt[:70]}",
        "Space/p pause | n/b episode | r replay | s stop",
        ",/. frame step | q/Esc quit | h help",
        "Terminal: g ID | i INDEX | seek FRAME | rate SPEED",
    ]
    for i, line in enumerate(lines):
        put_text(info, line, (15, 35 + i * 39), scale=0.52 if i > 3 else 0.62)
    top = np.concatenate((camera_panel(high, 640, 360, "cam_high"), info), axis=1)
    bottom = np.concatenate(
        (
            camera_panel(left, 640, 480, "cam_left_wrist"),
            camera_panel(right, 640, 480, "cam_right_wrist"),
        ),
        axis=1,
    )
    return np.concatenate(
        (np.concatenate((top, bottom), axis=0), curves.render(controls.position)),
        axis=1,
    )


def _terminal_input(commands):
    while True:
        try:
            commands.put(input().strip())
        except EOFError:
            return
        except KeyboardInterrupt:
            commands.put("q")
            return


def run_gui(dataset, channels, controls, *, window_scale=0.8):
    if sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        raise RuntimeError(
            "No graphical display; run on your desktop or use --headless --max-frames 3"
        )
    window = "R1 Pro LeRobot keyboard replay"
    commands = queue.Queue()
    threading.Thread(target=_terminal_input, args=(commands,), daemon=True).start()
    media = None
    loaded_id = None
    last_image_position = None
    last_display = None
    deadline = time.monotonic()
    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, int(1920 * window_scale), int(840 * window_scale))
        print(HELP, flush=True)
        while not controls.quit:
            if loaded_id != controls.episode_index:
                if media is not None:
                    media.close()
                episode = dataset.load_episode(controls.episode_index)
                media = EpisodeMedia(dataset, episode)
                curves = CurvePanel(episode, channels)
                loaded_id = controls.episode_index
                last_image_position = last_display = None
                deadline = time.monotonic() + 1 / (dataset.fps * controls.rate)
                print(
                    f"[PLAY] episode={loaded_id} frames={len(episode)} outcome={episode.outcome}",
                    flush=True,
                )
            if last_image_position != controls.position:
                frames = media.read(controls.position)
                last_image_position = controls.position
            display = (
                loaded_id,
                controls.position,
                controls.paused,
                controls.stopped,
                controls.rate,
            )
            if display != last_display:
                cv2.imshow(
                    window, compose_canvas(frames, dataset, episode, controls, curves)
                )
                last_display = display
            key = cv2.waitKey(10)
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key >= 0:
                key &= 0xFF
                if key == 27:
                    commands.put("q")
                elif key == 32:
                    commands.put("p")
                elif chr(key) in "hpnb rsq,.":
                    commands.put(chr(key))
            changed = False
            while not commands.empty():
                command = commands.get_nowait()
                try:
                    controls.command(command, length=len(episode))
                except ValueError as exc:
                    print(f"[COMMAND] {exc}", flush=True)
                changed = True
                # A new episode's frame limits must be loaded before the next command.
                if controls.episode_index != loaded_id or controls.quit:
                    break
            now = time.monotonic()
            if changed:
                deadline = now + 1 / (dataset.fps * controls.rate)
            elif now >= deadline:
                controls.advance(len(episode))
                deadline = now + 1 / (dataset.fps * controls.rate)
    finally:
        if media is not None:
            media.close()
        cv2.destroyAllWindows()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--rate", type=positive_float, default=1.0)
    parser.add_argument("--window-scale", type=positive_float, default=0.8)
    parser.add_argument("--loop", action="store_true", help="Loop the current episode")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Decode/render without GUI or writing files",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=3,
        help="Frames to render in headless mode (default: 3)",
    )
    args = parser.parse_args(argv)
    if args.max_frames <= 0:
        parser.error("--max-frames must be positive")
    dataset = ReplayDataset(args.root)
    channels = resolve_channels(dataset.info)
    controls = ReplayControls(
        dataset.episodes,
        episode_index=args.episode_index,
        rate=args.rate,
        loop=args.loop,
    )
    if args.headless:
        episode = dataset.load_episode(args.episode_index)
        curves = CurvePanel(episode, channels)
        count = min(len(episode), args.max_frames)
        with EpisodeMedia(dataset, episode) as media:
            for position in range(count):
                controls.position = position
                canvas = compose_canvas(
                    media.read(position), dataset, episode, controls, curves
                )
        print(
            json.dumps({
                "episode_index": args.episode_index,
                "frames_rendered": count,
                "physical_dim": dataset.dimension,
                "curve_channels": [c.name for c in channels],
                "canvas_shape": list(canvas.shape),
            })
        )
    else:
        run_gui(dataset, channels, controls, window_scale=args.window_scale)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except Exception as error:
        print(f"[ERROR] {error}", file=sys.stderr, flush=True)
        raise SystemExit(1) from error
