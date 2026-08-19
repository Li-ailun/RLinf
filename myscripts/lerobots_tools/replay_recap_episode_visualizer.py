#!/usr/bin/env python3
"""
Interactive episode visualizer for the R1 Pro RECAP LeRobot dataset.

Main view
---------
- cam_high
- cam_left_wrist
- cam_right_wrist
- episode / source / frame information
- synchronized Action vs State curve for a selectable 20D dimension
- POLICY / INTERVENTION timeline
- current-frame cursor

Designed for:
  /home/lixiang/PROJECT/RLinf/datasets/lerobot/r1pro_recap_round_001_mixed

The reader is deliberately schema-tolerant:
- LeRobot parquet images stored as bytes/path/arrays
- video-reference structs containing path + timestamp
- optional RECAP columns such as action_source/intervention_flag
- optional debug columns such as action_chunk_index/policy_query_id

No robot command is sent. This is visualization only.
"""

from __future__ import annotations

from pathlib import Path
import argparse
import json
import math
import queue
import shlex
import threading
import time
from typing import Any

import cv2
import numpy as np
import pandas as pd


DIM_NAMES = [
    "right_arm_j0",
    "right_arm_j1",
    "right_arm_j2",
    "right_arm_j3",
    "right_arm_j4",
    "right_arm_j5",
    "right_arm_j6",
    "right_gripper",
    "left_arm_j0",
    "left_arm_j1",
    "left_arm_j2",
    "left_arm_j3",
    "left_arm_j4",
    "left_arm_j5",
    "left_arm_j6",
    "left_gripper",
    "torso_j0",
    "torso_j1",
    "torso_j2",
    "torso_j3",
]

HELP_TEXT = r"""
Examples:

python myscripts/lerobots_tools/replay_recap_episode_visualizer.py \
  --root /home/lixiang/PROJECT/RLinf/datasets/lerobot/r1pro_recap_round_001_mixed \
  --episode-index 4 \
  --rate 1

Terminal commands:
  h / help          show help
  ls                list episodes
  p                 pause / resume
  n                 next episode
  b                 previous episode
  g 6               go to episode_index=6
  i 6               go to episode list index=6
  rate 0.5          replay at 0.5x
  rate 1             replay at 1x
  rate 2             replay at 2x
  dim 3              show right_arm_j3
  dim right_arm_j3   show right_arm_j3
  seek 550           seek to frame 550 and pause
  r                 replay current episode
  s                 stop / idle
  q                 quit

OpenCV-window keys:
  h       help
  p/space pause / resume
  n/b     next / previous episode
  r       replay
  s       stop
  q/ESC   quit
  [ / ]   previous / next 20D dimension
  j / k   previous / next frame (and pause)
"""


def log(msg: str) -> None:
    print(msg, flush=True)


def load_info(root: Path) -> dict:
    p = root / "meta" / "info.json"
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def infer_camera_keys(info: dict) -> list[str]:
    keys = [
        k
        for k in info.get("features", {})
        if k.startswith("observation.images.")
    ]

    def priority(k: str) -> int:
        lk = k.lower()
        if "cam_high" in lk or "head" in lk or "high" in lk:
            return 0
        if "left" in lk and "wrist" in lk:
            return 1
        if "right" in lk and "wrist" in lk:
            return 2
        return 10

    return sorted(keys, key=priority)


def short_cam_name(cam_key: str | None) -> str:
    if cam_key is None:
        return "missing"
    return cam_key.split(".")[-1]


def find_parquets(root: Path) -> list[Path]:
    ps = sorted((root / "data").glob("**/*.parquet"))
    if not ps:
        raise FileNotFoundError(f"No parquet files found under {root / 'data'}")
    return ps


def build_episode_list(root: Path) -> list[dict]:
    found: dict[int, Path] = {}

    for p in find_parquets(root):
        try:
            df_idx = pd.read_parquet(p, columns=["episode_index"])
        except Exception:
            df_idx = pd.read_parquet(p)

        if "episode_index" in df_idx.columns:
            for value in df_idx["episode_index"].dropna().unique():
                found.setdefault(int(value), p)
        else:
            # Fallback for one-episode-per-file layouts.
            digits = [
                int(tok)
                for tok in p.stem.replace("-", "_").split("_")
                if tok.isdigit()
            ]
            if digits:
                found.setdefault(digits[0], p)

    episodes = [
        {"episode_index": ep_idx, "parquet": p}
        for ep_idx, p in sorted(found.items())
    ]
    for i, ep in enumerate(episodes):
        ep["list_index"] = i
    return episodes


def find_by_episode_index(episodes: list[dict], ep_idx: int) -> int | None:
    for i, ep in enumerate(episodes):
        if int(ep["episode_index"]) == int(ep_idx):
            return i
    return None


def load_episode_dataframe(ep: dict) -> pd.DataFrame:
    df = pd.read_parquet(ep["parquet"])

    if "episode_index" in df.columns:
        df = df[df["episode_index"] == ep["episode_index"]].copy()

    if "frame_index" in df.columns:
        df = df.sort_values("frame_index").reset_index(drop=True)
    elif "timestamp" in df.columns:
        df = df.sort_values("timestamp").reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    return df


def pick_existing_column(df: pd.DataFrame, names: list[str]) -> str | None:
    for name in names:
        if name in df.columns:
            return name
    return None


def get_vector(value: Any, expected_dim: int = 20) -> np.ndarray | None:
    if value is None:
        return None

    try:
        if isinstance(value, float) and np.isnan(value):
            return None
    except Exception:
        pass

    if isinstance(value, dict):
        for key in ("values", "data", "array"):
            if key in value:
                return get_vector(value[key], expected_dim)

    try:
        arr = np.asarray(value, dtype=np.float32).reshape(-1)
    except Exception:
        return None

    if arr.size < expected_dim:
        return None
    return arr[:expected_dim].copy()


def row_source(row: pd.Series) -> str:
    # Prefer explicit action_source.
    if "action_source" in row.index:
        try:
            value = int(row["action_source"])
            if value == 1:
                return "INTERVENTION"
            if value == 0:
                return "POLICY"
        except Exception:
            pass

    # Fallback to intervention flag.
    if "intervention_flag" in row.index:
        try:
            return "INTERVENTION" if bool(row["intervention_flag"]) else "POLICY"
        except Exception:
            pass

    if "control_source" in row.index:
        value = str(row["control_source"]).strip().lower()
        if "intervention" in value or value == "vr":
            return "INTERVENTION"
        if "policy" in value:
            return "POLICY"

    return "UNKNOWN"


def get_bool_from_df(df: pd.DataFrame, names: list[str]) -> bool | None:
    col = pick_existing_column(df, names)
    if col is None or len(df) == 0:
        return None

    values = df[col].dropna()
    if len(values) == 0:
        return None
    try:
        return bool(values.iloc[-1])
    except Exception:
        return None


def classify_episode(df: pd.DataFrame) -> str:
    has_intervention = any(row_source(df.iloc[i]) == "INTERVENTION" for i in range(len(df)))
    success = get_bool_from_df(
        df,
        ["is_success", "success", "episode_success", "task_success"],
    )

    prefix = "Correction" if has_intervention else "Pure policy"
    if success is True:
        return f"{prefix} / Success"
    if success is False:
        return f"{prefix} / Failure"
    return prefix


class MediaDecoder:
    """Decode image values and cache video handles for LeRobot video refs."""

    VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

    def __init__(self, root: Path):
        self.root = root
        self._caps: dict[Path, cv2.VideoCapture] = {}

    def close(self) -> None:
        for cap in self._caps.values():
            cap.release()
        self._caps.clear()

    def _resolve(self, path_value: str | Path) -> Path:
        p = Path(path_value)
        if not p.is_absolute():
            p = self.root / p
        return p

    def _read_video(
        self,
        path: Path,
        *,
        timestamp_s: float | None,
        frame_index: int | None,
    ) -> np.ndarray | None:
        cap = self._caps.get(path)
        if cap is None:
            cap = cv2.VideoCapture(str(path))
            self._caps[path] = cap

        if not cap.isOpened():
            return None

        if timestamp_s is not None and np.isfinite(timestamp_s):
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, timestamp_s) * 1000.0)
        elif frame_index is not None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_index)))

        ok, frame = cap.read()
        return frame if ok else None

    def decode(
        self,
        value: Any,
        *,
        fallback_timestamp_s: float | None = None,
        fallback_frame_index: int | None = None,
    ) -> np.ndarray | None:
        if value is None:
            return None

        try:
            if isinstance(value, float) and np.isnan(value):
                return None
        except Exception:
            pass

        if isinstance(value, dict):
            if value.get("bytes") is not None:
                data = value["bytes"]
                if isinstance(data, memoryview):
                    data = data.tobytes()
                return cv2.imdecode(
                    np.frombuffer(data, dtype=np.uint8),
                    cv2.IMREAD_COLOR,
                )

            if value.get("path") is not None:
                path = self._resolve(value["path"])
                timestamp_s = value.get("timestamp", value.get("time", fallback_timestamp_s))
                frame_index = value.get("frame_index", fallback_frame_index)

                if path.suffix.lower() in self.VIDEO_SUFFIXES:
                    try:
                        timestamp_s = None if timestamp_s is None else float(timestamp_s)
                    except Exception:
                        timestamp_s = fallback_timestamp_s
                    try:
                        frame_index = None if frame_index is None else int(frame_index)
                    except Exception:
                        frame_index = fallback_frame_index
                    return self._read_video(
                        path,
                        timestamp_s=timestamp_s,
                        frame_index=frame_index,
                    )

                return cv2.imread(str(path), cv2.IMREAD_COLOR)

            for key in ("array", "data", "image"):
                if key in value:
                    return self.decode(
                        value[key],
                        fallback_timestamp_s=fallback_timestamp_s,
                        fallback_frame_index=fallback_frame_index,
                    )

        if isinstance(value, (bytes, bytearray, memoryview)):
            data = value.tobytes() if isinstance(value, memoryview) else bytes(value)
            return cv2.imdecode(
                np.frombuffer(data, dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )

        if isinstance(value, str):
            path = self._resolve(value)
            if path.suffix.lower() in self.VIDEO_SUFFIXES:
                return self._read_video(
                    path,
                    timestamp_s=fallback_timestamp_s,
                    frame_index=fallback_frame_index,
                )
            if path.exists():
                return cv2.imread(str(path), cv2.IMREAD_COLOR)
            return None

        if hasattr(value, "__array__"):
            return array_to_bgr(np.asarray(value))

        return None


def array_to_bgr(arr: np.ndarray) -> np.ndarray | None:
    arr = np.asarray(arr)

    if arr.ndim == 1 and arr.dtype == np.uint8:
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)

    if arr.ndim == 3:
        if arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
            arr = np.transpose(arr, (1, 2, 0))

        if arr.dtype != np.uint8:
            if arr.size and float(np.nanmax(arr)) <= 1.5:
                arr = arr * 255.0
            arr = np.clip(arr, 0, 255).astype(np.uint8)

        if arr.shape[2] == 3:
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        if arr.shape[2] == 4:
            return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
        if arr.shape[2] == 1:
            return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)

    if arr.ndim == 2:
        if arr.dtype != np.uint8:
            if arr.size and float(np.nanmax(arr)) <= 1.5:
                arr = arr * 255.0
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)

    return None


def put_text(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    *,
    scale: float = 0.65,
    color: tuple[int, int, int] = (240, 240, 240),
    bg: tuple[int, int, int] = (20, 20, 20),
    thickness: int = 1,
) -> None:
    x, y = org
    cv2.putText(
        img, text, (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale, bg, thickness + 3, cv2.LINE_AA,
    )
    cv2.putText(
        img, text, (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale, color, thickness, cv2.LINE_AA,
    )


def resize_with_pad(
    frame: np.ndarray | None,
    box_w: int,
    box_h: int,
) -> np.ndarray:
    canvas = np.zeros((box_h, box_w, 3), dtype=np.uint8)
    if frame is None:
        put_text(canvas, "NO IMAGE", (30, 55), color=(120, 120, 120))
        return canvas

    h, w = frame.shape[:2]
    if h <= 0 or w <= 0:
        return canvas

    scale = min(box_w / w, box_h / h)
    nw = max(1, int(w * scale))
    nh = max(1, int(h * scale))
    interp = cv2.INTER_AREA if scale <= 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (nw, nh), interpolation=interp)

    x0 = (box_w - nw) // 2
    y0 = (box_h - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def pick_cam(
    cam_keys: list[str],
    includes: list[str],
    fallback_idx: int | None = None,
) -> str | None:
    for cam in cam_keys:
        lk = cam.lower()
        if all(x in lk for x in includes):
            return cam
    if fallback_idx is not None and 0 <= fallback_idx < len(cam_keys):
        return cam_keys[fallback_idx]
    return None


def extract_trajectory_arrays(
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(df)
    actions = np.full((n, 20), np.nan, dtype=np.float32)
    states = np.full((n, 20), np.nan, dtype=np.float32)
    sources = np.zeros(n, dtype=np.int8)

    action_col = pick_existing_column(
        df,
        ["action", "action20", "actions"],
    )
    state_col = pick_existing_column(
        df,
        ["observation.state", "state", "state20"],
    )

    for i in range(n):
        if action_col is not None:
            a = get_vector(df.iloc[i][action_col])
            if a is not None:
                actions[i] = a

        if state_col is not None:
            s = get_vector(df.iloc[i][state_col])
            if s is not None:
                states[i] = s

        sources[i] = 1 if row_source(df.iloc[i]) == "INTERVENTION" else 0

    return actions, states, sources


def robust_plot_range(a: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    values = np.concatenate(
        [
            a[np.isfinite(a)],
            s[np.isfinite(s)],
        ]
    )

    if len(values) == 0:
        return -1.0, 1.0

    if len(values) >= 20:
        lo, hi = np.percentile(values, [1.0, 99.0])
    else:
        lo, hi = float(np.min(values)), float(np.max(values))

    if not np.isfinite(lo) or not np.isfinite(hi):
        return -1.0, 1.0

    if abs(hi - lo) < 1e-6:
        pad = max(abs(lo) * 0.1, 0.1)
    else:
        pad = 0.12 * (hi - lo)
    return float(lo - pad), float(hi + pad)


def draw_source_timeline(
    img: np.ndarray,
    sources: np.ndarray,
    current_idx: int,
    *,
    x0: int,
    y0: int,
    width: int,
    height: int,
) -> None:
    n = max(len(sources), 1)

    # Draw contiguous segments instead of one rectangle per frame.
    start = 0
    while start < len(sources):
        value = int(sources[start])
        end = start + 1
        while end < len(sources) and int(sources[end]) == value:
            end += 1

        xa = x0 + int(round(width * start / n))
        xb = x0 + int(round(width * end / n))
        # POLICY: dark cyan/blue, INTERVENTION: pink/magenta.
        color = (170, 95, 40) if value == 0 else (185, 85, 180)
        cv2.rectangle(img, (xa, y0), (max(xa + 1, xb), y0 + height), color, -1)
        start = end

    cursor_x = x0 + int(round(width * min(max(current_idx, 0), n - 1) / max(n - 1, 1)))
    cv2.line(img, (cursor_x, y0 - 4), (cursor_x, y0 + height + 4), (255, 255, 255), 2)
    cv2.rectangle(img, (x0, y0), (x0 + width, y0 + height), (110, 110, 110), 1)


def draw_trajectory_panel(
    width: int,
    height: int,
    actions: np.ndarray,
    states: np.ndarray,
    sources: np.ndarray,
    frame_idx: int,
    dim: int,
) -> np.ndarray:
    panel = np.full((height, width, 3), 18, dtype=np.uint8)

    margin_l = 66
    margin_r = 18
    margin_t = 54
    margin_b = 80
    plot_w = max(width - margin_l - margin_r, 10)
    plot_h = max(height - margin_t - margin_b, 10)
    x0 = margin_l
    y0 = margin_t

    a = actions[:, dim] if len(actions) else np.asarray([])
    s = states[:, dim] if len(states) else np.asarray([])
    ymin, ymax = robust_plot_range(a, s)

    put_text(
        panel,
        f"{dim:02d} {DIM_NAMES[dim]}",
        (18, 30),
        scale=0.72,
        color=(245, 245, 245),
    )

    # Faint intervention shading.
    n = len(actions)
    if n > 0:
        start = 0
        while start < n:
            value = int(sources[start])
            end = start + 1
            while end < n and int(sources[end]) == value:
                end += 1
            if value == 1:
                xa = x0 + int(round(plot_w * start / max(n - 1, 1)))
                xb = x0 + int(round(plot_w * min(end, n - 1) / max(n - 1, 1)))
                overlay = panel.copy()
                cv2.rectangle(
                    overlay,
                    (xa, y0),
                    (max(xa + 1, xb), y0 + plot_h),
                    (80, 35, 80),
                    -1,
                )
                cv2.addWeighted(overlay, 0.28, panel, 0.72, 0, panel)
            start = end

    # Grid.
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = y0 + int(round(plot_h * frac))
        cv2.line(panel, (x0, yy), (x0 + plot_w, yy), (55, 55, 55), 1)

    cv2.rectangle(panel, (x0, y0), (x0 + plot_w, y0 + plot_h), (100, 100, 100), 1)

    def xy(i: int, value: float) -> tuple[int, int]:
        x = x0 + int(round(plot_w * i / max(n - 1, 1)))
        norm = (value - ymin) / max(ymax - ymin, 1e-8)
        y = y0 + plot_h - int(round(np.clip(norm, 0.0, 1.0) * plot_h))
        return x, y

    def draw_series(values: np.ndarray, color: tuple[int, int, int], thickness: int):
        if n <= 1:
            return
        points = []
        last_i = None
        for i, value in enumerate(values):
            if np.isfinite(value):
                if last_i is not None and i != last_i + 1:
                    if len(points) >= 2:
                        cv2.polylines(
                            panel,
                            [np.asarray(points, dtype=np.int32)],
                            False,
                            color,
                            thickness,
                            cv2.LINE_AA,
                        )
                    points = []
                points.append(xy(i, float(value)))
                last_i = i
            else:
                if len(points) >= 2:
                    cv2.polylines(
                        panel,
                        [np.asarray(points, dtype=np.int32)],
                        False,
                        color,
                        thickness,
                        cv2.LINE_AA,
                    )
                points = []
                last_i = None
        if len(points) >= 2:
            cv2.polylines(
                panel,
                [np.asarray(points, dtype=np.int32)],
                False,
                color,
                thickness,
                cv2.LINE_AA,
            )

    # BGR: action orange-ish; state green.
    draw_series(a, (75, 165, 245), 2)
    draw_series(s, (105, 220, 120), 2)

    if n:
        cursor_x = x0 + int(round(plot_w * min(max(frame_idx, 0), n - 1) / max(n - 1, 1)))
        cv2.line(panel, (cursor_x, y0), (cursor_x, y0 + plot_h), (245, 245, 245), 1)

    put_text(panel, f"{ymax:+.3f}", (5, y0 + 10), scale=0.42, color=(165, 165, 165))
    put_text(panel, f"{ymin:+.3f}", (5, y0 + plot_h), scale=0.42, color=(165, 165, 165))

    legend_y = height - 48
    cv2.line(panel, (18, legend_y), (45, legend_y), (75, 165, 245), 3)
    put_text(panel, "Action", (52, legend_y + 5), scale=0.47)

    cv2.line(panel, (130, legend_y), (157, legend_y), (105, 220, 120), 3)
    put_text(panel, "State", (164, legend_y + 5), scale=0.47)

    timeline_x = 270
    timeline_w = max(width - timeline_x - 22, 30)
    draw_source_timeline(
        panel,
        sources,
        frame_idx,
        x0=timeline_x,
        y0=legend_y - 7,
        width=timeline_w,
        height=14,
    )
    put_text(panel, "P/VR", (timeline_x - 50, legend_y + 5), scale=0.42)

    return panel


def value_or_dash(row: pd.Series, names: list[str]) -> str:
    for name in names:
        if name in row.index:
            value = row[name]
            try:
                if pd.isna(value):
                    continue
            except Exception:
                pass
            return str(value)
    return "-"


def make_info_panel(
    width: int,
    height: int,
    ep: dict,
    df: pd.DataFrame,
    actions: np.ndarray,
    states: np.ndarray,
    frame_idx: int,
    fps: float,
    rate: float,
    paused: bool,
    stopped: bool,
    dim: int,
) -> np.ndarray:
    panel = np.full((height, width, 3), 18, dtype=np.uint8)
    row = df.iloc[min(max(frame_idx, 0), len(df) - 1)]

    source = row_source(row)
    source_color = (190, 125, 55) if source == "POLICY" else (210, 105, 205)
    status = "STOPPED" if stopped else ("PAUSED" if paused else "PLAYING")
    ep_idx = int(ep["episode_index"])
    category = ep.get("category") or classify_episode(df)

    if "timestamp" in row.index:
        try:
            t = float(row["timestamp"])
        except Exception:
            t = frame_idx / fps
    else:
        t = frame_idx / fps

    action_value = actions[frame_idx, dim] if np.isfinite(actions[frame_idx, dim]) else np.nan
    state_value = states[frame_idx, dim] if np.isfinite(states[frame_idx, dim]) else np.nan

    y = 40
    put_text(panel, f"episode_{ep_idx:06d}", (26, y), scale=0.95)
    y += 42
    put_text(panel, category, (26, y), scale=0.62, color=(210, 210, 210))
    y += 48

    put_text(panel, f"{source}", (26, y), scale=0.85, color=source_color)
    put_text(panel, status, (260, y), scale=0.62)
    y += 42

    put_text(
        panel,
        f"frame {frame_idx}/{len(df)-1}   t={t:.3f}s   rate={rate:g}x",
        (26, y),
        scale=0.58,
    )
    y += 38

    chunk_idx = value_or_dash(row, ["action_chunk_index"])
    query_id = value_or_dash(row, ["policy_query_id"])
    intervention_flag = value_or_dash(row, ["intervention_flag"])
    put_text(
        panel,
        f"chunk={chunk_idx}   query={query_id}   intervention={intervention_flag}",
        (26, y),
        scale=0.52,
    )
    y += 45

    put_text(panel, f"dim {dim:02d}: {DIM_NAMES[dim]}", (26, y), scale=0.68)
    y += 38

    a_text = "nan" if not np.isfinite(action_value) else f"{action_value:+.6f}"
    s_text = "nan" if not np.isfinite(state_value) else f"{state_value:+.6f}"
    put_text(panel, f"Action = {a_text}", (26, y), scale=0.64, color=(75, 165, 245))
    y += 34
    put_text(panel, f"State  = {s_text}", (26, y), scale=0.64, color=(105, 220, 120))
    y += 42

    put_text(panel, "keys: p/space pause   j/k frame", (26, y), scale=0.48, color=(175, 175, 175))
    y += 26
    put_text(panel, "[/] dimension   n/b episode", (26, y), scale=0.48, color=(175, 175, 175))
    y += 26
    put_text(panel, "terminal: dim 3 | seek 550 | rate 0.5", (26, y), scale=0.48, color=(175, 175, 175))

    return panel


def decode_frame_row(
    row: pd.Series,
    decoder: MediaDecoder,
    cam_keys: list[str],
    frame_idx: int,
    fps: float,
) -> dict[str, np.ndarray | None]:
    timestamp = None
    if "timestamp" in row.index:
        try:
            timestamp = float(row["timestamp"])
        except Exception:
            timestamp = None
    if timestamp is None:
        timestamp = frame_idx / fps

    frames = {}
    for cam in cam_keys:
        value = row[cam] if cam in row.index else None
        frames[cam] = decoder.decode(
            value,
            fallback_timestamp_s=timestamp,
            fallback_frame_index=frame_idx,
        )
    return frames


def compose_canvas(
    frames: dict[str, np.ndarray | None],
    cam_keys: list[str],
    ep: dict,
    df: pd.DataFrame,
    actions: np.ndarray,
    states: np.ndarray,
    sources: np.ndarray,
    frame_idx: int,
    fps: float,
    rate: float,
    paused: bool,
    stopped: bool,
    dim: int,
) -> np.ndarray:
    # 1600 x 850:
    # top: high camera 800x450 | info 800x450
    # bottom: left 533x400 | right 533x400 | synchronized plot 534x400
    high_key = pick_cam(cam_keys, ["high"], fallback_idx=0)
    left_key = pick_cam(cam_keys, ["left", "wrist"], fallback_idx=1)
    right_key = pick_cam(cam_keys, ["right", "wrist"], fallback_idx=2)

    high = resize_with_pad(frames.get(high_key), 800, 450)
    put_text(high, short_cam_name(high_key), (18, 34), scale=0.72)

    info = make_info_panel(
        800, 450,
        ep, df, actions, states,
        frame_idx, fps, rate, paused, stopped, dim,
    )

    left = resize_with_pad(frames.get(left_key), 533, 400)
    right = resize_with_pad(frames.get(right_key), 533, 400)
    put_text(left, short_cam_name(left_key), (15, 32), scale=0.68)
    put_text(right, short_cam_name(right_key), (15, 32), scale=0.68)

    plot = draw_trajectory_panel(
        534, 400,
        actions, states, sources,
        frame_idx, dim,
    )

    top = np.concatenate([high, info], axis=1)
    bottom = np.concatenate([left, right, plot], axis=1)
    return np.concatenate([top, bottom], axis=0)


def print_help() -> None:
    log(HELP_TEXT)


def list_episodes(episodes: list[dict], current_i: int) -> None:
    log("")
    log("Episodes:")
    for i, ep in enumerate(episodes):
        mark = "=>" if i == current_i else "  "
        label = ep.get("category", "")
        log(
            f"{mark} list_index={i:03d}  "
            f"episode_{int(ep['episode_index']):06d}  "
            f"{label:<28}  {ep['parquet'].name}"
        )
    log("")


def input_thread_fn(cmd_q: queue.Queue) -> None:
    while True:
        try:
            line = input()
        except EOFError:
            break
        except KeyboardInterrupt:
            cmd_q.put("q")
            break
        cmd_q.put(line.strip())


def parse_rate(value: str) -> float | None:
    try:
        rate = float(value)
    except Exception:
        return None
    if not np.isfinite(rate) or rate <= 0:
        return None
    return rate


def parse_dim(value: str) -> int | None:
    try:
        dim = int(value)
        if 0 <= dim < len(DIM_NAMES):
            return dim
    except Exception:
        pass

    value = value.strip().lower()
    for i, name in enumerate(DIM_NAMES):
        if name.lower() == value:
            return i
    return None


def handle_terminal_command(
    cmd: str,
    state: dict,
    episodes: list[dict],
    current_i: int,
    frame_idx: int,
) -> tuple[str, int] | None:
    cmd = cmd.strip()
    if not cmd:
        return None

    try:
        parts = shlex.split(cmd)
    except Exception:
        parts = cmd.split()
    if not parts:
        return None

    op = parts[0].lower()

    if op in ("h", "help"):
        print_help()
        return None

    if op == "ls":
        list_episodes(episodes, current_i)
        return None

    if op == "p":
        state["paused"] = not state["paused"]
        log(f"[CMD] paused={state['paused']}")
        return None

    if op == "n":
        return ("goto", min(current_i + 1, len(episodes) - 1))

    if op == "b":
        return ("goto", max(current_i - 1, 0))

    if op == "g" and len(parts) >= 2:
        try:
            ep_idx = int(parts[1])
        except Exception:
            log("[ERR] usage: g 6")
            return None
        target = find_by_episode_index(episodes, ep_idx)
        if target is None:
            log(f"[ERR] episode_{ep_idx:06d} not found")
            return None
        return ("goto", target)

    if op == "i" and len(parts) >= 2:
        try:
            target = int(parts[1])
        except Exception:
            log("[ERR] usage: i 6")
            return None
        if not 0 <= target < len(episodes):
            log(f"[ERR] list index must be 0..{len(episodes)-1}")
            return None
        return ("goto", target)

    if op == "rate" and len(parts) >= 2:
        rate = parse_rate(parts[1])
        if rate is None:
            log("[ERR] invalid rate")
            return None
        state["rate"] = rate
        log(f"[CMD] rate={rate:g}x")
        return None

    if op == "dim" and len(parts) >= 2:
        dim = parse_dim(parts[1])
        if dim is None:
            log("[ERR] dim must be 0..19 or one of:")
            log("      " + ", ".join(DIM_NAMES))
            return None
        state["dim"] = dim
        log(f"[CMD] dim={dim}: {DIM_NAMES[dim]}")
        return None

    if op == "seek" and len(parts) >= 2:
        try:
            target = int(parts[1])
        except Exception:
            log("[ERR] usage: seek 550")
            return None
        state["paused"] = True
        return ("seek", target)

    if op == "r":
        return ("replay", current_i)

    if op == "s":
        state["stopped"] = True
        state["paused"] = False
        return ("stop", current_i)

    if op == "q":
        state["quit"] = True
        return ("quit", current_i)

    log(f"[ERR] unknown command: {cmd}. Type h for help.")
    return None


def key_to_action(
    key: int,
    state: dict,
    current_i: int,
    episodes: list[dict],
    frame_idx: int,
) -> tuple[str, int] | None:
    if key < 0:
        return None
    key &= 0xFF

    if key in (27, ord("q")):
        state["quit"] = True
        return ("quit", current_i)

    if key in (ord("p"), ord(" ")):
        state["paused"] = not state["paused"]
        return None

    if key == ord("n"):
        return ("goto", min(current_i + 1, len(episodes) - 1))

    if key == ord("b"):
        return ("goto", max(current_i - 1, 0))

    if key == ord("r"):
        return ("replay", current_i)

    if key == ord("s"):
        state["stopped"] = True
        return ("stop", current_i)

    if key == ord("h"):
        print_help()
        return None

    if key == ord("["):
        state["dim"] = (state["dim"] - 1) % 20
        log(f"[DIM] {state['dim']}: {DIM_NAMES[state['dim']]}")
        return None

    if key == ord("]"):
        state["dim"] = (state["dim"] + 1) % 20
        log(f"[DIM] {state['dim']}: {DIM_NAMES[state['dim']]}")
        return None

    if key == ord("j"):
        state["paused"] = True
        return ("seek", frame_idx - 1)

    if key == ord("k"):
        state["paused"] = True
        return ("seek", frame_idx + 1)

    return None


def poll_terminal_commands(
    cmd_q: queue.Queue,
    state: dict,
    episodes: list[dict],
    current_i: int,
    frame_idx: int,
) -> tuple[str, int] | None:
    while True:
        try:
            cmd = cmd_q.get_nowait()
        except queue.Empty:
            return None
        action = handle_terminal_command(
            cmd, state, episodes, current_i, frame_idx
        )
        if action is not None:
            return action


def play_episode(
    *,
    root: Path,
    window_name: str,
    decoder: MediaDecoder,
    cmd_q: queue.Queue,
    state: dict,
    episodes: list[dict],
    current_i: int,
    cam_keys: list[str],
    fps: float,
) -> tuple[str, int]:
    ep = episodes[current_i]
    ep_idx = int(ep["episode_index"])

    try:
        df = load_episode_dataframe(ep)
    except Exception as error:
        log(f"[ERR] failed to load episode_{ep_idx:06d}: {error}")
        return ("stop", current_i)

    if len(df) == 0:
        log(f"[ERR] episode_{ep_idx:06d} is empty")
        return ("stop", current_i)

    ep["category"] = classify_episode(df)
    actions, states, sources = extract_trajectory_arrays(df)

    log("")
    log(
        f"[PLAY] list_index={current_i} "
        f"episode_{ep_idx:06d} "
        f"frames={len(df)} "
        f"category='{ep['category']}' "
        f"rate={state['rate']:g}x"
    )

    frame_idx = 0
    last_canvas = None

    while not state.get("quit", False):
        terminal_action = poll_terminal_commands(
            cmd_q,
            state,
            episodes,
            current_i,
            frame_idx,
        )
        if terminal_action is not None:
            op, target = terminal_action
            if op == "seek":
                frame_idx = int(np.clip(target, 0, len(df) - 1))
            else:
                return terminal_action

        frame_idx = int(np.clip(frame_idx, 0, len(df) - 1))

        row = df.iloc[frame_idx]
        frames = decode_frame_row(
            row,
            decoder,
            cam_keys,
            frame_idx,
            fps,
        )
        canvas = compose_canvas(
            frames,
            cam_keys,
            ep,
            df,
            actions,
            states,
            sources,
            frame_idx,
            fps,
            state["rate"],
            state["paused"],
            False,
            state["dim"],
        )
        last_canvas = canvas
        cv2.imshow(window_name, canvas)

        wait_ms = 30 if state["paused"] else 1
        key = cv2.waitKey(wait_ms)
        key_action = key_to_action(
            key, state, current_i, episodes, frame_idx
        )
        if key_action is not None:
            op, target = key_action
            if op == "seek":
                frame_idx = int(np.clip(target, 0, len(df) - 1))
                continue
            return key_action

        if state["paused"]:
            continue

        t0 = time.monotonic()
        frame_idx += 1

        if frame_idx >= len(df):
            return ("ended", current_i)

        delay = 1.0 / max(fps * state["rate"], 1e-6)
        elapsed = time.monotonic() - t0
        if elapsed < delay:
            time.sleep(delay - elapsed)

    if last_canvas is not None:
        cv2.imshow(window_name, last_canvas)
    return ("quit", current_i)


def show_idle(
    *,
    window_name: str,
    cmd_q: queue.Queue,
    state: dict,
    episodes: list[dict],
    current_i: int,
) -> tuple[str, int]:
    canvas = np.full((850, 1600, 3), 18, dtype=np.uint8)
    ep_idx = int(episodes[current_i]["episode_index"])
    put_text(canvas, "STOPPED", (80, 110), scale=1.6, color=(80, 220, 230), thickness=2)
    put_text(canvas, f"episode_{ep_idx:06d}", (80, 175), scale=0.95)
    put_text(
        canvas,
        "r replay | n/b episode | terminal: g / i / dim / rate | q quit",
        (80, 235),
        scale=0.72,
    )

    while not state.get("quit", False):
        action = poll_terminal_commands(
            cmd_q, state, episodes, current_i, 0
        )
        if action is not None:
            return action

        cv2.imshow(window_name, canvas)
        key = cv2.waitKey(30)
        action = key_to_action(
            key, state, current_i, episodes, 0
        )
        if action is not None:
            return action

    return ("quit", current_i)


def warm_episode_labels(episodes: list[dict]) -> None:
    """Best-effort category labels for `ls`; failures stay blank."""
    for ep in episodes:
        try:
            df = load_episode_dataframe(ep)
            ep["category"] = classify_episode(df)
        except Exception:
            ep["category"] = ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="LeRobot dataset root")
    ap.add_argument("--episode-index", type=int, default=0)
    ap.add_argument("--rate", type=float, default=1.0)
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--dim", default="3", help="0..19 or semantic dimension name")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--window-name", default="R1Pro RECAP Episode Visualizer")
    ap.add_argument("--window-scale", type=float, default=1.0)
    ap.add_argument("--cameras", nargs="*", default=None)
    ap.add_argument(
        "--skip-label-scan",
        action="store_true",
        help="Do not pre-read all episodes to classify success/correction in `ls`",
    )
    args = ap.parse_args()

    root = Path(args.root).expanduser().resolve()
    info = load_info(root)

    cam_keys = args.cameras if args.cameras else infer_camera_keys(info)
    if not cam_keys:
        raise RuntimeError(
            "No observation.images.* keys found in meta/info.json. "
            "Use --cameras explicitly if your schema uses other names."
        )

    fps = float(args.fps if args.fps is not None else info.get("fps", 15))
    if fps <= 0:
        fps = 15.0

    dim = parse_dim(str(args.dim))
    if dim is None:
        raise ValueError(
            f"Invalid --dim={args.dim!r}; use 0..19 or a name in {DIM_NAMES}"
        )

    episodes = build_episode_list(root)
    if not episodes:
        raise RuntimeError("No episodes found")

    if not args.skip_label_scan:
        warm_episode_labels(episodes)

    start_i = find_by_episode_index(episodes, args.episode_index)
    if start_i is None:
        log(
            f"[WARN] episode_{args.episode_index:06d} not found; "
            "starting from first episode"
        )
        start_i = 0

    state = {
        "paused": False,
        "stopped": False,
        "quit": False,
        "rate": max(float(args.rate), 1e-6),
        "dim": dim,
    }

    cmd_q: queue.Queue = queue.Queue()
    threading.Thread(
        target=input_thread_fn,
        args=(cmd_q,),
        daemon=True,
    ).start()

    decoder = MediaDecoder(root)

    cv2.namedWindow(args.window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(
        args.window_name,
        int(1600 * args.window_scale),
        int(850 * args.window_scale),
    )

    log("")
    log("[INFO] R1Pro RECAP episode visualizer")
    log(f"[INFO] root     : {root}")
    log(f"[INFO] fps      : {fps}")
    log(f"[INFO] cameras  : {cam_keys}")
    log(f"[INFO] episodes : {len(episodes)}")
    log(f"[INFO] dim      : {state['dim']} {DIM_NAMES[state['dim']]}")
    print_help()

    current_i = start_i

    try:
        while not state["quit"]:
            if state["stopped"]:
                action, target_i = show_idle(
                    window_name=args.window_name,
                    cmd_q=cmd_q,
                    state=state,
                    episodes=episodes,
                    current_i=current_i,
                )
            else:
                action, target_i = play_episode(
                    root=root,
                    window_name=args.window_name,
                    decoder=decoder,
                    cmd_q=cmd_q,
                    state=state,
                    episodes=episodes,
                    current_i=current_i,
                    cam_keys=cam_keys,
                    fps=fps,
                )

            if action == "quit":
                break

            if action in ("goto", "replay"):
                current_i = target_i
                state["stopped"] = False
                state["paused"] = False
                continue

            if action == "stop":
                current_i = target_i
                state["stopped"] = True
                continue

            if action == "ended":
                if current_i + 1 < len(episodes):
                    current_i += 1
                    state["stopped"] = False
                    state["paused"] = False
                elif args.loop:
                    current_i = 0
                    state["stopped"] = False
                    state["paused"] = False
                else:
                    log("[INFO] reached last episode")
                    state["stopped"] = True
                continue
    finally:
        decoder.close()
        cv2.destroyAllWindows()

    log("[DONE] quit")


if __name__ == "__main__":
    main()
