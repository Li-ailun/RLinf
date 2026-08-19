#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RECAP / R1 Pro LeRobot category-aware numeric plotting tool.

针对 finalize_lerobot_dataset.py 生成的 active-control LeRobot 数据集：

1. 自动把 episode 分成三类：
   - success:    纯 POLICY 成功
   - failure:    纯 POLICY 失败
   - correction: 含 intervention 的纠错 episode
                 correction 内仍保留 outcome=success/failure

2. 读取 action_source：
   - 0 = POLICY
   - 1 = VR / intervention
   若数据中没有 action_source，则回退到 intervention_flag。

3. 生成交互网页：
   - Action + State 双层同步曲线（默认）
   - All / Success / Failure / Correction 分类切换
   - Correction 可继续筛选 success / failure
   - dual / action / state / overlay 四种查看模式
   - POLICY 深色，VR 浅色
   - POLICY<->VR 边界保持曲线连续
   - 支持 1/5/10/20 episode 分组比较
   - 支持维度切换、episode 跳转、键盘快捷键

4. 可选生成静态 action 曲线：
   plots/success/...
   plots/failure/...
   plots/correction/...
   POLICY 深色、VR 浅色。

5. 生成 episode_manifest.csv，保存三类数据映射、帧数、POLICY/VR帧数等。

Recommended:
cd /home/lixiang/PROJECT/RLinf
source .venv/bin/activate

python myscripts/lerobots_tools/plot_recap_dataset_by_category.py \
  --root /home/lixiang/PROJECT/RLinf/datasets/lerobot/r1pro_recap_round_001_mixed \
  --out-dir /home/lixiang/PROJECT/RLinf/datasets/analysis/recap_round_001_action_report \
  --interactive-only \
  --interactive-default-group-size 1 \
  --interactive-group-sizes 1,5,10,20 \
  --open-html

Static + interactive:
python myscripts/lerobots_tools/plot_recap_dataset_by_category.py \
  --root /home/lixiang/PROJECT/RLinf/datasets/lerobot/r1pro_recap_round_001_mixed \
  --out-dir /home/lixiang/PROJECT/RLinf/datasets/analysis/recap_round_001_action_report \
  --plot-mode all \
  --interactive-groups \
  --open-html
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_DIMS = None

# R1 Pro 20D:
# right_arm7, right_gripper, left_arm7, left_gripper, torso4
R1PRO_NAMES_20 = [
    "right_arm_0",
    "right_arm_1",
    "right_arm_2",
    "right_arm_3",
    "right_arm_4",
    "right_arm_5",
    "right_arm_6",
    "right_gripper",
    "left_arm_0",
    "left_arm_1",
    "left_arm_2",
    "left_arm_3",
    "left_arm_4",
    "left_arm_5",
    "left_arm_6",
    "left_gripper",
    "torso_0",
    "torso_1",
    "torso_2",
    "torso_3",
]

DEFAULT_POLICY_COLOR = "#17365D"   # 深色 POLICY
DEFAULT_VR_COLOR = "#9DC3E6"       # 浅色 VR
DEFAULT_STATE_COLOR = "#666666"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Plot RECAP R1 Pro LeRobot data by success/failure/correction."
    )
    p.add_argument("--root", required=True, type=Path, help="Finalized LeRobot dataset root")
    p.add_argument("--out-dir", required=True, type=Path, help="Output report directory")

    p.add_argument("--start", type=int, default=0, help="Start episode index, inclusive")
    p.add_argument("--end", type=int, default=None, help="End episode index, exclusive")
    p.add_argument(
        "--episodes",
        default="",
        help="Comma-separated episode indices; overrides start/end.",
    )
    p.add_argument(
        "--categories",
        default="all",
        help="all or comma list: success,failure,correction",
    )

    p.add_argument(
        "--plot-mode",
        choices=["none", "all", "range", "episodes"],
        default="all",
    )
    p.add_argument("--plot-format", default="png")
    p.add_argument("--dpi", type=int, default=140)
    p.add_argument(
        "--expected-dim",
        type=int,
        default=DEFAULT_DIMS,
        help="Expected state/action dim; infer from info.json when omitted.",
    )

    p.add_argument("--interactive-groups", action="store_true")
    p.add_argument("--interactive-group-sizes", default="1,5,10,20")
    p.add_argument("--interactive-default-group-size", type=int, default=1)
    p.add_argument(
        "--interactive-default-category",
        choices=["all", "success", "failure", "correction"],
        default="all",
    )
    p.add_argument(
        "--interactive-default-mode",
        choices=["dual", "action", "state", "overlay"],
        default="dual",
    )
    p.add_argument(
        "--interactive-only",
        action="store_true",
        help="Only generate the interactive category webpage and manifest CSV.",
    )
    p.add_argument("--open-html", action="store_true")

    p.add_argument("--policy-color", default=DEFAULT_POLICY_COLOR)
    p.add_argument("--vr-color", default=DEFAULT_VR_COLOR)
    p.add_argument("--state-color", default=DEFAULT_STATE_COLOR)

    return p.parse_args()


def parse_int_list(s: str) -> list[int]:
    out = []
    for x in s.split(","):
        x = x.strip()
        if x:
            out.append(int(x))
    return out


def parse_formats(s: str) -> list[str]:
    fmts = [x.strip().lower() for x in s.split(",") if x.strip()]
    return fmts or ["png"]


def parse_group_sizes(s: str) -> list[int]:
    sizes = sorted(set(x for x in parse_int_list(s) if x > 0))
    if not sizes:
        sizes = [1, 5, 10, 20]
    if 1 not in sizes:
        sizes.insert(0, 1)
    return sizes


def parse_categories(s: str) -> set[str] | None:
    s = s.strip().lower()
    if not s or s == "all":
        return None
    allowed = {"success", "failure", "correction"}
    out = {x.strip() for x in s.split(",") if x.strip()}
    bad = out - allowed
    if bad:
        raise ValueError(f"Unknown categories: {sorted(bad)}")
    return out


def load_info(root: Path) -> dict:
    p = root / "meta" / "info.json"
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}")
    return json.loads(p.read_text())


def infer_feature_dim(info: dict, key: str) -> int | None:
    feat = info.get("features", {}).get(key, {})
    shape = feat.get("shape")
    if isinstance(shape, list) and shape:
        try:
            return int(shape[0])
        except Exception:
            pass
    names = feat.get("names")
    if isinstance(names, list):
        return len(names)
    return None


def get_feature_names(info: dict, key: str, dim: int) -> str:
    try:
        names = info.get("features", {}).get(key, {}).get("names")
        if names and dim < len(names):
            name = str(names[dim])
            if name and name.lower() not in {"none", "null"}:
                return name
    except Exception:
        pass
    if dim < len(R1PRO_NAMES_20):
        return R1PRO_NAMES_20[dim]
    return f"{key}[{dim}]"


def to_array(series: pd.Series, expected_dim: int) -> np.ndarray:
    values = series.to_list()
    try:
        arr = np.asarray(values, dtype=np.float32)
        if arr.ndim == 1:
            arr = np.stack(values).astype(np.float32)
    except Exception:
        arr = np.stack([np.asarray(v, dtype=np.float32) for v in values]).astype(np.float32)

    if arr.ndim != 2 or arr.shape[-1] != expected_dim:
        raise ValueError(f"bad shape {arr.shape}, expected [T,{expected_dim}]")
    return arr


def scalarize(v):
    """Convert numpy/list scalar-like values into a Python scalar."""
    if isinstance(v, np.ndarray):
        if v.size == 0:
            return None
        return v.reshape(-1)[0].item()
    if isinstance(v, (list, tuple)):
        if not v:
            return None
        return scalarize(v[0])
    if isinstance(v, np.generic):
        return v.item()
    return v


def boolize(v) -> bool:
    x = scalarize(v)
    if isinstance(x, str):
        return x.strip().lower() in {"1", "true", "yes", "y"}
    return bool(x)


def intize(v, default: int = 0) -> int:
    x = scalarize(v)
    if x is None:
        return default
    try:
        return int(x)
    except Exception:
        return default


def collect_episode_groups(root: Path) -> Iterable[tuple[int, list[Path], pd.DataFrame]]:
    """
    Robustly concatenate one episode even if it spans several parquet shards.
    """
    parquets = sorted((root / "data").glob("**/*.parquet"))
    if not parquets:
        raise FileNotFoundError(f"No parquet files found under {root / 'data'}")

    groups: dict[int, list[pd.DataFrame]] = defaultdict(list)
    paths: dict[int, list[Path]] = defaultdict(list)

    fallback_idx = 0
    for p in parquets:
        df = pd.read_parquet(p)
        if "episode_index" in df.columns:
            for ep_idx, g in df.groupby("episode_index", sort=True):
                ep = int(scalarize(ep_idx))
                groups[ep].append(g.copy())
                paths[ep].append(p)
        else:
            groups[fallback_idx].append(df.copy())
            paths[fallback_idx].append(p)
            fallback_idx += 1

    for ep_idx in sorted(groups):
        df = pd.concat(groups[ep_idx], ignore_index=True)
        yield ep_idx, paths[ep_idx], df


def sort_episode_df(df: pd.DataFrame) -> pd.DataFrame:
    if "frame_index" in df.columns:
        return df.sort_values("frame_index").reset_index(drop=True)
    if "timestamp" in df.columns:
        return df.sort_values("timestamp").reset_index(drop=True)
    return df.reset_index(drop=True)


def get_x_axis(df: pd.DataFrame, fps: float) -> tuple[np.ndarray, str]:
    if "timestamp" in df.columns:
        ts = np.asarray([float(scalarize(x)) for x in df["timestamp"].to_list()], dtype=np.float64)
        if len(ts):
            return ts, "logical time (s)"
    return np.arange(len(df), dtype=np.float64) / max(fps, 1e-9), "logical time (s)"


def load_temporal_episode_meta(root: Path) -> dict[int, dict]:
    """
    Primary category source: recap_temporal_stitch_report.json.
    """
    p = root / "meta" / "recap_temporal_stitch_report.json"
    out: dict[int, dict] = {}
    if not p.exists():
        return out
    obj = json.loads(p.read_text())
    for row in obj.get("episodes", []):
        if "episode_index" not in row:
            continue
        idx = int(row["episode_index"])
        out[idx] = {
            "category": str(row.get("category", "")).lower(),
            "outcome": str(row.get("outcome", "")).lower(),
            "episode_path": row.get("episode_path"),
            "source_transitions": int(row.get("source_transitions", 0)),
            "intervention_segments": int(row.get("intervention_segments", 0)),
            "transition_audits": row.get("transition_audits", []),
        }
    return out


def load_episode_success_fallback(root: Path) -> dict[int, bool]:
    p = root / "meta" / "episodes.jsonl"
    out = {}
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "episode_index" not in row:
            continue
        if "is_success" in row:
            out[int(row["episode_index"])] = boolize(row["is_success"])
    return out


def get_action_source(df: pd.DataFrame) -> np.ndarray:
    """
    0 = POLICY
    1 = VR intervention
    """
    if "action_source" in df.columns:
        src = np.asarray([intize(v, 0) for v in df["action_source"].to_list()], dtype=np.int8)
        # Fail clearly if finalized data contains unexpected source labels.
        bad = sorted(set(src.tolist()) - {0, 1})
        if bad:
            raise ValueError(f"Unexpected action_source values: {bad}")
        return src

    if "intervention_flag" in df.columns:
        return np.asarray(
            [1 if boolize(v) else 0 for v in df["intervention_flag"].to_list()],
            dtype=np.int8,
        )

    return np.zeros(len(df), dtype=np.int8)


def classify_episode(
    ep_idx: int,
    df: pd.DataFrame,
    temporal_meta: dict[int, dict],
    success_fallback: dict[int, bool],
) -> tuple[str, str]:
    """
    Three top-level classes:
      success, failure, correction.

    correction retains outcome success/failure.
    """
    meta = temporal_meta.get(ep_idx, {})
    category = str(meta.get("category", "")).lower()
    outcome = str(meta.get("outcome", "")).lower()

    if category in {"success", "failure", "correction"}:
        if category in {"success", "failure"} and not outcome:
            outcome = category
        return category, outcome or "unknown"

    src = get_action_source(df)
    has_intervention = bool(np.any(src == 1))

    if ep_idx in success_fallback:
        outcome = "success" if success_fallback[ep_idx] else "failure"

    if has_intervention:
        return "correction", outcome or "unknown"

    if outcome in {"success", "failure"}:
        return outcome, outcome

    return "failure", "unknown"


def source_counts(src: np.ndarray) -> tuple[int, int]:
    return int(np.sum(src == 0)), int(np.sum(src == 1))


def source_transition_indices(src: np.ndarray) -> list[int]:
    # Index i means transition between i-1 and i.
    return [i for i in range(1, len(src)) if int(src[i]) != int(src[i - 1])]


def source_segments(src: np.ndarray) -> list[tuple[int, int, int]]:
    """
    Return inclusive/exclusive source runs:
      (start, end, source)
    """
    if len(src) == 0:
        return []
    out = []
    start = 0
    cur = int(src[0])
    for i in range(1, len(src)):
        if int(src[i]) != cur:
            out.append((start, i, cur))
            start = i
            cur = int(src[i])
    out.append((start, len(src), cur))
    return out


def draw_source_colored_action_rows(
    x: np.ndarray,
    action: np.ndarray,
    src: np.ndarray,
    names: list[str],
    title: str,
    out_path: Path,
    dpi: int,
    policy_color: str,
    vr_color: str,
) -> None:
    n_dims = action.shape[1]
    fig_h = max(16, n_dims * 1.25)
    fig, axes = plt.subplots(n_dims, 1, figsize=(18, fig_h), sharex=True)
    if n_dims == 1:
        axes = [axes]

    segments = source_segments(src)
    transitions = source_transition_indices(src)

    for dim, ax in enumerate(axes):
        first_policy = True
        first_vr = True

        for start, end, source in segments:
            # Prepend previous point so POLICY<->VR boundary line is continuous.
            plot_start = max(0, start - 1) if start > 0 else start
            xx = x[plot_start:end]
            yy = action[plot_start:end, dim]

            if source == 0:
                label = "POLICY" if first_policy else None
                color = policy_color
                first_policy = False
            else:
                label = "VR" if first_vr else None
                color = vr_color
                first_vr = False

            ax.plot(xx, yy, linewidth=1.4, color=color, label=label)

        for idx in transitions:
            ax.axvline(x[idx], linestyle="--", linewidth=0.75, alpha=0.35)

        ax.set_ylabel(f"{dim}\n{names[dim]}", rotation=0, labelpad=60, fontsize=8, va="center")
        ax.grid(True, linewidth=0.4, alpha=0.45)
        ax.tick_params(axis="y", labelsize=8)

    axes[0].legend(loc="upper right")
    axes[0].set_title(title)
    axes[-1].set_xlabel("logical time (s)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)



def draw_state_rows(
    x: np.ndarray,
    state: np.ndarray,
    src: np.ndarray,
    names: list[str],
    title: str,
    out_path: Path,
    dpi: int,
    state_color: str,
    vr_color: str,
) -> None:
    """Draw continuous robot state, with VR control intervals lightly shaded."""
    n_dims = state.shape[1]
    fig_h = max(16, n_dims * 1.25)
    fig, axes = plt.subplots(n_dims, 1, figsize=(18, fig_h), sharex=True)
    if n_dims == 1:
        axes = [axes]

    transitions = source_transition_indices(src)
    segments = source_segments(src)

    for dim, ax in enumerate(axes):
        ax.plot(x, state[:, dim], linewidth=1.25, color=state_color, label="state")

        # State is a physical observation, not a POLICY/VR action.  We keep the
        # state curve neutral and only shade the intervals controlled by VR.
        for start, end, source in segments:
            if source != 1 or len(x) == 0:
                continue
            x0 = x[start]
            x1 = x[end - 1]
            if end < len(x):
                x1 = x[end]
            ax.axvspan(x0, x1, color=vr_color, alpha=0.10, linewidth=0)

        for idx in transitions:
            ax.axvline(x[idx], linestyle="--", linewidth=0.75, alpha=0.35)

        ax.set_ylabel(
            f"{dim}\n{names[dim]}",
            rotation=0,
            labelpad=60,
            fontsize=8,
            va="center",
        )
        ax.grid(True, linewidth=0.4, alpha=0.45)
        ax.tick_params(axis="y", labelsize=8)

    axes[0].legend(loc="upper right")
    axes[0].set_title(title)
    axes[-1].set_xlabel("logical time (s)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def draw_source_colored_overlay_rows(
    x: np.ndarray,
    state: np.ndarray,
    action: np.ndarray,
    src: np.ndarray,
    state_names: list[str],
    action_names: list[str],
    title: str,
    out_path: Path,
    dpi: int,
    policy_color: str,
    vr_color: str,
    state_color: str,
) -> None:
    n_dims = action.shape[1]
    fig_h = max(16, n_dims * 1.35)
    fig, axes = plt.subplots(n_dims, 1, figsize=(18, fig_h), sharex=True)
    if n_dims == 1:
        axes = [axes]

    segments = source_segments(src)
    transitions = source_transition_indices(src)

    for dim, ax in enumerate(axes):
        ax.plot(x, state[:, dim], linewidth=1.0, color=state_color, alpha=0.75, label="state")

        first_policy = True
        first_vr = True
        for start, end, source in segments:
            plot_start = max(0, start - 1) if start > 0 else start
            xx = x[plot_start:end]
            yy = action[plot_start:end, dim]
            if source == 0:
                label = "POLICY action" if first_policy else None
                color = policy_color
                first_policy = False
            else:
                label = "VR action" if first_vr else None
                color = vr_color
                first_vr = False
            ax.plot(xx, yy, linewidth=1.25, color=color, label=label)

        for idx in transitions:
            ax.axvline(x[idx], linestyle="--", linewidth=0.75, alpha=0.35)

        label = f"{dim}\nS:{state_names[dim]}\nA:{action_names[dim]}"
        ax.set_ylabel(label, rotation=0, labelpad=80, fontsize=7, va="center")
        ax.grid(True, linewidth=0.4, alpha=0.45)

    axes[0].legend(loc="upper right")
    axes[0].set_title(title)
    axes[-1].set_xlabel("logical time (s)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def draw_jump_rows(
    x: np.ndarray,
    action: np.ndarray,
    src: np.ndarray,
    names: list[str],
    title: str,
    out_path: Path,
    dpi: int,
    policy_color: str,
    vr_color: str,
) -> None:
    if len(action) < 2:
        return

    d = np.abs(np.diff(action, axis=0))
    x_mid = (x[:-1] + x[1:]) / 2.0
    n_dims = action.shape[1]
    fig_h = max(16, n_dims * 1.25)
    fig, axes = plt.subplots(n_dims, 1, figsize=(18, fig_h), sharex=True)
    if n_dims == 1:
        axes = [axes]

    edge_src = src[1:]
    transitions = source_transition_indices(src)

    for dim, ax in enumerate(axes):
        # Draw each edge using destination source color.
        for source, color, label in (
            (0, policy_color, "to POLICY"),
            (1, vr_color, "to VR"),
        ):
            mask = edge_src == source
            yy = np.where(mask, d[:, dim], np.nan)
            ax.plot(x_mid, yy, linewidth=1.2, color=color, label=label)

        for idx in transitions:
            ax.axvline(x[idx], linestyle="--", linewidth=0.75, alpha=0.35)

        ax.set_ylabel(f"{dim}\n{names[dim]}", rotation=0, labelpad=60, fontsize=8, va="center")
        ax.grid(True, linewidth=0.4, alpha=0.45)

    axes[0].legend(loc="upper right")
    axes[0].set_title(title)
    axes[-1].set_xlabel("logical time (s)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def draw_episode_plots(
    ep_idx: int,
    df: pd.DataFrame,
    info: dict,
    plots_dir: Path,
    fps: float,
    expected_dim: int,
    dpi: int,
    formats: list[str],
    category: str,
    outcome: str,
    policy_color: str,
    vr_color: str,
    state_color: str,
) -> list[Path]:
    df = sort_episode_df(df)
    for c in ["observation.state", "action"]:
        if c not in df.columns:
            raise ValueError(f"episode_{ep_idx:06d} missing column: {c}")

    state = to_array(df["observation.state"], expected_dim)
    action = to_array(df["action"], expected_dim)
    src = get_action_source(df)
    x, _ = get_x_axis(df, fps)

    state_names = [get_feature_names(info, "observation.state", i) for i in range(expected_dim)]
    action_names = [get_feature_names(info, "action", i) for i in range(expected_dim)]

    ep_dir = plots_dir / category / f"episode_{ep_idx:06d}"
    ep_dir.mkdir(parents=True, exist_ok=True)

    p_count, v_count = source_counts(src)
    title_suffix = (
        f"category={category}, outcome={outcome}, "
        f"frames={len(df)}, policy={p_count}, vr={v_count}"
    )

    outputs = []
    for fmt in formats:
        action_rows = ep_dir / f"episode_{ep_idx:06d}_action_sources.{fmt}"
        state_rows = ep_dir / f"episode_{ep_idx:06d}_state_rows.{fmt}"
        overlay_rows = ep_dir / f"episode_{ep_idx:06d}_state_action_overlay.{fmt}"
        jump_rows = ep_dir / f"episode_{ep_idx:06d}_action_jump.{fmt}"

        draw_source_colored_action_rows(
            x, action, src, action_names,
            f"episode_{ep_idx:06d} action — {title_suffix}",
            action_rows, dpi, policy_color, vr_color,
        )
        draw_state_rows(
            x, state, src, state_names,
            f"episode_{ep_idx:06d} state — {title_suffix}",
            state_rows, dpi, state_color, vr_color,
        )
        draw_source_colored_overlay_rows(
            x, state, action, src, state_names, action_names,
            f"episode_{ep_idx:06d} state/action — {title_suffix}",
            overlay_rows, dpi, policy_color, vr_color, state_color,
        )
        draw_jump_rows(
            x, action, src, action_names,
            f"episode_{ep_idx:06d} |Δaction| — {title_suffix}",
            jump_rows, dpi, policy_color, vr_color,
        )
        outputs.extend([action_rows, state_rows, overlay_rows, jump_rows])

    return outputs


def _round_float_list(arr: np.ndarray, ndigits: int = 6) -> list[float]:
    return np.round(np.asarray(arr, dtype=np.float64), ndigits).tolist()


def build_interactive_episode_payload(
    ep_idx: int,
    df: pd.DataFrame,
    fps: float,
    expected_dim: int,
    category: str,
    outcome: str,
    meta: dict,
) -> dict:
    df = sort_episode_df(df)
    state = to_array(df["observation.state"], expected_dim)
    action = to_array(df["action"], expected_dim)
    src = get_action_source(df)
    x, x_label = get_x_axis(df, fps)

    p_count, v_count = source_counts(src)
    transitions = source_transition_indices(src)

    return {
        "episode_index": int(ep_idx),
        "category": category,
        "outcome": outcome,
        "frames": int(len(df)),
        "policy_frames": p_count,
        "vr_frames": v_count,
        "transition_count": int(len(transitions)),
        "source_segments": int(len(source_segments(src))),
        "episode_path": meta.get("episode_path"),
        "x": _round_float_list(x),
        "x_label": x_label,
        "source": src.astype(int).tolist(),
        "state": [_round_float_list(state[:, i]) for i in range(expected_dim)],
        "action": [_round_float_list(action[:, i]) for i in range(expected_dim)],
    }


def write_interactive_category_html(
    out_dir: Path,
    episode_dfs: dict[int, pd.DataFrame],
    episode_meta: dict[int, dict],
    categories: dict[int, tuple[str, str]],
    info: dict,
    fps: float,
    expected_dim: int,
    group_sizes: list[int],
    default_group_size: int,
    default_category: str,
    default_mode: str,
    policy_color: str,
    vr_color: str,
    state_color: str,
) -> Path:
    html = out_dir / "plots" / "interactive_recap_categories.html"
    html.parent.mkdir(parents=True, exist_ok=True)

    eps = sorted(episode_dfs)
    payload = []
    for ep_idx in eps:
        category, outcome = categories[ep_idx]
        payload.append(
            build_interactive_episode_payload(
                ep_idx,
                episode_dfs[ep_idx],
                fps,
                expected_dim,
                category,
                outcome,
                episode_meta.get(ep_idx, {}),
            )
        )

    state_names = [get_feature_names(info, "observation.state", i) for i in range(expected_dim)]
    action_names = [get_feature_names(info, "action", i) for i in range(expected_dim)]

    if default_group_size not in group_sizes:
        default_group_size = group_sizes[0]

    data_json = json.dumps(payload, ensure_ascii=False)
    state_names_json = json.dumps(state_names, ensure_ascii=False)
    action_names_json = json.dumps(action_names, ensure_ascii=False)
    group_sizes_json = json.dumps(group_sizes)

    # Avoid f-string parsing issues in the large JS/CSS block.
    head = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>RECAP R1 Pro — Action + State · Success / Failure / Correction</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
:root {{
  --policy:{policy_color};
  --vr:{vr_color};
  --state:{state_color};
  --bg:#f4f6f8;
  --card:#ffffff;
  --border:#d8dee6;
  --text:#18212b;
  --muted:#687583;
}}
*{{box-sizing:border-box}}
body{{font-family:Arial,"Microsoft YaHei",sans-serif;margin:0;background:var(--bg);color:var(--text)}}
.page{{max-width:1700px;margin:0 auto;padding:18px}}
h1{{margin:0 0 6px 0;font-size:26px}}
.subtitle{{color:var(--muted);margin-bottom:14px;line-height:1.5}}
.summary{{display:grid;grid-template-columns:repeat(4,minmax(150px,1fr));gap:10px;margin:12px 0}}
.card{{background:var(--card);border:1px solid var(--border);border-radius:9px;padding:12px}}
.card .n{{font-size:26px;font-weight:700}}
.card .k{{font-size:13px;color:var(--muted);margin-top:3px}}
.toolbar{{position:sticky;top:0;background:rgba(255,255,255,.97);border:1px solid var(--border);border-radius:9px;padding:10px;z-index:20;box-shadow:0 2px 8px rgba(0,0,0,.04)}}
.row{{display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin:5px 0}}
button,select{{border:1px solid #b9c2cc;background:#fff;border-radius:6px;padding:6px 9px;cursor:pointer}}
button.active{{background:#25364a;color:#fff;border-color:#25364a}}
button.cat-success.active{{background:#365f49;border-color:#365f49}}
button.cat-failure.active{{background:#7a3d3d;border-color:#7a3d3d}}
button.cat-correction.active{{background:#6b568c;border-color:#6b568c}}
.badge{{display:inline-block;border-radius:999px;padding:3px 8px;font-size:12px;background:#eef1f4;margin-right:4px}}
.legend-chip{{display:inline-flex;align-items:center;gap:5px;margin-right:12px;font-size:13px}}
.swatch{{width:24px;height:4px;border-radius:2px;display:inline-block}}
#plot{{width:100%;height:760px;background:#fff;border:1px solid var(--border);border-radius:9px;margin-top:10px}}
.hint{{font-size:13px;color:var(--muted);line-height:1.45}}
#episodeTable{{width:100%;border-collapse:collapse;font-size:13px;margin-top:12px;background:#fff}}
#episodeTable th,#episodeTable td{{border-bottom:1px solid #e5e9ee;padding:7px;text-align:left}}
#episodeTable tr:hover{{background:#f6f8fa}}
.ep-link{{cursor:pointer;text-decoration:underline}}
@media(max-width:900px){{.summary{{grid-template-columns:repeat(2,1fr)}}}}
</style>
</head>
<body>
<div class="page">
<h1>RECAP R1 Pro — Action + State Curves</h1>
<div class="subtitle">
三类数据：<b>Success</b>、<b>Failure</b>、<b>Correction</b>。
Correction 内继续保留最终 outcome=success/failure。
默认上下两层同步显示：上层 Action，下层机器人实际 State。POLICY Action 为深色，VR intervention Action 为浅色；State 为灰色物理观测。控制权切换等待已从 logical 15 Hz 轨迹中压缩掉。
</div>
<div class="summary" id="summary"></div>

<div class="toolbar">
  <div class="row">
    <b>Category:</b>
    <button id="cat-all" onclick="setCategory('all')">All</button>
    <button id="cat-success" class="cat-success" onclick="setCategory('success')">Success</button>
    <button id="cat-failure" class="cat-failure" onclick="setCategory('failure')">Failure</button>
    <button id="cat-correction" class="cat-correction" onclick="setCategory('correction')">Correction</button>

    <span id="correctionOutcomeWrap">
      <b>Correction outcome:</b>
      <select id="correctionOutcome" onchange="setCorrectionOutcome(this.value)">
        <option value="all">all</option>
        <option value="success">success</option>
        <option value="failure">failure</option>
      </select>
    </span>
  </div>

  <div class="row">
    <b>Group:</b><span id="groupButtons"></span>
    <button onclick="prevGroup()">Prev</button>
    <button onclick="nextGroup()">Next</button>

    <b>Episode:</b>
    <select id="episodeSelect" onchange="jumpEpisode(parseInt(this.value))"></select>

    <b>Dimension:</b>
    <select id="dimSelect" onchange="setDim(parseInt(this.value))"></select>

    <b>Mode:</b>
    <select id="modeSelect" onchange="setMode(this.value)">
      <option value="dual">action + state (stacked)</option>
      <option value="action">action only</option>
      <option value="state">state only</option>
      <option value="overlay">state + action overlay</option>
    </select>
  </div>

  <div class="row">
    <span class="legend-chip"><span class="swatch" style="background:var(--policy)"></span>POLICY</span>
    <span class="legend-chip"><span class="swatch" style="background:var(--vr)"></span>VR intervention</span>
    <span class="legend-chip"><span class="swatch" style="background:var(--state)"></span>state</span>
    <span id="status" class="hint"></span>
  </div>

  <div class="hint">
    Keyboard: 1/5/0/2 = group 1/5/10/20; ←/→ = prev/next group;
    ↑/↓ = dimension; d=dual, a=action, o=overlay, s=state;
    c=correction, u=success, f=failure.
  </div>
</div>

<div id="plot"></div>

<div class="card" style="margin-top:12px">
  <h3 style="margin-top:0">Episodes in current category</h3>
  <table id="episodeTable">
    <thead>
      <tr>
        <th>episode</th><th>category</th><th>outcome</th><th>frames</th>
        <th>POLICY</th><th>VR</th><th>transitions</th>
      </tr>
    </thead>
    <tbody id="episodeTableBody"></tbody>
  </table>
</div>
</div>

<script>
const EPISODES = {data_json};
const STATE_NAMES = {state_names_json};
const ACTION_NAMES = {action_names_json};
const GROUP_SIZES = {group_sizes_json};
const POLICY_COLOR = {json.dumps(policy_color)};
const VR_COLOR = {json.dumps(vr_color)};
const STATE_COLOR = {json.dumps(state_color)};

let category = {json.dumps(default_category)};
let correctionOutcome = 'all';
let groupSize = {int(default_group_size)};
let groupStart = 0;
let dim = 0;
let mode = {json.dumps(default_mode)};

function categoryEpisodes() {{
  return EPISODES.filter(ep => {{
    if (category !== 'all' && ep.category !== category) return false;
    if (category === 'correction' && correctionOutcome !== 'all' && ep.outcome !== correctionOutcome) return false;
    return true;
  }});
}}

function initControls() {{
  const dimSelect = document.getElementById('dimSelect');
  for (let i=0;i<STATE_NAMES.length;i++) {{
    const opt=document.createElement('option');
    opt.value=String(i);
    opt.textContent=`${{i}}: ${{ACTION_NAMES[i]}}`;
    dimSelect.appendChild(opt);
  }}

  const groupButtons=document.getElementById('groupButtons');
  GROUP_SIZES.forEach(gs => {{
    const b=document.createElement('button');
    b.textContent=String(gs);
    b.dataset.gs=String(gs);
    b.onclick=()=>setGroupSize(gs);
    groupButtons.appendChild(b);
  }});

  document.getElementById('modeSelect').value=mode;
}}

function updateCategoryButtons() {{
  ['all','success','failure','correction'].forEach(c => {{
    const el=document.getElementById('cat-'+c);
    if (el) el.classList.toggle('active', category===c);
  }});
  document.getElementById('correctionOutcomeWrap').style.display =
    category==='correction' ? 'inline' : 'none';
}}

function updateGroupButtons() {{
  document.querySelectorAll('#groupButtons button').forEach(b => {{
    b.classList.toggle('active', parseInt(b.dataset.gs)===groupSize);
  }});
}}

function updateSummary() {{
  const counts = {{success:0,failure:0,correction:0}};
  const frames = {{success:0,failure:0,correction:0}};
  EPISODES.forEach(ep => {{
    if (counts.hasOwnProperty(ep.category)) {{
      counts[ep.category]++;
      frames[ep.category]+=ep.frames;
    }}
  }});
  document.getElementById('summary').innerHTML = `
    <div class="card"><div class="n">${{EPISODES.length}}</div><div class="k">Total episodes</div></div>
    <div class="card"><div class="n">${{counts.success}}</div><div class="k">Success · ${{frames.success}} frames</div></div>
    <div class="card"><div class="n">${{counts.failure}}</div><div class="k">Failure · ${{frames.failure}} frames</div></div>
    <div class="card"><div class="n">${{counts.correction}}</div><div class="k">Correction · ${{frames.correction}} frames</div></div>
  `;
}}

function clampStart() {{
  const arr=categoryEpisodes();
  if (arr.length===0) {{groupStart=0;return;}}
  const maxStart=Math.max(0,arr.length-groupSize);
  groupStart=Math.max(0,Math.min(groupStart,maxStart));
}}

function currentGroup() {{
  const arr=categoryEpisodes();
  clampStart();
  return arr.slice(groupStart,groupStart+groupSize);
}}

function setCategory(c) {{
  category=c;
  groupStart=0;
  updateCategoryButtons();
  rebuildEpisodeSelect();
  rebuildEpisodeTable();
  render();
}}

function setCorrectionOutcome(v) {{
  correctionOutcome=v;
  groupStart=0;
  rebuildEpisodeSelect();
  rebuildEpisodeTable();
  render();
}}

function setGroupSize(gs) {{
  groupSize=gs;
  groupStart=0;
  updateGroupButtons();
  render();
}}

function setDim(d) {{
  dim=Math.max(0,Math.min(ACTION_NAMES.length-1,d));
  document.getElementById('dimSelect').value=String(dim);
  render();
}}

function setMode(m) {{
  mode=m;
  document.getElementById('modeSelect').value=mode;
  render();
}}

function nextGroup() {{
  const arr=categoryEpisodes();
  if (!arr.length) return;
  groupStart += groupSize;
  if (groupStart>=arr.length) groupStart=0;
  render();
}}

function prevGroup() {{
  const arr=categoryEpisodes();
  if (!arr.length) return;
  groupStart -= groupSize;
  if (groupStart<0) groupStart=Math.max(0,Math.floor((arr.length-1)/groupSize)*groupSize);
  render();
}}

function jumpEpisode(epIdx) {{
  const arr=categoryEpisodes();
  const pos=arr.findIndex(ep=>ep.episode_index===epIdx);
  if (pos<0) return;
  groupSize=1;
  groupStart=pos;
  updateGroupButtons();
  render();
}}

function rebuildEpisodeSelect() {{
  const sel=document.getElementById('episodeSelect');
  sel.innerHTML='';
  categoryEpisodes().forEach(ep => {{
    const opt=document.createElement('option');
    opt.value=String(ep.episode_index);
    opt.textContent=`ep ${{ep.episode_index}} · ${{ep.category}}/${{ep.outcome}}`;
    sel.appendChild(opt);
  }});
}}

function rebuildEpisodeTable() {{
  const tbody=document.getElementById('episodeTableBody');
  tbody.innerHTML='';
  categoryEpisodes().forEach(ep => {{
    const tr=document.createElement('tr');
    tr.innerHTML=`
      <td><span class="ep-link" onclick="jumpEpisode(${{ep.episode_index}})">${{ep.episode_index}}</span></td>
      <td>${{ep.category}}</td>
      <td>${{ep.outcome}}</td>
      <td>${{ep.frames}}</td>
      <td>${{ep.policy_frames}}</td>
      <td>${{ep.vr_frames}}</td>
      <td>${{ep.transition_count}}</td>
    `;
    tbody.appendChild(tr);
  }});
}}

function makeStateTrace(ep, axisSuffix='') {{
  const xa = axisSuffix ? 'x'+axisSuffix : 'x';
  const ya = axisSuffix ? 'y'+axisSuffix : 'y';
  return {{
    x:ep.x,
    y:ep.state[dim],
    mode:'lines',
    type:'scatter',
    name:`ep${{ep.episode_index}} state`,
    xaxis:xa,
    yaxis:ya,
    line:{{width:1.6,color:STATE_COLOR}},
    opacity:0.88,
    customdata:ep.x.map((xv,i)=>[
      ep.episode_index,i,ep.category,ep.outcome,'state',ep.source[i]===1?'VR':'POLICY'
    ]),
    hovertemplate:
      'episode=%{{customdata[0]}}<br>'+
      'frame=%{{customdata[1]}}<br>'+
      'category=%{{customdata[2]}}/%{{customdata[3]}}<br>'+
      'control_source=%{{customdata[5]}}<br>'+
      'dim='+dim+'<br>'+
      'time=%{{x:.4f}}s<br>'+
      'state=%{{y:.6f}}<extra></extra>'
  }};
}}

function makeActionSegmentTraces(ep, axisSuffix='') {{
  const traces=[];
  if (!ep.x.length) return traces;

  const xa = axisSuffix ? 'x'+axisSuffix : 'x';
  const ya = axisSuffix ? 'y'+axisSuffix : 'y';

  let start=0;
  let cur=ep.source[0];

  function appendSegment(s,e,source,segNo) {{
    let ps=s>0 ? s-1 : s;
    const color=source===1 ? VR_COLOR : POLICY_COLOR;
    const sourceName=source===1 ? 'VR' : 'POLICY';
    const xs=ep.x.slice(ps,e);
    const ys=ep.action[dim].slice(ps,e);
    const custom=xs.map((_,localIdx)=>{{
      const globalIdx=ps+localIdx;
      return [ep.episode_index,globalIdx,ep.category,ep.outcome,sourceName,segNo];
    }});
    traces.push({{
      x:xs,
      y:ys,
      mode:'lines',
      type:'scatter',
      name:`ep${{ep.episode_index}} ${{sourceName}}`,
      legendgroup:`ep${{ep.episode_index}}-${{sourceName}}`,
      showlegend:true,
      xaxis:xa,
      yaxis:ya,
      line:{{width:2.0,color:color}},
      customdata:custom,
      hovertemplate:
        'episode=%{{customdata[0]}}<br>'+
        'frame=%{{customdata[1]}}<br>'+
        'category=%{{customdata[2]}}/%{{customdata[3]}}<br>'+
        'source=%{{customdata[4]}}<br>'+
        'source_segment=%{{customdata[5]}}<br>'+
        'dim='+dim+'<br>'+
        'time=%{{x:.4f}}s<br>'+
        'action=%{{y:.6f}}<extra></extra>'
    }});
  }}

  let segNo=0;
  for (let i=1;i<ep.source.length;i++) {{
    if (ep.source[i]!==cur) {{
      appendSegment(start,i,cur,segNo++);
      start=i;
      cur=ep.source[i];
    }}
  }}
  appendSegment(start,ep.source.length,cur,segNo);
  return traces;
}}

function makeSourceShapes(group) {{
  const shapes=[];
  group.forEach(ep=>{{
    if(!ep.x.length) return;

    for(let i=1;i<ep.source.length;i++){{
      if(ep.source[i]!==ep.source[i-1]){{
        shapes.push({{
          type:'line',
          x0:ep.x[i], x1:ep.x[i],
          y0:0, y1:1,
          xref:'x',
          yref:'paper',
          line:{{color:'#7f8b96',width:1,dash:'dot'}},
          opacity:0.6
        }});
      }}
    }}

    let start=0;
    let cur=ep.source[0];
    function addSegment(s,e,source){{
      if(source!==1) return;
      const x0=ep.x[s];
      const x1=ep.x[Math.max(s,e-1)];
      shapes.push({{
        type:'rect',
        x0:x0, x1:x1,
        y0:0, y1:1,
        xref:'x',
        yref:'paper',
        fillcolor:VR_COLOR,
        opacity:0.07,
        line:{{width:0}},
        layer:'below'
      }});
    }}
    for(let i=1;i<ep.source.length;i++){{
      if(ep.source[i]!==cur){{
        addSegment(start,i,cur);
        start=i;
        cur=ep.source[i];
      }}
    }}
    addSegment(start,ep.source.length,cur);
  }});
  return shapes;
}}

function render() {{
  const group=currentGroup();
  const traces=[];
  const dualMode = mode==='dual';

  if (dualMode) {{
    group.forEach(ep => {{
      traces.push(...makeActionSegmentTraces(ep,''));
      traces.push(makeStateTrace(ep,'2'));
    }});
  }} else if (mode==='action') {{
    group.forEach(ep => traces.push(...makeActionSegmentTraces(ep,'')));
  }} else if (mode==='state') {{
    group.forEach(ep => traces.push(makeStateTrace(ep,'')));
  }} else if (mode==='overlay') {{
    group.forEach(ep => {{
      traces.push(makeStateTrace(ep,''));
      traces.push(...makeActionSegmentTraces(ep,''));
    }});
  }}

  const epNames=group.map(ep=>`ep${{ep.episode_index}}(${{ep.category}}/${{ep.outcome}})`).join(', ');
  document.getElementById('status').textContent =
    `category=${{category}}, correctionOutcome=${{correctionOutcome}}, `+
    `groupSize=${{groupSize}}, start=${{groupStart}}, dim=${{dim}}, mode=${{mode}}, episodes=${{epNames}}`;

  if (group.length===1) {{
    document.getElementById('episodeSelect').value=String(group[0].episode_index);
  }}

  let layout;
  if (dualMode) {{
    layout={{
      title:`Dim ${{dim}} · ${{ACTION_NAMES[dim]}} · ${{epNames}}`,
      hovermode:'closest',
      xaxis:{{title:'',zeroline:false,domain:[0,1],anchor:'y'}},
      yaxis:{{title:'action',zeroline:false,domain:[0.56,1.0]}},
      xaxis2:{{title:'logical time (s)',zeroline:false,domain:[0,1],anchor:'y2',matches:'x'}},
      yaxis2:{{title:'state',zeroline:false,domain:[0.0,0.44]}},
      annotations:[
        {{
          text:'ACTION · POLICY深色 / VR浅色',
          xref:'paper',yref:'paper',x:0,y:1.035,
          showarrow:false,xanchor:'left',
          font:{{size:13,color:'#44515e'}}
        }},
        {{
          text:'STATE · 机器人实际状态',
          xref:'paper',yref:'paper',x:0,y:0.475,
          showarrow:false,xanchor:'left',
          font:{{size:13,color:'#44515e'}}
        }}
      ],
      shapes:makeSourceShapes(group),
      legend:{{orientation:'h'}},
      margin:{{l:75,r:30,t:105,b:80}},
      paper_bgcolor:'#fff',
      plot_bgcolor:'#fff'
    }};
  }} else {{
    const yTitle = mode==='state' ? 'state' : (mode==='overlay' ? 'value' : 'action');
    layout={{
      title:`Dim ${{dim}} · ${{ACTION_NAMES[dim]}} · ${{epNames}}`,
      hovermode:'closest',
      xaxis:{{title:'logical time (s)',zeroline:false}},
      yaxis:{{title:yTitle,zeroline:false}},
      shapes:makeSourceShapes(group),
      legend:{{orientation:'h'}},
      margin:{{l:75,r:30,t:85,b:80}},
      paper_bgcolor:'#fff',
      plot_bgcolor:'#fff'
    }};
  }}

  Plotly.react('plot',traces,layout,{{
    responsive:true,
    scrollZoom:true,
    displaylogo:false
  }});
}}

document.addEventListener('keydown',(e)=>{{
  if(e.target && ['INPUT','SELECT','TEXTAREA'].includes(e.target.tagName)) return;
  if(e.key==='1') setGroupSize(1);
  else if(e.key==='5') setGroupSize(5);
  else if(e.key==='0') setGroupSize(10);
  else if(e.key==='2') setGroupSize(20);
  else if(e.key==='ArrowRight') nextGroup();
  else if(e.key==='ArrowLeft') prevGroup();
  else if(e.key==='ArrowDown') setDim(dim+1);
  else if(e.key==='ArrowUp') setDim(dim-1);
  else if(e.key.toLowerCase()==='d') setMode('dual');
  else if(e.key.toLowerCase()==='a') setMode('action');
  else if(e.key.toLowerCase()==='o') setMode('overlay');
  else if(e.key.toLowerCase()==='s') setMode('state');
  else if(e.key.toLowerCase()==='c') setCategory('correction');
  else if(e.key.toLowerCase()==='u') setCategory('success');
  else if(e.key.toLowerCase()==='f') setCategory('failure');
}});

initControls();
updateSummary();
updateCategoryButtons();
updateGroupButtons();
rebuildEpisodeSelect();
rebuildEpisodeTable();
render();
</script>
</body>
</html>
"""
    html.write_text(head, encoding="utf-8")
    return html


def write_static_index(
    out_dir: Path,
    episode_rows: list[dict],
    formats: list[str],
) -> Path:
    html = out_dir / "plots" / "index.html"
    html.parent.mkdir(parents=True, exist_ok=True)
    fmt = formats[0]

    rows_by_cat: dict[str, list[dict]] = defaultdict(list)
    for row in episode_rows:
        rows_by_cat[row["category"]].append(row)

    lines = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<title>RECAP categorized plots</title>",
        "<style>body{font-family:Arial,sans-serif;margin:18px;background:#fafafa}"
        "section{background:#fff;padding:12px;margin:12px 0;border:1px solid #ddd}"
        "img{width:1200px;max-width:100%;border:1px solid #ddd}</style>",
        "</head><body>",
        "<h1>RECAP categorized plots</h1>",
    ]

    for cat in ("success", "failure", "correction"):
        rows = rows_by_cat.get(cat, [])
        lines.append(f"<section><h2>{cat} ({len(rows)})</h2>")
        for row in rows:
            ep = int(row["episode_index"])
            outcome = row["outcome"]
            ep_name = f"episode_{ep:06d}"
            lines.append(f"<h3>{ep_name} · outcome={outcome}</h3>")
            for suffix in ("action_sources", "state_rows", "state_action_overlay", "action_jump"):
                rel = f"{cat}/{ep_name}/{ep_name}_{suffix}.{fmt}"
                lines.append(f"<p><a href='{rel}'>{suffix}</a></p>")
                lines.append(f"<img src='{rel}'>")
        lines.append("</section>")

    lines.append("</body></html>")
    html.write_text("\n".join(lines), encoding="utf-8")
    return html


def write_manifest_csv(out_dir: Path, rows: list[dict]) -> Path:
    p = out_dir / "episode_manifest.csv"
    fieldnames = [
        "episode_index",
        "category",
        "outcome",
        "frames",
        "policy_frames",
        "vr_frames",
        "source_transitions",
        "source_segments",
        "episode_path",
        "parquets",
        "plot_dir",
    ]
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fieldnames})
    return p


def xdg_open(path: Path) -> None:
    try:
        subprocess.Popen(
            ["xdg-open", str(path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception as exc:
        print(f"[WARN] failed to open {path}: {exc}")


def main() -> None:
    args = parse_args()

    root = args.root.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    plots_dir = out_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    formats = parse_formats(args.plot_format)
    group_sizes = parse_group_sizes(args.interactive_group_sizes)
    episode_filter = set(parse_int_list(args.episodes)) if args.episodes.strip() else None
    category_filter = parse_categories(args.categories)

    info = load_info(root)
    fps = float(info.get("fps", 15))

    if args.expected_dim is None:
        state_dim = infer_feature_dim(info, "observation.state")
        action_dim = infer_feature_dim(info, "action")
        if state_dim is None or action_dim is None:
            raise ValueError("Cannot infer expected_dim from info.json; pass --expected-dim.")
        if state_dim != action_dim:
            raise ValueError(
                f"state/action dim mismatch: state={state_dim}, action={action_dim}"
            )
        args.expected_dim = state_dim

    temporal_meta = load_temporal_episode_meta(root)
    success_fallback = load_episode_success_fallback(root)

    print(f"[INFO] root: {root}")
    print(f"[INFO] expected_dim: {args.expected_dim}")
    print(f"[INFO] fps: {fps}")
    print(f"[INFO] total_episodes(info): {info.get('total_episodes')}")
    print(f"[INFO] total_frames(info): {info.get('total_frames')}")

    episode_dfs: dict[int, pd.DataFrame] = {}
    episode_paths: dict[int, list[Path]] = {}
    categories: dict[int, tuple[str, str]] = {}

    for ep_idx, parquet_paths, df in collect_episode_groups(root):
        if episode_filter is not None:
            if ep_idx not in episode_filter:
                continue
        else:
            if ep_idx < args.start:
                continue
            if args.end is not None and ep_idx >= args.end:
                continue
            if args.plot_mode == "episodes" and episode_filter is None:
                continue

        df = sort_episode_df(df)
        category, outcome = classify_episode(
            ep_idx, df, temporal_meta, success_fallback
        )

        if category_filter is not None and category not in category_filter:
            continue

        episode_dfs[ep_idx] = df
        episode_paths[ep_idx] = parquet_paths
        categories[ep_idx] = (category, outcome)

    plotted_eps = sorted(episode_dfs)

    manifest_rows = []
    for ep_idx in plotted_eps:
        df = episode_dfs[ep_idx]
        category, outcome = categories[ep_idx]
        src = get_action_source(df)
        p_count, v_count = source_counts(src)
        meta = temporal_meta.get(ep_idx, {})
        transitions = len(source_transition_indices(src))
        segs = len(source_segments(src))

        manifest_rows.append({
            "episode_index": ep_idx,
            "category": category,
            "outcome": outcome,
            "frames": len(df),
            "policy_frames": p_count,
            "vr_frames": v_count,
            "source_transitions": transitions,
            "source_segments": segs,
            "episode_path": meta.get("episode_path", ""),
            "parquets": ";".join(str(x) for x in episode_paths[ep_idx]),
            "plot_dir": str(plots_dir / category / f"episode_{ep_idx:06d}"),
        })

    # Console category summary.
    print("\n[DATASET CLASSIFICATION]")
    for cat in ("success", "failure", "correction"):
        rows = [r for r in manifest_rows if r["category"] == cat]
        print(
            f"  {cat:10s}: episodes={len(rows):2d}, "
            f"frames={sum(int(r['frames']) for r in rows):5d}, "
            f"policy={sum(int(r['policy_frames']) for r in rows):5d}, "
            f"vr={sum(int(r['vr_frames']) for r in rows):5d}"
        )

    correction_success = sum(
        1 for r in manifest_rows
        if r["category"] == "correction" and r["outcome"] == "success"
    )
    correction_failure = sum(
        1 for r in manifest_rows
        if r["category"] == "correction" and r["outcome"] == "failure"
    )
    print(
        f"  correction outcome: success={correction_success}, "
        f"failure={correction_failure}"
    )

    static_html = None
    if plotted_eps and not args.interactive_only and args.plot_mode != "none":
        print(f"\n[STATIC] plotting {len(plotted_eps)} episodes...")
        for ep_idx in plotted_eps:
            category, outcome = categories[ep_idx]
            print(f"[PLOT] {category}/{outcome}/episode_{ep_idx:06d}")
            draw_episode_plots(
                ep_idx,
                episode_dfs[ep_idx],
                info,
                plots_dir,
                fps,
                args.expected_dim,
                args.dpi,
                formats,
                category,
                outcome,
                args.policy_color,
                args.vr_color,
                args.state_color,
            )
        static_html = write_static_index(out_dir, manifest_rows, formats)

    interactive_html = None
    if plotted_eps and (
        args.interactive_groups
        or args.interactive_only
        or args.plot_mode != "none"
    ):
        interactive_html = write_interactive_category_html(
            out_dir,
            episode_dfs,
            temporal_meta,
            categories,
            info,
            fps,
            args.expected_dim,
            group_sizes,
            args.interactive_default_group_size,
            args.interactive_default_category,
            args.interactive_default_mode,
            args.policy_color,
            args.vr_color,
            args.state_color,
        )

    manifest_csv = write_manifest_csv(out_dir, manifest_rows)

    print("\n[DONE]")
    print("episode_manifest:", manifest_csv)
    if static_html:
        print("static_html:", static_html)
    if interactive_html:
        print("interactive_html:", interactive_html)
    print("episodes:", len(plotted_eps))

    if args.open_html:
        if interactive_html:
            xdg_open(interactive_html)
        elif static_html:
            xdg_open(static_html)


if __name__ == "__main__":
    main()
