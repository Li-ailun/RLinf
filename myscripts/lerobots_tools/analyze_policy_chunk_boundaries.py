#!/usr/bin/env python3
"""
Compare POLICY action jumps at action-chunk boundaries versus inside chunks.

Designed for the R1 Pro RECAP raw accepted-episode layout, e.g.:
  accepted/
    success/episode000/frames.jsonl
    failure/episode000/frames.jsonl
    correction/success/episode000/frames.jsonl
    correction/failure/episode000/frames.jsonl

Key rule:
- Only consecutive logical POLICY ticks are compared.
- POLICY<->intervention transitions and waiting gaps are excluded automatically.
- chunk boundary := next action_chunk_index == 0 and previous index != 0
- chunk internal := next action_chunk_index == previous + 1
- Anything else is reported as "other" and excluded from the main comparison.

The script prints:
1) dataset-level interval counts;
2) right-arm per-joint internal vs boundary |delta action| statistics;
3) aggregate right-arm statistics;
4) largest boundary and internal jumps;
5) CSV files for later plotting / paper tables.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np


NAMES_20 = (
    [f"right_arm_j{i}" for i in range(7)]
    + ["right_gripper"]
    + [f"left_arm_j{i}" for i in range(7)]
    + ["left_gripper"]
    + [f"torso_j{i}" for i in range(4)]
)
RIGHT_ARM_DIMS = list(range(0, 7))
ALL_RAD_DIMS = list(range(0, 7)) + list(range(8, 15)) + list(range(16, 20))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--accepted-root",
        type=Path,
        default=Path(
            "/home/lixiang/PROJECT/RLinf/datasets/r1pro_recap/"
            "round_001/accepted"
        ),
        help="RAW accepted root",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path(
            "/home/lixiang/PROJECT/RLinf/datasets/analysis/"
            "recap_round_001_chunk_boundary_stats"
        ),
    )
    p.add_argument("--action-field", default="action20")
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument(
        "--require-same-generation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require adjacent POLICY ticks to have the same control_generation",
    )
    return p.parse_args()


def episode_label(ep_dir: Path, accepted_root: Path) -> str:
    return ep_dir.relative_to(accepted_root).as_posix()


def discover_episode_dirs(root: Path) -> list[Path]:
    eps = []
    for f in root.rglob("frames.jsonl"):
        # Only the episode-root frames.jsonl.  Ignore intervention segment jsonl.
        if "interventions" in f.parts:
            continue
        ep_dir = f.parent
        if ep_dir.name.startswith("episode"):
            eps.append(ep_dir)
    return sorted(set(eps))


def read_policy_rows(ep_dir: Path, action_field: str) -> list[dict[str, Any]]:
    f = ep_dir / "frames.jsonl"
    rows = []
    with f.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            r = json.loads(line)
            source = r.get("action_source")
            control_source = str(r.get("control_source", "")).lower()
            if source != 0 and control_source != "policy":
                continue
            if "control_tick_index" not in r:
                continue
            if action_field not in r:
                continue
            a = np.asarray(r[action_field], dtype=np.float64)
            if a.shape != (20,):
                raise ValueError(
                    f"{f}:{line_no}: {action_field} shape={a.shape}, expected (20,)"
                )
            r = dict(r)
            r["_action"] = a
            r["_line"] = line_no
            rows.append(r)
    rows.sort(key=lambda x: int(x["control_tick_index"]))
    return rows


def classify_pair(a: dict[str, Any], b: dict[str, Any], same_generation: bool) -> str | None:
    t0 = int(a["control_tick_index"])
    t1 = int(b["control_tick_index"])
    if t1 != t0 + 1:
        return None

    if same_generation:
        g0 = a.get("control_generation")
        g1 = b.get("control_generation")
        if g0 is not None and g1 is not None and g0 != g1:
            return None

    c0 = a.get("action_chunk_index")
    c1 = b.get("action_chunk_index")
    if c0 is None or c1 is None:
        return "other"
    c0 = int(c0)
    c1 = int(c1)

    if c1 == 0 and c0 != 0:
        return "boundary"
    if c1 == c0 + 1:
        return "internal"
    return "other"


def safe_percentile(x: np.ndarray, q: float) -> float:
    return float(np.percentile(x, q)) if x.size else float("nan")


def stat_dict(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return {k: float("nan") for k in ["mean", "median", "p95", "p99", "max"]}
    return {
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "p95": safe_percentile(x, 95),
        "p99": safe_percentile(x, 99),
        "max": float(np.max(x)),
    }


def fmt_rad_deg(v: float) -> str:
    if not np.isfinite(v):
        return "nan"
    return f"{v:.4f} rad / {np.degrees(v):.2f} deg"


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fieldnames})


def main() -> None:
    args = parse_args()
    root = args.accepted_root.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    eps = discover_episode_dirs(root)
    if not eps:
        raise RuntimeError(f"No episode-root frames.jsonl found under {root}")

    intervals: list[dict[str, Any]] = []
    other_examples: list[dict[str, Any]] = []
    episode_counts = Counter()

    for ep_dir in eps:
        ep = episode_label(ep_dir, root)
        rows = read_policy_rows(ep_dir, args.action_field)
        episode_counts[ep] = len(rows)

        for r0, r1 in zip(rows[:-1], rows[1:]):
            kind = classify_pair(r0, r1, args.require_same_generation)
            if kind is None:
                continue

            t0 = int(r0["control_tick_index"])
            t1 = int(r1["control_tick_index"])
            c0 = r0.get("action_chunk_index")
            c1 = r1.get("action_chunk_index")
            q0 = r0.get("policy_query_id")
            q1 = r1.get("policy_query_id")
            g0 = r0.get("control_generation")
            g1 = r1.get("control_generation")
            a0 = r0["_action"]
            a1 = r1["_action"]
            delta = a1 - a0
            abs_delta = np.abs(delta)

            rec = {
                "episode": ep,
                "kind": kind,
                "tick0": t0,
                "tick1": t1,
                "chunk0": c0,
                "chunk1": c1,
                "query0": q0,
                "query1": q1,
                "query_changed": int(q0 != q1) if q0 is not None and q1 is not None else "",
                "generation0": g0,
                "generation1": g1,
                "action0": a0,
                "action1": a1,
                "delta": delta,
                "abs_delta": abs_delta,
            }
            intervals.append(rec)
            if kind == "other" and len(other_examples) < 30:
                other_examples.append(rec)

    boundary = [r for r in intervals if r["kind"] == "boundary"]
    internal = [r for r in intervals if r["kind"] == "internal"]
    other = [r for r in intervals if r["kind"] == "other"]

    print("=" * 118)
    print("POLICY ACTION CHUNK BOUNDARY ANALYSIS")
    print("=" * 118)
    print(f"accepted_root             : {root}")
    print(f"episodes found            : {len(eps)}")
    print(f"action field              : {args.action_field}")
    print(f"consecutive POLICY pairs  : {len(intervals)}")
    print(f"  internal pairs          : {len(internal)}")
    print(f"  boundary pairs          : {len(boundary)}")
    print(f"  other pairs             : {len(other)}")

    if boundary:
        q_changed = sum(
            1 for r in boundary
            if r["query0"] is not None and r["query1"] is not None and r["query0"] != r["query1"]
        )
        q_same = sum(
            1 for r in boundary
            if r["query0"] is not None and r["query1"] is not None and r["query0"] == r["query1"]
        )
        print(f"boundary query_id changed : {q_changed}")
        print(f"boundary query_id same    : {q_same}")

    print("\n" + "=" * 118)
    print("RIGHT ARM PER-JOINT |delta action| : INTERNAL vs CHUNK BOUNDARY")
    print("=" * 118)
    print(
        f"{'joint':<14} "
        f"{'internal mean':>18} {'internal P95':>18} {'internal max':>18} | "
        f"{'boundary mean':>18} {'boundary P95':>18} {'boundary max':>18} | {'mean ratio':>10}"
    )

    per_joint_rows = []
    for j in RIGHT_ARM_DIMS:
        xi = np.asarray([r["abs_delta"][j] for r in internal], dtype=np.float64)
        xb = np.asarray([r["abs_delta"][j] for r in boundary], dtype=np.float64)
        si = stat_dict(xi)
        sb = stat_dict(xb)
        ratio = sb["mean"] / si["mean"] if np.isfinite(si["mean"]) and si["mean"] > 0 else float("nan")

        print(
            f"{NAMES_20[j]:<14} "
            f"{np.degrees(si['mean']):8.2f} deg ({si['mean']:.4f}) "
            f"{np.degrees(si['p95']):8.2f} deg ({si['p95']:.4f}) "
            f"{np.degrees(si['max']):8.2f} deg ({si['max']:.4f}) | "
            f"{np.degrees(sb['mean']):8.2f} deg ({sb['mean']:.4f}) "
            f"{np.degrees(sb['p95']):8.2f} deg ({sb['p95']:.4f}) "
            f"{np.degrees(sb['max']):8.2f} deg ({sb['max']:.4f}) | "
            f"{ratio:10.2f}x"
        )

        row = {"dim": j, "name": NAMES_20[j], "mean_ratio_boundary_over_internal": ratio}
        for prefix, s in [("internal", si), ("boundary", sb)]:
            for k, v in s.items():
                row[f"{prefix}_{k}_rad"] = v
                row[f"{prefix}_{k}_deg"] = np.degrees(v) if np.isfinite(v) else float("nan")
        per_joint_rows.append(row)

    def aggregate(records: list[dict[str, Any]], dims: list[int]) -> np.ndarray:
        if not records:
            return np.asarray([], dtype=np.float64)
        return np.asarray([r["abs_delta"][dims] for r in records], dtype=np.float64).reshape(-1)

    ai = aggregate(internal, RIGHT_ARM_DIMS)
    ab = aggregate(boundary, RIGHT_ARM_DIMS)
    si = stat_dict(ai)
    sb = stat_dict(ab)

    print("\n" + "=" * 118)
    print("RIGHT ARM AGGREGATE (all 7 joints pooled)")
    print("=" * 118)
    for k in ["mean", "median", "p95", "p99", "max"]:
        vi = si[k]
        vb = sb[k]
        ratio = vb / vi if np.isfinite(vi) and vi > 0 else float("nan")
        print(
            f"{k:<8}: internal {fmt_rad_deg(vi):>24} | "
            f"boundary {fmt_rad_deg(vb):>24} | ratio {ratio:.2f}x"
        )

    # One scalar per interval: largest right-arm joint change in that interval.
    for r in intervals:
        vals = r["abs_delta"][RIGHT_ARM_DIMS]
        local = int(np.argmax(vals))
        j = RIGHT_ARM_DIMS[local]
        r["max_right_arm_dim"] = j
        r["max_right_arm_abs_delta"] = float(vals[local])

    def print_top(title: str, records: list[dict[str, Any]], k: int) -> None:
        print("\n" + "=" * 118)
        print(title)
        print("=" * 118)
        ordered = sorted(records, key=lambda r: r["max_right_arm_abs_delta"], reverse=True)[:k]
        for rank, r in enumerate(ordered, 1):
            j = r["max_right_arm_dim"]
            v = r["max_right_arm_abs_delta"]
            a0 = r["action0"][j]
            a1 = r["action1"][j]
            print(
                f"#{rank:02d} {r['episode']:<38} "
                f"tick {r['tick0']:>4}->{r['tick1']:<4} "
                f"chunk {str(r['chunk0']):>3}->{str(r['chunk1']):<3} "
                f"query {str(r['query0']):>3}->{str(r['query1']):<3} "
                f"{NAMES_20[j]:<13} "
                f"{a0:+.5f}->{a1:+.5f}  "
                f"|d|={v:.5f} rad={np.degrees(v):.2f} deg"
            )

    print_top(f"TOP {args.top_k} CHUNK-BOUNDARY RIGHT-ARM JUMPS", boundary, args.top_k)
    print_top(f"TOP {args.top_k} CHUNK-INTERNAL RIGHT-ARM JUMPS", internal, args.top_k)

    # Save interval-level long-form CSV: one row per pair per 20D dim.
    long_rows = []
    for r in intervals:
        for j in range(20):
            long_rows.append({
                "episode": r["episode"],
                "kind": r["kind"],
                "tick0": r["tick0"],
                "tick1": r["tick1"],
                "chunk0": r["chunk0"],
                "chunk1": r["chunk1"],
                "query0": r["query0"],
                "query1": r["query1"],
                "query_changed": r["query_changed"],
                "generation0": r["generation0"],
                "generation1": r["generation1"],
                "dim": j,
                "name": NAMES_20[j],
                "action0": float(r["action0"][j]),
                "action1": float(r["action1"][j]),
                "delta": float(r["delta"][j]),
                "abs_delta": float(r["abs_delta"][j]),
                "abs_delta_deg": (
                    float(np.degrees(r["abs_delta"][j])) if j in ALL_RAD_DIMS else ""
                ),
            })

    write_csv(
        out_dir / "policy_pair_deltas_long.csv",
        long_rows,
        [
            "episode", "kind", "tick0", "tick1", "chunk0", "chunk1",
            "query0", "query1", "query_changed", "generation0", "generation1",
            "dim", "name", "action0", "action1", "delta", "abs_delta", "abs_delta_deg",
        ],
    )

    per_joint_fields = [
        "dim", "name",
        "internal_mean_rad", "internal_mean_deg",
        "internal_median_rad", "internal_median_deg",
        "internal_p95_rad", "internal_p95_deg",
        "internal_p99_rad", "internal_p99_deg",
        "internal_max_rad", "internal_max_deg",
        "boundary_mean_rad", "boundary_mean_deg",
        "boundary_median_rad", "boundary_median_deg",
        "boundary_p95_rad", "boundary_p95_deg",
        "boundary_p99_rad", "boundary_p99_deg",
        "boundary_max_rad", "boundary_max_deg",
        "mean_ratio_boundary_over_internal",
    ]
    write_csv(out_dir / "right_arm_summary.csv", per_joint_rows, per_joint_fields)

    top_rows = []
    for r in sorted(boundary, key=lambda r: r["max_right_arm_abs_delta"], reverse=True):
        j = r["max_right_arm_dim"]
        top_rows.append({
            "episode": r["episode"],
            "tick0": r["tick0"],
            "tick1": r["tick1"],
            "chunk0": r["chunk0"],
            "chunk1": r["chunk1"],
            "query0": r["query0"],
            "query1": r["query1"],
            "query_changed": r["query_changed"],
            "dim": j,
            "name": NAMES_20[j],
            "action0": float(r["action0"][j]),
            "action1": float(r["action1"][j]),
            "abs_delta_rad": r["max_right_arm_abs_delta"],
            "abs_delta_deg": float(np.degrees(r["max_right_arm_abs_delta"])),
        })
    write_csv(
        out_dir / "chunk_boundary_events.csv",
        top_rows,
        [
            "episode", "tick0", "tick1", "chunk0", "chunk1",
            "query0", "query1", "query_changed",
            "dim", "name", "action0", "action1", "abs_delta_rad", "abs_delta_deg",
        ],
    )

    if other_examples:
        print("\n" + "=" * 118)
        print("UNCLASSIFIED CONSECUTIVE POLICY PAIRS (first 30; excluded from main comparison)")
        print("=" * 118)
        for r in other_examples:
            print(
                f"{r['episode']:<38} tick {r['tick0']}->{r['tick1']} "
                f"chunk {r['chunk0']}->{r['chunk1']} query {r['query0']}->{r['query1']}"
            )

    print("\nSaved:")
    print(f"  {out_dir / 'right_arm_summary.csv'}")
    print(f"  {out_dir / 'chunk_boundary_events.csv'}")
    print(f"  {out_dir / 'policy_pair_deltas_long.csv'}")


if __name__ == "__main__":
    main()
