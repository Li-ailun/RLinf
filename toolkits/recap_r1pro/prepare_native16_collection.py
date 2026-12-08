# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""CPU-only launcher preflight; stdout is overrides or read-only preview output."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

from hydra import compose, initialize_config_dir

from rlinf.utils.r1pro_training_collection import prepare_collection


def hydra_literal(value) -> str:
    """Encode nested overrides using Hydra's unquoted dictionary-key grammar."""
    if isinstance(value, dict):
        if any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) for key in value):
            raise ValueError("Unsupported Hydra dataset key")
        return (
            "{"
            + ",".join(key + ":" + hydra_literal(item) for key, item in value.items())
            + "}"
        )
    if isinstance(value, list):
        return "[" + ",".join(hydra_literal(item) for item in value) + "]"
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def return_range(plan: dict) -> tuple[float, float]:
    """Read common raw extrema from this collection's exact returns sidecars."""
    import pandas as pd

    tag = plan["scope"]["returns_tag"]
    name = f"returns_{tag}.parquet" if tag else "returns.parquet"
    low, high = math.inf, -math.inf
    for entry, record in zip(plan["train_data_paths"], plan["records"], strict=True):
        path = Path(entry["dataset_path"]) / "meta" / name
        values = pd.read_parquet(path, columns=["return"])["return"]
        if len(values) != record["frames"] or not all(
            math.isfinite(value) for value in values
        ):
            raise ValueError(f"Incomplete or nonfinite returns: {path}")
        low, high = min(low, float(values.min())), max(high, float(values.max()))
    if not math.isfinite(low) or not math.isfinite(high) or low >= high:
        raise ValueError("Training collection requires finite, distinct return extrema")
    return low, high


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-name", required=True)
    parser.add_argument(
        "--stage", choices=("returns", "value", "advantages", "cfg"), required=True
    )
    preview = parser.add_mutually_exclusive_group()
    preview.add_argument("--list-datasets", action="store_true")
    preview.add_argument("--return-range", action="store_true")
    parser.add_argument("overrides", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    overrides = args.overrides[1:] if args.overrides[:1] == ["--"] else args.overrides
    # Explicit user selections are authoritative, including a one-item list.
    explicit = any(
        arg.lstrip("+").split("=", 1)[0].startswith("data.train_data_paths")
        for arg in overrides
    )
    compose_overrides = [*overrides]
    if explicit:
        compose_overrides.append("r1pro_collection.mode=explicit")
    root = Path(__file__).resolve().parents[2]
    with initialize_config_dir(
        version_base="1.3", config_dir=str(root / "examples/offline_rl/config")
    ):
        cfg = compose(config_name=args.config_name, overrides=compose_overrides)
    stage = "returns" if args.return_range else args.stage
    plan = prepare_collection(
        cfg, stage, freeze=not (args.list_datasets or args.return_range)
    )
    print(
        f"[collection] {plan['scope']['mode']}: {len(plan['records'])} datasets, "
        f"{sum(record['frames'] for record in plan['records'])} frames; "
        f"manifest={plan['manifest_path']}",
        file=sys.stderr,
    )
    for record in plan["records"]:
        print(
            f"[collection] round={record['round_id']} frames={record['frames']} {record['dataset_path']}",
            file=sys.stderr,
        )
    for skipped in plan["excluded"]:
        print(
            f"[collection] excluded {skipped['path']}: {skipped['reason']}",
            file=sys.stderr,
        )
    if args.list_datasets:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
    elif args.return_range:
        low, high = return_range(plan)
        print(f"export RLINF_RETURN_MIN={low}\nexport RLINF_RETURN_MAX={high}")
    else:
        print("data.train_data_paths=" + hydra_literal(plan["train_data_paths"]))
        print("r1pro_collection.manifest=" + hydra_literal(plan["manifest_path"]))
        print("r1pro_collection.resolved=true")
        if explicit:
            print("r1pro_collection.mode=explicit")


if __name__ == "__main__":
    main()
