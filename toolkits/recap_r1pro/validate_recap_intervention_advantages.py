#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Validate R1 Pro RECAP intervention-aware advantage labels before CFG training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

# Make the repository package importable regardless of cwd.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rlinf.algorithms.offline.process.recap_intervention import (  # noqa: E402
    validate_intervention_advantage_dataframe,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--advantage-tag",
        type=str,
        default=None,
        help="Read meta/advantages_<tag>.parquet.",
    )
    group.add_argument(
        "--advantage-file",
        type=Path,
        default=None,
        help="Explicit advantage parquet path; defaults to meta/advantages.parquet.",
    )
    parser.add_argument(
        "--dataset-type",
        choices=["rollout", "sft"],
        default="rollout",
        help="Final binary label contract to validate (default: rollout).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = args.dataset.expanduser().resolve()
    if not dataset.is_dir():
        raise FileNotFoundError(dataset)

    if args.advantage_file is not None:
        advantage_path = args.advantage_file.expanduser().resolve()
    else:
        filename = (
            f"advantages_{args.advantage_tag}.parquet"
            if args.advantage_tag
            else "advantages.parquet"
        )
        advantage_path = dataset / "meta" / filename
    if not advantage_path.is_file():
        raise FileNotFoundError(advantage_path)

    df = pd.read_parquet(advantage_path)
    audit = validate_intervention_advantage_dataframe(
        dataset, df, dataset_type=args.dataset_type
    )
    payload = {
        "schema": "recap_intervention_advantage_validation_v1",
        "dataset": str(dataset),
        "advantage_file": str(advantage_path),
        "dataset_type": args.dataset_type,
        **audit,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
