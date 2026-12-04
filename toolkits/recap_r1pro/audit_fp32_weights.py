# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Read-only full-value audit of a converted Pi0.5 checkpoint (CPU only)."""

import argparse
import json
import time
from pathlib import Path

import jax
import numpy as np
import orbax.checkpoint as ocp
import torch
from safetensors import safe_open

from rlinf.utils.ckpt_convertor.openpi import jax_to_openpi


class AccessTrackedDict(dict):
    """Track every source array consumed by the weight-layout mapping."""

    def __init__(self, tree, seen, prefix=""):
        super().__init__(tree)
        self.seen = seen
        self.prefix = prefix

    def __getitem__(self, key):
        value = super().__getitem__(key)
        path = f"{self.prefix}/{key}".lstrip("/")
        if isinstance(value, dict):
            return AccessTrackedDict(value, self.seen, path)
        self.seen.add(path)
        return value


def leaf_paths(tree, prefix=""):
    for key, value in tree.items():
        path = f"{prefix}/{key}".lstrip("/")
        if isinstance(value, dict):
            yield from leaf_paths(value, path)
        else:
            yield path, value


def compare_tensor(expected, actual):
    if expected.shape != actual.shape or expected.dtype != actual.dtype:
        raise ValueError(
            f"shape/dtype mismatch: {expected.shape}/{expected.dtype} vs {actual.shape}/{actual.dtype}"
        )
    ref, got = expected.contiguous().view(-1), actual.contiguous().view(-1)
    max_abs = sum_abs = sum_sq = 0.0
    unequal = nonfinite = 0
    for start in range(0, ref.numel(), 1048576):
        a, b = ref[start : start + 1048576], got[start : start + 1048576]
        nonfinite += int((~torch.isfinite(a) | ~torch.isfinite(b)).sum())
        unequal += int((a != b).sum())
        diff = (a.double() - b.double()).abs()
        max_abs = max(max_abs, float(diff.max()))
        sum_abs += float(diff.sum())
        sum_sq += float(diff.square().sum())
    return {
        "numel": ref.numel(),
        "unequal": unequal,
        "nonfinite": nonfinite,
        "max_abs": max_abs,
        "sum_abs": sum_abs,
        "sum_sq": sum_sq,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(8)
    start = time.monotonic()
    print("Restoring original arrays as NumPy, WITHOUT dtype conversion", flush=True)
    with ocp.PyTreeCheckpointer() as checkpointer:
        metadata = checkpointer.metadata(str(args.source / "params"))
        source_dtypes = sorted(
            {str(x.dtype) for x in jax.tree_util.tree_leaves(metadata)}
        )
        if source_dtypes != ["float32"]:
            raise ValueError(f"source is not all FP32: {source_dtypes}")
        restore_args = jax.tree_util.tree_map(
            lambda _: ocp.RestoreArgs(restore_type=np.ndarray), metadata
        )
        params = checkpointer.restore(
            str(args.source / "params"), restore_args=restore_args
        )
    if "params" in params:
        params = params["params"]
    params = jax_to_openpi._unwrap_value_leaves(params)
    source_arrays = dict(leaf_paths(params))
    source_numel = sum(x.size for x in source_arrays.values())
    print(
        f"Restored {len(source_arrays)} leaves / {source_numel:,} values in {time.monotonic() - start:.1f}s",
        flush=True,
    )
    seen = set()
    tracked = AccessTrackedDict(params, seen)
    rows = {}
    with safe_open(
        args.target / "model.safetensors", framework="pt", device="cpu"
    ) as saved:
        for label, mapping in (
            ("siglip", lambda: jax_to_openpi.convert_siglip(tracked)),
            ("llm", lambda: jax_to_openpi.convert_llm(tracked, True)),
            ("projections", lambda: jax_to_openpi.convert_projections(tracked, True)),
        ):
            mapped = mapping()
            for key, expected in mapped.items():
                rows[key] = compare_tensor(expected, saved.get_tensor(key))
            del mapped
            print(f"Compared {label}; total {len(rows)} tensors", flush=True)
        missing = sorted(set(saved.keys()) - set(rows))
    from rlinf.models.embodiment.openpi_rlinf.pi0_model.pi0_config import Pi0Config

    with torch.device("meta"):
        model = Pi0Config(pi05=True, dtype="float32", action_horizon=50).create()
    schema = model.state_dict()
    with safe_open(
        args.target / "model.safetensors", framework="pt", device="cpu"
    ) as saved:
        key_diff = sorted(set(schema) ^ set(saved.keys()))
        shape_diff = {
            k: [list(v.shape), saved.get_slice(k).get_shape()]
            for k, v in schema.items()
            if k in saved.keys() and list(v.shape) != saved.get_slice(k).get_shape()
        }
    count = sum(r["numel"] for r in rows.values())
    summary = {
        "source": str(args.source),
        "target": str(args.target),
        "source_dtypes": source_dtypes,
        "source_leaf_count": len(source_arrays),
        "consumed_source_leaf_count": len(seen),
        "unused_source_leaves": sorted(set(source_arrays) - seen),
        "source_numel": source_numel,
        "output_tensor_count": len(rows),
        "output_numel": count,
        "unexamined_output_keys": missing,
        "strict_model_schema_key_diff": key_diff,
        "strict_model_schema_shape_diff": shape_diff,
        "unequal_value_count": sum(r["unequal"] for r in rows.values()),
        "nonfinite_value_count": sum(r["nonfinite"] for r in rows.values()),
        "max_abs": max(r["max_abs"] for r in rows.values()),
        "mae": sum(r["sum_abs"] for r in rows.values()) / count,
        "rmse": (sum(r["sum_sq"] for r in rows.values()) / count) ** 0.5,
        "elapsed_seconds": time.monotonic() - start,
    }
    summary["pass"] = (
        not summary["unequal_value_count"]
        and not summary["nonfinite_value_count"]
        and not missing
        and not key_diff
        and not shape_diff
        and set(seen) == set(source_arrays)
        and count == source_numel
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps({"summary": summary, "tensors": rows}, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
