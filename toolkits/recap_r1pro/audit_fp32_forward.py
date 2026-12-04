# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Offline FP32 numerical audit; synthetic images, real task tokens, no robot IO.

Separate processes keep JAX and PyTorch model copies out of GPU memory together.
The optional tanh-GELU probe changes only the diagnostic process, not model files.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def prepare(args):
    import sentencepiece

    tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(args.tokenizer))
    task = json.loads(
        (args.source / "reproducibility/tasks.jsonl").read_text().splitlines()[0]
    )["task"]
    stats = json.loads(
        (
            args.source / "assets/lixiang/stack_plates_and_cups_16d/norm_stats.json"
        ).read_text()
    )["norm_stats"]
    q01, q99 = np.array(stats["state"]["q01"]), np.array(stats["state"]["q99"])
    arrays = {}
    for case in range(args.cases):
        rng = np.random.default_rng(1729 + case)
        state16 = (
            np.zeros(16, np.float32)
            if case == 0
            else rng.uniform(-0.6, 0.6, 16).astype(np.float32)
        )
        state_raw = (state16.astype(np.float64) + 1) / 2 * (q99 - q01 + 1e-6) + q01
        discrete = np.digitize(state16, np.linspace(-1, 1, 257)[:-1]) - 1
        prompt = f"Task: {task.strip().replace('_', ' ').replace(chr(10), ' ')}, State: {' '.join(map(str, discrete))};\nAction: "
        tokens = tokenizer.encode(prompt, add_bos=True)
        if len(tokens) > 200:
            raise ValueError("diagnostic prompt exceeded source token budget")
        arrays[f"{case}_tokens"] = np.array(
            [tokens + [0] * (200 - len(tokens))], np.int32
        )
        arrays[f"{case}_token_mask"] = np.array(
            [[True] * len(tokens) + [False] * (200 - len(tokens))]
        )
        arrays[f"{case}_state"] = np.pad(state16, (0, 16))[None]
        arrays[f"{case}_state_raw"] = state_raw[None]
        arrays[f"{case}_noise"] = rng.standard_normal((1, 50, 32)).astype(np.float32)
        for camera in CAMERAS:
            # All images are already224x224: this isolates model math from resize.
            pixels = rng.integers(0, 256, (1, 224, 224, 3), dtype=np.uint8)
            if case == 0:
                pixels = np.broadcast_to(
                    np.linspace(0, 255, 224, dtype=np.uint8)[None, None, :, None],
                    pixels.shape,
                ).copy()
            arrays[f"{case}_{camera}"] = pixels.astype(np.float32) / 255 * 2 - 1
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez(args.output / "inputs.npz", **arrays)
    meta = {
        "kind": "synthetic_images_real_task_prompt",
        "cases": args.cases,
        "seeds": [1729 + i for i in range(args.cases)],
        "task": task,
        "normalized_state_tokenized_before_padding": True,
        "num_steps": 10,
        "source": str(args.source),
        "target": str(args.target),
        "input_sha256": hashlib.sha256(
            (args.output / "inputs.npz").read_bytes()
        ).hexdigest(),
    }
    (args.output / "inputs.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2), flush=True)


def run_jax(args):
    import flax.nnx as nnx
    import jax
    import jax.numpy as jnp

    from openpi.models import model as jm
    from openpi.models import pi0, pi0_config

    jax.config.update("jax_default_matmul_precision", "highest")
    print("JAX devices", jax.devices(), flush=True)
    params = jm.restore_params(
        args.source / "params", restore_type=np.ndarray, dtype=None
    )
    if {str(x.dtype) for x in jax.tree_util.tree_leaves(params)} != {"float32"}:
        raise ValueError("source params are not all FP32")
    params = jax.device_put(params)
    net = pi0_config.Pi0Config(
        pi05=True, dtype="float32", action_horizon=50, max_token_len=200
    ).load(params, remove_extra_params=False)
    net.eval()
    graph, state = nnx.split(net)
    del net, params

    @jax.jit
    def forward(weights, observation, noise):
        net = nnx.merge(graph, weights)
        obs = jm.preprocess_observation(None, observation, train=False)
        prefix, mask, ar = net.embed_prefix(obs)
        (prefix_hidden, _), kv = net.PaliGemma.llm(
            [prefix, None],
            mask=pi0.make_attn_mask(mask, ar),
            positions=jnp.cumsum(mask, axis=1) - 1,
        )
        suffix, smask, sar, cond = net.embed_suffix(
            obs, noise, jnp.ones((1,), jnp.float32)
        )
        full_mask = jnp.concatenate(
            [
                jnp.broadcast_to(mask[:, None, :], (1, suffix.shape[1], mask.shape[1])),
                pi0.make_attn_mask(smask, sar),
            ],
            axis=-1,
        )
        positions = jnp.sum(mask, axis=-1)[:, None] + jnp.cumsum(smask, axis=-1) - 1
        (_, hidden), _ = net.PaliGemma.llm(
            [None, suffix],
            positions=positions,
            mask=full_mask,
            kv_cache=kv,
            adarms_cond=[None, cond],
        )
        velocity = net.action_out_proj(hidden[:, -50:])
        actions = net.sample_actions(
            jax.random.key(0), observation, num_steps=10, noise=noise
        )
        return {
            "prefix": prefix,
            "prefix_hidden": prefix_hidden,
            "time_condition": cond,
            "first_velocity": velocity,
            "actions": actions,
        }

    data = np.load(args.output / "inputs.npz")
    cases = json.loads((args.output / "inputs.json").read_text())["cases"]
    values = {}
    timings = []
    for case in range(cases):
        obs = jm.Observation(
            images={k: jnp.asarray(data[f"{case}_{k}"]) for k in CAMERAS},
            image_masks={k: jnp.ones((1,), bool) for k in CAMERAS},
            state=jnp.asarray(data[f"{case}_state"]),
            tokenized_prompt=jnp.asarray(data[f"{case}_tokens"]),
            tokenized_prompt_mask=jnp.asarray(data[f"{case}_token_mask"]),
        )
        start = time.monotonic()
        result = jax.device_get(forward(state, obs, jnp.asarray(data[f"{case}_noise"])))
        timings.append(time.monotonic() - start)
        values.update({f"{case}_{k}": v for k, v in result.items()})
        print(f"JAX case {case} done in {timings[-1]:.2f}s", flush=True)
    np.savez(args.output / "jax_outputs.npz", **values)
    (args.output / "jax_runtime.json").write_text(
        json.dumps(
            {
                "version": jax.__version__,
                "devices": str(jax.devices()),
                "precision": "highest_fp32",
                "case_seconds": timings,
            },
            indent=2,
        )
        + "\n"
    )


def run_torch(args):
    import torch
    from safetensors.torch import load_file

    from rlinf.models.embodiment.openpi_rlinf.pi0_model import model as tm
    from rlinf.models.embodiment.openpi_rlinf.pi0_model.pi0_config import Pi0Config

    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if args.gelu_tanh:
        # Controlled hypothesis probe only; restored automatically on process exit.
        import torch.nn.functional as functional

        original_gelu = functional.gelu
        functional.gelu = lambda x, approximate="none": original_gelu(
            x, approximate="tanh"
        )
    with torch.device("meta"):
        net = Pi0Config(
            pi05=True, dtype="float32", action_horizon=50, max_token_len=200
        ).create()
    net.load_state_dict(
        load_file(str(args.target / "model.safetensors"), device="cpu"),
        strict=True,
        assign=True,
    )
    net = net.to("cuda", dtype=torch.float32).eval()
    assert {p.dtype for p in net.parameters()} == {torch.float32}
    data = np.load(args.output / "inputs.npz")
    cases = json.loads((args.output / "inputs.json").read_text())["cases"]
    values, timings = {}, []

    def tensor(key):
        return torch.from_numpy(data[key].copy()).to("cuda")

    with torch.no_grad():
        for case in range(cases):
            obs = tm.Observation(
                images={k: tensor(f"{case}_{k}") for k in CAMERAS},
                image_masks={
                    k: torch.ones(1, dtype=torch.bool, device="cuda") for k in CAMERAS
                },
                state=tensor(f"{case}_state"),
                tokenized_prompt=tensor(f"{case}_tokens").long(),
                tokenized_prompt_mask=tensor(f"{case}_token_mask"),
            )
            noise = tensor(f"{case}_noise")
            start = time.monotonic()
            obs = tm.preprocess_observation(obs, train=False)
            prefix, _, _ = net.embed_prefix(obs)
            prefix_hidden, mask, kv = net.build_prefix_cache(obs)
            _, _, _, cond = net.embed_suffix(obs, noise, torch.ones(1, device="cuda"))
            v = net.velocity_from_suffix(
                net.run_suffix(obs, noise, torch.ones(1, device="cuda"), kv, mask)
            )
            actions = net.sample_actions(obs, num_steps=10, noise=noise)
            result = {
                "prefix": prefix,
                "prefix_hidden": prefix_hidden,
                "time_condition": cond,
                "first_velocity": v,
                "actions": actions,
            }
            values.update({f"{case}_{k}": v.cpu().numpy() for k, v in result.items()})
            timings.append(time.monotonic() - start)
            print(f"PyTorch case {case} done in {timings[-1]:.2f}s", flush=True)
    label = "torch_tanh_probe" if args.gelu_tanh else "torch"
    np.savez(args.output / f"{label}_outputs.npz", **values)
    (args.output / f"{label}_runtime.json").write_text(
        json.dumps(
            {
                "version": torch.__version__,
                "device": torch.cuda.get_device_name(),
                "tf32": False,
                "precision": "float32",
                "gelu_tanh_probe": args.gelu_tanh,
                "case_seconds": timings,
                "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
            },
            indent=2,
        )
        + "\n"
    )


def metric(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    d = a - b
    return {
        "shape": list(a.shape),
        "finite": bool(np.isfinite(a).all() and np.isfinite(b).all()),
        "max_abs": float(np.abs(d).max()),
        "mae": float(np.abs(d).mean()),
        "rmse": float(np.sqrt(np.mean(d * d))),
        "reference_rms": float(np.sqrt(np.mean(a * a))),
        "relative_l2": float(np.linalg.norm(d) / (np.linalg.norm(a) + 1e-30)),
    }


def compare(args):
    ref = np.load(args.output / "jax_outputs.npz")
    label = "torch_tanh_probe" if args.gelu_tanh else "torch"
    got = np.load(args.output / f"{label}_outputs.npz")
    inputs = np.load(args.output / "inputs.npz")
    cases = json.loads((args.output / "inputs.json").read_text())["cases"]
    stats = json.loads(
        (args.target / "lixiang/stack_plates_and_cups_16d/norm_stats.json").read_text()
    )["norm_stats"]
    q01, q99 = np.array(stats["actions"]["q01"]), np.array(stats["actions"]["q99"])
    report = {k: metric(ref[k], got[k]) for k in ref.files}
    arm = [*range(7), *range(8, 15)]
    for case in range(cases):
        a, b = ref[f"{case}_actions"][..., :16], got[f"{case}_actions"][..., :16]
        report[f"{case}_normalized_physical16"] = metric(a, b)
        pa = (a.astype(np.float64) + 1) / 2 * (q99 - q01 + 1e-6) + q01
        pb = (b.astype(np.float64) + 1) / 2 * (q99 - q01 + 1e-6) + q01
        pa[..., arm] += inputs[f"{case}_state_raw"][..., None, arm]
        pb[..., arm] += inputs[f"{case}_state_raw"][..., None, arm]
        report[f"{case}_absolute_arm14"] = metric(pa[..., arm], pb[..., arm])
        report[f"{case}_absolute_gripper2"] = metric(pa[..., [7, 15]], pb[..., [7, 15]])
    (args.output / f"{label}_comparison.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if "actions" in k or "absolute_" in k or "first_velocity" in k
            },
            indent=2,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "jax", "torch", "compare"))
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("/home/lixiang/PROJECT/openpi/checkpoints/pi05-fp32-7000"),
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=Path(
            "/home/lixiang/PROJECT/RLinf/checkpoints/openpi/pi05-r1pro-16d-fp32-7000"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path(
            "/home/lixiang/.cache/openpi/big_vision/paligemma_tokenizer.model"
        ),
    )
    parser.add_argument("--cases", type=int, default=3)
    parser.add_argument("--gelu-tanh", action="store_true")
    args = parser.parse_args()
    {"prepare": prepare, "jax": run_jax, "torch": run_torch, "compare": compare}[
        args.stage
    ](args)


if __name__ == "__main__":
    main()
