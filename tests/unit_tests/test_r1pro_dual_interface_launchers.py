# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Run launch profiles against inert launchers, never ROS or a policy server."""

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _run(tmp_path, folder, profile, delegate, *args):
    destination = tmp_path / "myscripts" / folder
    destination.mkdir(parents=True)
    (destination / profile).write_text(
        (ROOT / "myscripts" / folder / profile).read_text()
    )
    (destination / delegate).write_text(
        "#!/usr/bin/env bash\nexec python3 -c 'import json,os,sys; "
        'print(json.dumps({"args":sys.argv[1:], "prompt":os.environ.get("PROMPT"), '
        '"root":os.environ.get("ROLLOUT_ROOT")}))' + '\' "$@"\n'
    )
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"PROMPT", "ROLLOUT_ROOT", "R1PRO_NATIVE_CHECKPOINT"}
    }
    result = subprocess.run(
        ["bash", str(destination / profile), *args],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def test_native_server_profile_selects_fp32_backend_without_hf_compile(tmp_path):
    result = _run(
        tmp_path,
        "inference_tools",
        "run_r1pro_native16_server.sh",
        "run_r1pro_policy_server.sh",
        "--port",
        "8001",
    )
    argv = result["args"]
    assert (
        argv[0]
        == argv[1]
        == str(tmp_path / "checkpoints/openpi/pi05-r1pro-16d-fp32-7000")
    )
    assert argv[argv.index("--backend") + 1] == "native16"
    assert "--no-torch-compile-model-components" in argv
    assert argv[argv.index("--port") + 1] == "8001"


def test_native_collector_explicit_formal_defaults_and_no_implicit_execute(tmp_path):
    result = _run(
        tmp_path,
        "record_tools",
        "run_r1pro_native16_rollout.sh",
        "run_r1pro_recap_rollout.sh",
        "--round-id",
        "1",
    )
    argv = result["args"]
    for flag, value in {
        "--policy-layout": "16d",
        "--rate-hz": "15",
        "--requery-steps": "20",
        "--async-prefetch-steps": "16",
        "--rtc-execution-horizon": "10",
        "--smooth-transition-steps": "4",
        "--publish-smooth-alpha": "0.36",
        "--gripper-debounce-steps": "7",
        "--gripper-reversal-lock-steps": "7",
        "--gripper-low-threshold": "20",
        "--gripper-high-threshold": "60",
    }.items():
        assert argv[argv.index(flag) + 1] == value
    assert "--execute" not in argv
    assert "--enable-client-smoothing" in argv
    assert "--enable-gripper-stabilizer" in argv
    assert result["prompt"] == "stack the plates and cups"
    assert result["root"].endswith("/datasets/r1pro_recap_native16")


def test_execute_is_only_forwarded_if_explicit(tmp_path):
    result = _run(
        tmp_path,
        "record_tools",
        "run_r1pro_native16_rollout.sh",
        "run_r1pro_recap_rollout.sh",
        "--round-id",
        "2",
        "--execute",
    )
    assert result["args"].count("--execute") == 1


def test_native_sft_config_only_changes_task_not_precision_or_layout():
    from omegaconf import OmegaConf

    model_dir = ROOT / "examples/embodiment/config/model"
    inference = OmegaConf.load(model_dir / "pi0_5_r1pro_16d_fp32.yaml")
    training = OmegaConf.load(model_dir / "pi0_5_r1pro_16d_fp32_sft.yaml")
    assert inference.openpi.task == "eval"
    assert training.openpi.task == "sft"
    training.openpi.task = "eval"
    assert OmegaConf.to_container(training, resolve=True) == OmegaConf.to_container(
        inference, resolve=True
    )


def test_offline_smoke_never_reports_success_with_assertions_disabled():
    result = subprocess.run(
        [
            sys.executable,
            "-O",
            str(ROOT / "toolkits/recap_r1pro/smoke_native16.py"),
            "--help",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "requires Python assertions" in result.stderr
