# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Run launch profiles against inert launchers, never ROS or a policy server."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _run(tmp_path, folder, profile, delegate, *args, via=(), overrides=None):
    destination = tmp_path / "myscripts" / folder
    destination.mkdir(parents=True)
    for script in (profile, *via):
        source = ROOT / "myscripts" / folder / script
        assert source.is_file(), f"Missing task launcher: {source}"
        (destination / script).write_text(source.read_text())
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
    env.update(overrides or {})
    result = subprocess.run(
        ["bash", str(destination / profile), *args],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def _last_value(argv, flag):
    index = len(argv) - 1 - argv[::-1].index(flag)
    return argv[index + 1]


def test_screwdriver_server_binds_checkpoint_stats_and_warmup_prompt(tmp_path):
    result = _run(
        tmp_path,
        "inference_tools",
        "run_r1pro_screwdriver_server.sh",
        "run_r1pro_policy_server.sh",
        "--port",
        "8007",
        via=("run_r1pro_native16_server.sh",),
    )
    argv = result["args"]
    checkpoint = str(tmp_path / "checkpoints/openpi/pi05-r1pro-16d-fp32-b394-3000")
    assert argv[:2] == [checkpoint, checkpoint]
    assert _last_value(argv, "--norm-stats-path") == (
        checkpoint + "/lixiang/hang_screwdriver_on_tool_rack_16d/norm_stats.json"
    )
    assert _last_value(argv, "--default-prompt") == "hang screwdriver on tool rack"
    assert _last_value(argv, "--backend") == "native16"
    assert "--no-torch-compile-model-components" in argv
    assert _last_value(argv, "--port") == "8007"


@pytest.mark.parametrize("execute", [False, True])
def test_screwdriver_collector_reuses_native_controls_and_separates_data(
    tmp_path, execute
):
    result = _run(
        tmp_path,
        "record_tools",
        "run_r1pro_screwdriver_rollout.sh",
        "run_r1pro_recap_rollout.sh",
        "--round-id",
        "1",
        *(["--execute"] if execute else []),
        via=("run_r1pro_native16_rollout.sh",),
    )
    argv = result["args"]
    for flag, value in {
        "--policy-id": "pi05-r1pro-16d-fp32-b394-3000",
        "--policy-layout": "16d",
        "--rate-hz": "15",
        "--requery-steps": "25",
        "--async-prefetch-steps": "15",
        "--rtc-max-inference-delay-steps": "10",
        "--rtc-execution-horizon": "10",
        "--smooth-transition-steps": "4",
        "--publish-smooth-alpha": "0.36",
        "--gripper-debounce-steps": "7",
        "--gripper-reversal-lock-steps": "7",
        "--round-id": "1",
    }.items():
        assert _last_value(argv, flag) == value
    assert "--enable-client-smoothing" in argv
    assert "--enable-gripper-stabilizer" not in argv
    assert argv.count("--execute") == int(execute)
    assert result["prompt"] == "hang screwdriver on tool rack"
    assert result["root"] == str(
        tmp_path / "datasets/r1pro_recap_screwdriver_b394_3000"
    )


def test_screwdriver_profiles_preserve_explicit_overrides(tmp_path):
    server = _run(
        tmp_path,
        "inference_tools",
        "run_r1pro_screwdriver_server.sh",
        "run_r1pro_policy_server.sh",
        "--norm-stats-path",
        "/custom/norm_stats.json",
        "--default-prompt",
        "custom task",
        via=("run_r1pro_native16_server.sh",),
        overrides={"R1PRO_NATIVE_CHECKPOINT": "/custom/checkpoint"},
    )
    assert server["args"][:2] == ["/custom/checkpoint"] * 2
    assert _last_value(server["args"], "--norm-stats-path") == "/custom/norm_stats.json"
    assert _last_value(server["args"], "--default-prompt") == "custom task"
    collector = _run(
        tmp_path,
        "record_tools",
        "run_r1pro_screwdriver_rollout.sh",
        "run_r1pro_recap_rollout.sh",
        "--policy-id",
        "custom-policy",
        "--requery-steps",
        "30",
        via=("run_r1pro_native16_rollout.sh",),
        overrides={"PROMPT": "custom task", "ROLLOUT_ROOT": "/custom/data"},
    )
    assert _last_value(collector["args"], "--policy-id") == "custom-policy"
    assert _last_value(collector["args"], "--requery-steps") == "30"
    assert collector["prompt"] == "custom task"
    assert collector["root"] == "/custom/data"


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
        "--requery-steps": "25",
        "--async-prefetch-steps": "15",
        "--rtc-max-inference-delay-steps": "10",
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
    assert "--enable-gripper-stabilizer" not in argv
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


@pytest.mark.parametrize("screwdriver", [False, True])
@pytest.mark.parametrize(
    "switches",
    [
        ["--enable-gripper-stabilizer"],
        ["--disable-gripper-stabilizer"],
        ["--enable-gripper-stabilizer", "--disable-gripper-stabilizer"],
    ],
)
def test_native_launchers_only_forward_explicit_gripper_switches(
    tmp_path, screwdriver, switches
):
    result = _run(
        tmp_path,
        "record_tools",
        (
            "run_r1pro_screwdriver_rollout.sh"
            if screwdriver
            else "run_r1pro_native16_rollout.sh"
        ),
        "run_r1pro_recap_rollout.sh",
        *switches,
        via=("run_r1pro_native16_rollout.sh",) if screwdriver else (),
    )
    forwarded = [
        arg
        for arg in result["args"]
        if arg in {"--enable-gripper-stabilizer", "--disable-gripper-stabilizer"}
    ]
    assert forwarded == switches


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
