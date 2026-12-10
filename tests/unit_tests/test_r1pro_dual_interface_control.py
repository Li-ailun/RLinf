# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""R1 Pro policy wire and ROS publication tests with no ROS services or network."""

import importlib
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]
_NATIVE_META = {
    "model_type": "openpi_rlinf",
    "physical_action_dim": 16,
    "model_action_dim": 32,
    "action_horizon": 50,
    "action_layout": "r1pro_16d_left_first",
    "dtype": "float32",
}
_LEGACY_META = {
    "model_type": "cfg_model",
    "physical_action_dim": 20,
    "model_action_dim": 32,
    "action_horizon": 50,
}

_ROBOT_STATE = np.array(
    [1, 2, 3, 4, 5, 6, 0, 20, -1, -2, -3, -4, -5, -6, 0, 80, 0.25, 0.5, 0.75, 1],
    dtype=np.float32,
)
_NATIVE_TARGET = np.array(
    [-2, -3, -4, -5, -6, -1, 0, 70, 2, 3, 4, 5, 6, 1, 0, 30],
    dtype=np.float32,
)


class _Publisher:
    def __init__(self):
        self.positions = []

    def publish(self, message):
        self.positions.append(tuple(message.position))


class _FakeNode:
    def __init__(self, name):
        self.publishers = {}
        self.info_messages = []

    def create_subscription(self, *args):
        return None

    def create_publisher(self, message_type, topic, qos):
        publisher = _Publisher()
        self.publishers.setdefault(topic, []).append(publisher)
        return publisher

    def create_timer(self, period, callback):
        return SimpleNamespace(callback=callback)

    def get_clock(self):
        return SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: None))

    def get_logger(self):
        return SimpleNamespace(
            info=self.info_messages.append,
            warn=lambda message: None,
            warning=lambda message: None,
            error=lambda message: None,
        )


class _JointState:
    def __init__(self):
        self.header = SimpleNamespace(stamp=None)
        self.name = []
        self.position = []


class _Transport:
    def __init__(self, metadata, actions=None):
        self.metadata = metadata
        self.actions = np.tile(_NATIVE_TARGET if actions is None else actions, (50, 1))
        self.requests = []

    def get_server_metadata(self):
        return self.metadata

    def infer(self, obs):
        self.requests.append(obs)
        rtc = obs.get("rtc", {})
        return {
            "actions": self.actions,
            "policy_timing": {
                "rtc_enabled": bool(rtc),
                "rtc_prefix_len": rtc.get("prev_chunk_left_over_length", 0),
                "rtc_inference_delay": rtc.get("inference_delay", 0),
                "rtc_execution_horizon": rtc.get("execution_horizon", 0),
            },
            "server_timing": {},
        }


@pytest.fixture
def client_module(monkeypatch):
    for name, attrs in {
        "rclpy": {},
        "rclpy.node": {"Node": _FakeNode},
        "rclpy.qos": {"qos_profile_sensor_data": object()},
        "sensor_msgs": {},
        "sensor_msgs.msg": {"CompressedImage": object, "JointState": _JointState},
        "std_msgs": {},
        "std_msgs.msg": {"Float64": object},
    }.items():
        module = ModuleType(name)
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)

    monkeypatch.syspath_prepend(str(_REPO / "myscripts/inference_tools"))
    with monkeypatch.context() as current:
        module_name = "r1pro_ros_client_node"
        current.delitem(sys.modules, module_name, raising=False)
        try:
            yield importlib.import_module(module_name)
        finally:
            sys.modules.pop(module_name, None)


def _connect(
    monkeypatch, module, transport, *flags, layout=None, client_class=None, **kwargs
):
    monkeypatch.setattr(
        module,
        "websocket_client_policy",
        SimpleNamespace(WebsocketClientPolicy=lambda **connection: transport),
    )
    layout_flags = ["--policy-layout", layout] if layout is not None else []
    monkeypatch.setattr(sys, "argv", ["client", *layout_flags, *flags])
    args, remaining = module.parse_args()
    assert remaining == []
    return (client_class or module.R1ProRosOpenPIClient)(args, **kwargs)


def _set_observation(client, state=_ROBOT_STATE):
    images = [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(3)]
    client.cam_high, client.cam_left_wrist, client.cam_right_wrist = images
    state = state.copy()
    client.right_arm, client.right_gripper = state[:7], state[7]
    client.left_arm, client.left_gripper = state[8:15], state[15]
    client.torso = state[16:]


def _published(client, topic):
    return [
        position
        for publisher in client.publishers.get(topic, [])
        for position in publisher.positions
    ]


def test_cli_accepts_16d_policy_layout(monkeypatch, client_module):
    monkeypatch.setattr(sys, "argv", ["client", "--policy-layout", "16d"])
    args, remaining = client_module.parse_args()
    assert remaining == []
    assert args.policy_layout == "16d"


@pytest.mark.parametrize(
    ("extra_flags", "expected"),
    [
        ([], "hang the wire stripper on the wall hook"),
        (["--policy-layout", "16d"], "stack the plates and cups"),
        (["--policy-layout", "16d", "--prompt", "a custom task"], "a custom task"),
    ],
)
def test_cli_prompt_default_matches_policy_layout(
    monkeypatch, client_module, extra_flags, expected
):
    monkeypatch.setattr(sys, "argv", ["client", *extra_flags])
    args, remaining = client_module.parse_args()
    assert remaining == []
    assert args.prompt == expected


@pytest.mark.parametrize("layout", ["16d", "20d"])
@pytest.mark.parametrize(
    "switches",
    [
        [],
        ["--disable-gripper-stabilizer"],
        ["--enable-gripper-stabilizer", "--disable-gripper-stabilizer"],
    ],
)
def test_gripper_gate_off_publishes_opposite_and_midband_targets_immediately(
    monkeypatch, client_module, layout, switches
):
    transport = _Transport(
        _NATIVE_META if layout == "16d" else _LEGACY_META, actions=_ROBOT_STATE
    )
    client = _connect(
        monkeypatch,
        client_module,
        transport,
        "--execute",
        "--gripper-debounce-steps",
        "7",
        "--gripper-reversal-lock-steps",
        "7",
        *switches,
        layout=layout,
    )
    _set_observation(client)
    obs = client._build_obs()
    for step, (right, left) in enumerate(((80, 0), (0, 80), (40, 40))):
        action = _ROBOT_STATE.copy()
        action[[7, 15]] = [right, left]
        client._publish_one_action(action, obs, 1.0 + step / 15)

    assert _published(client, client.args.topic_target_gripper_right) == [
        (80,),
        (0,),
        (40,),
    ]
    assert _published(client, client.args.topic_target_gripper_left) == [
        (0,),
        (80,),
        (40,),
    ]
    assert not client.gripper_stabilizer_enabled
    assert any("[gripper-stabilizer] DISABLED" in msg for msg in client.info_messages)


@pytest.mark.parametrize("layout", ["16d", "20d"])
@pytest.mark.parametrize(
    "switches",
    [
        ["--enable-gripper-stabilizer"],
        ["--disable-gripper-stabilizer", "--enable-gripper-stabilizer"],
    ],
)
def test_explicit_gripper_gate_confirms_seven_frames_then_locks_reversal(
    monkeypatch, client_module, layout, switches
):
    transport = _Transport(
        _NATIVE_META if layout == "16d" else _LEGACY_META, actions=_ROBOT_STATE
    )
    client = _connect(
        monkeypatch,
        client_module,
        transport,
        "--execute",
        "--gripper-debounce-steps",
        "7",
        "--gripper-reversal-lock-steps",
        "7",
        *switches,
        layout=layout,
    )
    _set_observation(client)
    obs = client._build_obs()
    action = _ROBOT_STATE.copy()
    action[[7, 15]] = [80, 0]
    for step in range(7):
        client._publish_one_action(action, obs, 1.0 + step / 15)
    action[[7, 15]] = [0, 80]
    for step in range(7, 21):
        client._publish_one_action(action, obs, 1.0 + step / 15)

    assert _published(client, client.args.topic_target_gripper_right) == (
        [(20,)] * 6 + [(80,)] * 14 + [(0,)]
    )
    assert _published(client, client.args.topic_target_gripper_left) == (
        [(80,)] * 6 + [(0,)] * 14 + [(80,)]
    )
    assert client.gripper_stabilizer_enabled
    assert any("[gripper-stabilizer] ENABLED" in msg for msg in client.info_messages)


@pytest.mark.parametrize(
    ("flags", "abs_clip", "step_limit"),
    [
        ([], True, False),
        (["--disable-abs-clip"], False, False),
        (["--enable-step-limit"], True, True),
    ],
)
def test_disabled_gate_reports_actual_safety_settings(
    monkeypatch, client_module, flags, abs_clip, step_limit
):
    client = _connect(
        monkeypatch,
        client_module,
        _Transport(_NATIVE_META),
        "--disable-gripper-stabilizer",
        *flags,
        layout="16d",
    )
    message = next(
        msg for msg in client.info_messages if "[gripper-stabilizer] DISABLED" in msg
    )
    assert f"configured_abs_clip={abs_clip}" in message
    assert f"configured_step_limit={step_limit}" in message


def test_sync_16d_sends_left_first_wire_state_and_publishes_arms_only(
    monkeypatch, client_module
):
    transport = _Transport(_NATIVE_META)
    client = _connect(
        monkeypatch, client_module, transport, "--execute", "--sync-infer", layout="16d"
    )
    _set_observation(client)
    client._control_timer()

    np.testing.assert_array_equal(
        transport.requests[0]["state"],
        [-1, -2, -3, -4, -5, -6, 0, 80, 1, 2, 3, 4, 5, 6, 0, 20],
    )
    assert "rtc" not in transport.requests[0]
    np.testing.assert_array_equal(
        client.action_chunk_raw[0],
        [2, 3, 4, 5, 6, 1, 0, 30, -2, -3, -4, -5, -6, -1, 0, 70, 0.25, 0.5, 0.75, 1],
    )
    assert _published(client, client.args.topic_target_arm_right) == [
        (2, 3, 4, 5, 6, 1, 0)
    ]
    assert _published(client, client.args.topic_target_arm_left) == [
        (-2, -3, -4, -5, -6, -1, 0)
    ]
    assert _published(client, client.args.topic_target_gripper_right) == [(30,)]
    assert _published(client, client.args.topic_target_gripper_left) == [(70,)]
    assert client.args.topic_target_torso not in client.publishers


def test_background_16d_rtc_projects_absolute_tail_without_mutating_it(
    monkeypatch, client_module
):
    transport = _Transport(_NATIVE_META)
    client = _connect(monkeypatch, client_module, transport, layout="16d")
    _set_observation(client)
    obs = client._build_obs()
    internal_chunk = np.stack([_ROBOT_STATE, _ROBOT_STATE + 2, _ROBOT_STATE + 3])
    client.action_chunk_raw = internal_chunk.copy()
    client.action_index = 1
    query = client._obs_with_rtc(obs, "prefetch_at_1")
    client._async_query_worker(1, query, "prefetch_at_1", 1)

    wire_obs = transport.requests[0]
    wire_tail = wire_obs["rtc"]["prev_chunk_left_over"]
    np.testing.assert_array_equal(
        wire_tail,
        [
            [1, 0, -1, -2, -3, -4, 2, 82, 3, 4, 5, 6, 7, 8, 2, 22],
            [2, 1, 0, -1, -2, -3, 3, 83, 4, 5, 6, 7, 8, 9, 3, 23],
        ],
    )
    assert wire_obs["rtc"]["prev_chunk_left_over_length"] == 2
    assert not np.shares_memory(wire_obs["state"], query["state"])
    assert not np.shares_memory(wire_tail, query["rtc"]["prev_chunk_left_over"])
    np.testing.assert_array_equal(query["state"], _ROBOT_STATE)
    np.testing.assert_array_equal(
        query["rtc"]["prev_chunk_left_over"], internal_chunk[1:]
    )
    np.testing.assert_array_equal(client.action_chunk_raw, internal_chunk)
    assert client.async_next_chunk.shape == (50, 20)


@pytest.mark.parametrize(
    ("layout", "metadata"),
    [
        ("16d", {**_NATIVE_META, "action_layout": "r1pro_20d_right_first"}),
        ("16d", _LEGACY_META),
        ("20d", {**_LEGACY_META, "action_layout": "r1pro_16d_left_first"}),
    ],
)
def test_conflicting_metadata_fails_before_creating_ros_io(
    monkeypatch, client_module, layout, metadata
):
    def create_publisher(*args):
        pytest.fail("ROS I/O created with incompatible policy metadata")

    monkeypatch.setattr(_FakeNode, "create_publisher", create_publisher)
    with pytest.raises(ValueError):
        _connect(monkeypatch, client_module, _Transport(metadata), layout=layout)


def test_16d_rejects_fixed_torso_option(monkeypatch, client_module):
    with pytest.raises(ValueError, match="force-fixed-torso-target"):
        _connect(
            monkeypatch,
            client_module,
            _Transport(_NATIVE_META),
            "--force-fixed-torso-target",
            layout="16d",
        )


def test_16d_rejects_20d_actions_from_a_server_with_native_metadata(
    monkeypatch, client_module
):
    transport = _Transport(_NATIVE_META, actions=_ROBOT_STATE)
    client = _connect(
        monkeypatch, client_module, transport, "--execute", "--sync-infer", layout="16d"
    )
    _set_observation(client)
    client._control_timer()
    assert len(transport.requests) == 1
    assert _published(client, client.args.topic_target_arm_right) == []


def test_default_20d_preserves_legacy_handshake_and_torso_publication(
    monkeypatch, client_module
):
    target = _ROBOT_STATE.copy()
    target[16:] = [-0.25, -0.5, -0.75, -1]
    transport = _Transport(_LEGACY_META, actions=target)
    client = _connect(
        monkeypatch, client_module, transport, "--execute", "--sync-infer"
    )
    _set_observation(client)
    client._control_timer()
    np.testing.assert_array_equal(transport.requests[0]["state"], _ROBOT_STATE)
    assert _published(client, client.args.topic_target_torso) == [
        (-0.25, -0.5, -0.75, -1)
    ]


def test_16d_exhausted_chunk_hold_does_not_publish_torso(monkeypatch, client_module):
    client = _connect(
        monkeypatch, client_module, _Transport(_NATIVE_META), "--execute", layout="16d"
    )
    _set_observation(client)
    client.action_chunk_raw = _ROBOT_STATE[None, :].copy()
    client.action_index = 1
    client.last_safe_action20 = _ROBOT_STATE.copy()
    client.async_inflight = True
    client._control_timer()

    assert _published(client, client.args.topic_target_arm_right) == [
        (1, 2, 3, 4, 5, 6, 0)
    ]
    assert _published(client, client.args.topic_target_torso) == []


def test_16d_does_not_generate_a_behavior_tick_with_invalid_audit_feedback(
    monkeypatch, client_module
):
    client = _connect(
        monkeypatch, client_module, _Transport(_NATIVE_META), "--execute", layout="16d"
    )
    _set_observation(client)
    client.action_chunk_raw = _ROBOT_STATE[None, :].copy()
    client.torso[0] = np.nan
    client._control_timer()

    assert _published(client, client.args.topic_target_arm_right) == []
    assert client.action_index == 0


@pytest.mark.parametrize("joint_index", [0, 7, 8, 15])
def test_16d_rejects_corrupt_arm_or_gripper_feedback_midchunk(
    monkeypatch, client_module, tmp_path, joint_index
):
    client = _connect(
        monkeypatch,
        client_module,
        _Transport(_NATIVE_META),
        "--execute",
        "--sync-infer",
        "--enable-step-limit",
        "--disable-publish-smoothing",
        "--record-debug",
        "--record-dir",
        str(tmp_path),
        layout="16d",
    )
    _set_observation(client)
    try:
        client._control_timer()
        corrupt_state = _ROBOT_STATE.copy()
        corrupt_state[joint_index] = np.nan
        _set_observation(client, corrupt_state)
        client._control_timer()

        assert len(_published(client, client.args.topic_target_arm_right)) == 1
        assert client.action_index == 1
        records = [
            json.loads(line)
            for line in (tmp_path / "records.jsonl").read_text().splitlines()
        ]
        assert sum(record["type"] == "control_step" for record in records) == 1
    finally:
        client.record_writer.close()


def test_16d_rejects_nonfinite_sanitized_action_before_recording(
    monkeypatch, client_module, tmp_path
):
    client = _connect(
        monkeypatch,
        client_module,
        _Transport(_NATIVE_META),
        "--execute",
        "--enable-step-limit",
        "--record-debug",
        "--record-dir",
        str(tmp_path),
        layout="16d",
    )
    state = _ROBOT_STATE.copy()
    state[0] = np.nan
    _set_observation(client, state)
    try:
        client._publish_one_action(_ROBOT_STATE.copy(), client._build_obs(), 0.0)

        assert _published(client, client.args.topic_target_arm_right) == []
        assert (tmp_path / "records.jsonl").read_text() == ""
    finally:
        client.record_writer.close()


def test_16d_direct_publish_validates_whole_vector_before_first_ros_command(
    monkeypatch, client_module
):
    client = _connect(
        monkeypatch,
        client_module,
        _Transport(_NATIVE_META),
        "--execute",
        layout="16d",
    )
    _set_observation(client)
    action = _ROBOT_STATE.copy()
    action[15] = np.inf

    with pytest.raises(ValueError, match="nonfinite"):
        client._publish_action20(action)
    assert all(
        not publisher.positions
        for group in client.publishers.values()
        for publisher in group
    )


@pytest.fixture
def rollout_module(monkeypatch):
    monkeypatch.syspath_prepend(str(_REPO / "myscripts/record_tools"))
    module = importlib.import_module("r1pro_recap_rollout_node")

    # Keep the real keyboard state machine, writer and collector. The bridge
    # boundary stands in for a fresh, acknowledged policy-mode ROS service.
    snapshot = SimpleNamespace(
        mode=SimpleNamespace(value=2), generation=1, signal_fresh=True
    )

    class FakeBridge:
        def __init__(self, node, **kwargs):
            self.config = kwargs["config"]
            self.gate = SimpleNamespace(
                decide=lambda **kwargs: SimpleNamespace(
                    snapshot=snapshot,
                    intervention_active=False,
                    publish_policy_action=True,
                )
            )

        def requested_snapshot(self, *, now_ns):
            return snapshot

        def is_mode_acknowledged(self, *, use_vr_mode, control_generation):
            return not use_vr_mode and control_generation == 1

        def publish_policy_action_if_allowed(
            self, action, publish, *, expected_control_generation
        ):
            assert expected_control_generation == 1
            publish(action)
            return SimpleNamespace(published=True)

    monkeypatch.setattr(module, "R1ProRecapVRBridge", FakeBridge)
    monkeypatch.setattr(
        module,
        "TerminalKeyReader",
        lambda: SimpleNamespace(start=lambda: None, poll=lambda: []),
    )
    return module


@pytest.fixture
def make_rollout_client(monkeypatch, client_module, rollout_module, tmp_path):
    def factory(transport, *flags):
        client = _connect(
            monkeypatch,
            client_module,
            transport,
            *flags,
            layout="16d",
            client_class=rollout_module._make_rollout_client_class(client_module),
            rollout_root=tmp_path,
            reset_duration_sec=0.1,
            round_id=1,
            policy_id="native",
            mode_service_wait_seconds=0.1,
            allow_missing_mode_service=False,
            vr_target_max_age_sec=0.2,
            vr_target_max_skew_sec=0.1,
        )
        _set_observation(client)
        return client

    return factory


def test_16d_rollout_records_current_torso_feedback_as_audit_only(make_rollout_client):
    client = make_rollout_client(_Transport(_NATIVE_META), "--execute", "--sync-infer")
    try:
        client._handle_control_event(client.episode_controller.handle_key("\n"))
        # The preceding policy request captured 0.25, 0.50, 0.75, 1.0 as its
        # expanded audit placeholder for every frame in this chunk.
        client.action_chunk_raw = np.tile(
            [
                2,
                3,
                4,
                5,
                6,
                1,
                0,
                30,
                -2,
                -3,
                -4,
                -5,
                -6,
                -1,
                0,
                70,
                0.25,
                0.5,
                0.75,
                1,
            ],
            (50, 1),
        ).astype(np.float32)
        client._control_timer()
        client.torso = np.array([2, 3, 4, 5], dtype=np.float32)
        client._control_timer()
        client._handle_control_event(client.episode_controller.handle_key("s"))
        episode_dir = client.episode_writer.finalize_accept(outcome="success")
        frames = [
            json.loads(line)
            for line in (episode_dir / "frames.jsonl").read_text().splitlines()
        ]
        assert len(frames) == 2
        for key in ("state20", "action20", "raw_action20"):
            assert frames[1][key][16:] == [2, 3, 4, 5]
        assert frames[1]["action20"][0:8] == [2, 3, 4, 5, 6, 1, 0, 30]
        metadata = json.loads((episode_dir / "manifest.json").read_text())["metadata"]
        assert metadata["policy_action_layout"] == "r1pro_16d_left_first"
        assert metadata["policy_action_dim"] == 16
        assert metadata["policy_torso_commanded"] is False
        assert metadata["raw_action_layout"] == "r1pro_20d_right_first"

        # This path publishes a separate hold with the same gated base
        # publisher, not the ordinary per-step safety/recording function.
        client._enter_emergency_stop("test")
        assert len(_published(client, client.args.topic_target_arm_right)) == 3
        assert _published(client, client.args.topic_target_torso) == []
    finally:
        client.episode_writer.close()


def test_16d_rollout_discards_previous_generation_and_skips_first_handback_rtc(
    make_rollout_client,
):
    transport = _Transport(_NATIVE_META)
    client = make_rollout_client(transport)
    client.async_started_count = 1
    previous_obs = client._build_obs()

    client._on_mode_transition(
        SimpleNamespace(takeover_started=True, takeover_ended=False), 2
    )
    client._on_mode_transition(
        SimpleNamespace(takeover_started=False, takeover_ended=True), 3
    )
    client._async_query_worker(1, previous_obs, "prefetch_at_16", 16)
    assert not client._promote_async_chunk_if_ready("initial")

    client.left_gripper = 95.0
    handback_obs = client._build_obs()
    client._async_query_worker(
        2, client._obs_with_rtc(handback_obs, "initial"), "initial", 0
    )
    assert client._promote_async_chunk_if_ready("initial")
    client.action_index = 16
    client._async_query_worker(
        3, client._obs_with_rtc(handback_obs, "prefetch_at_16"), "prefetch_at_16", 16
    )
    assert transport.requests[1]["state"][7] == 95.0
    assert "rtc" not in transport.requests[2]


def test_native_vr_capture_is_recorded_and_exported_without_waist_targets(
    make_rollout_client, tmp_path
):
    import pyarrow.parquet as pq
    from recap_intervention_core import R1ProActionAssembler

    from myscripts.record_tools import finalize_lerobot_dataset as finalizer

    client = make_rollout_client(_Transport(_NATIVE_META), "--execute", "--sync-infer")
    try:
        client.cam_high = np.zeros((9, 16, 3), dtype=np.uint8)
        client.cam_left_wrist = np.zeros((12, 16, 3), dtype=np.uint8)
        client.cam_right_wrist = np.zeros((12, 16, 3), dtype=np.uint8)
        assert client.bridge.config.action_layout == "r1pro_16d_left_first"
        client._handle_control_event(client.episode_controller.handle_key("\n"))
        client._control_timer()
        now = client._current_tick_monotonic_ns + 66_666_667
        assembler = R1ProActionAssembler(
            action_layout=client.bridge.config.action_layout
        )
        for name, values in {
            "left_arm": [11, 12, 13, 14, 15, 16, 17],
            "left_gripper": [90],
            "right_arm": [1, 2, 3, 4, 5, 6, 7],
            "right_gripper": [80],
        }.items():
            assembler.update_target(name, values, timestamp_ns=now - 1_000_000)
        from dataclasses import replace

        capture = replace(assembler.capture_target(now_ns=now), control_generation=2)
        client.bridge.capture_intervention_action = lambda **kwargs: capture
        client._current_control_tick_index = 1
        client._current_tick_monotonic_ns = now
        client._current_tick_wall_ns += 66_666_667
        assert client._record_intervention_cycle(
            now_ns=now, control_generation=2, requested_control_mode=0
        )
        client._handle_control_event(client.episode_controller.handle_key("s"))
        episode_dir = client.episode_writer.finalize_accept(outcome="success")
        manifest = json.loads((episode_dir / "manifest.json").read_text())
        assert (
            manifest["metadata"]["intervention_action_layout"] == "r1pro_16d_left_first"
        )
        assert manifest["metadata"]["intervention_torso_audit"] == "feedback_only"
        frame = json.loads(
            (episode_dir / "interventions/segment_000/frames.jsonl").read_text()
        )
        assert frame["intervention_action20"] == [
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            80,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            90,
            0.25,
            0.5,
            0.75,
            1,
        ]
        assert frame["intervention_flag"] is True
        # Export must not turn native audit waist into target dimensions.
        with pytest.raises(ValueError, match="16[Dd].*20[Dd]"):
            finalizer.convert_dataset(
                tmp_path / "accepted", tmp_path / "wrong20", "test/wrong"
            )
        assert finalizer.convert_dataset(
            tmp_path / "accepted",
            tmp_path / "lerobot",
            "test/native_vr",
            action_layout="16d",
            image_writer_threads=0,
        ) == (1, 2)
        rows = pq.read_table(
            next((tmp_path / "lerobot/data").rglob("*.parquet"))
        ).to_pylist()
        assert rows[1]["action"] == [
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            90,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            80,
        ]
        assert len(rows[1]["observation.state"]) == 16
        assert rows[1]["intervention_flag"] is True
        assert rows[1]["is_success"] is True
        assert rows[1]["done"] is True
    finally:
        client.episode_writer.close()


def test_vr_invalid_capture_logs_reason_without_recording_or_log_flood(
    make_rollout_client,
):
    from recap_intervention_core import ActionCapture

    client = make_rollout_client(_Transport(_NATIVE_META))
    client.bridge.capture_intervention_action = lambda **kwargs: ActionCapture.invalid(
        "missing_components:right_arm", source="vr_target16"
    )
    messages = []
    client.get_logger = lambda: SimpleNamespace(warning=messages.append)
    for now in (1_000_000_000, 1_010_000_000, 3_000_000_000):
        assert not client._record_intervention_cycle(
            now_ns=now, control_generation=2, requested_control_mode=0
        )
    assert len(messages) == 2
    assert all("missing_components:right_arm" in text for text in messages)
    assert client.episode_writer.timeline_frame_count == 0


@pytest.mark.parametrize("screwdriver", [False, True])
def test_native_launch_profile_prefetches_at_15_and_promotes_at_25(
    monkeypatch, client_module, tmp_path, screwdriver
):
    from test_r1pro_dual_interface_launchers import _last_value, _run

    profile = (
        "run_r1pro_screwdriver_rollout.sh"
        if screwdriver
        else "run_r1pro_native16_rollout.sh"
    )
    launch = _run(
        tmp_path,
        "record_tools",
        profile,
        "run_r1pro_recap_rollout.sh",
        "--round-id",
        "1",
        via=("run_r1pro_native16_rollout.sh",) if screwdriver else (),
    )
    flags = []
    for flag in (
        "--requery-steps",
        "--async-prefetch-steps",
        "--rtc-max-inference-delay-steps",
        "--rtc-execution-horizon",
    ):
        flags.extend((flag, _last_value(launch["args"], flag)))
    transport = _Transport(_NATIVE_META)
    client = _connect(
        monkeypatch,
        client_module,
        transport,
        *flags,
        "--execute",
        "--disable-action-smoothing",
        "--disable-publish-smoothing",
        layout="16d",
    )
    _set_observation(client)
    obs = client._build_obs()
    client.action_chunk_raw = np.tile(_ROBOT_STATE, (50, 1))
    client.rtc_latency_max_ms = 527.0
    scheduled = []

    # Replace only thread dispatch; run the real worker explicitly when the
    # simulated response arrives, keeping request/queue/promotion logic real.
    def thread(*, target, args, daemon):
        return SimpleNamespace(start=lambda: scheduled.append((target, args)))

    monkeypatch.setattr(client_module.threading, "Thread", thread)
    client.action_index = 14
    client._control_timer_async(obs, 1.0)
    assert scheduled == []
    client._control_timer_async(obs, 1.0 + 1 / 15)
    assert len(scheduled) == 1
    worker, worker_args = scheduled[0]
    assert worker_args[2:] == ("prefetch_at_15", 15)
    assert worker_args[1]["rtc"]["inference_delay"] == 10
    assert worker_args[1]["rtc"]["execution_horizon"] == 10
    worker(*worker_args)
    client.action_index = 24
    client._control_timer_async(obs, 1.0 + 10 / 15)
    assert client.async_switched_count == 0
    assert client.action_index == 25
    client._control_timer_async(obs, 1.0 + 11 / 15)
    assert client.async_switched_count == 1
    assert client.action_chunk_raw.shape == (40, 20)  # Discard elapsed 25-15=10.
    assert client.action_index == 1
    assert len(scheduled) == 1
    assert client.args.topic_target_torso not in client.publishers
