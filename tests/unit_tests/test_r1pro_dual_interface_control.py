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
            info=lambda message: None,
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
