# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""VR target layout and ownership tests; no ROS process or service is started."""

import importlib
import subprocess
import sys
from enum import IntEnum
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "myscripts/record_tools"))
from recap_intervention_core import R1ProActionAssembler  # noqa: E402


@pytest.mark.parametrize(
    "module", ["recap_intervention_core", "r1pro_recap_rollout_node"]
)
def test_ros_collector_import_does_not_load_training_dependencies(module):
    toolkit = Path(__file__).resolve().parents[2] / "myscripts/record_tools"
    # Separate interpreter prevents previously imported training modules from
    # masking accidental coupling to the Python 3.11 server environment.
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            f"""
import importlib.abc
import sys
class NoTraining(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('rlinf', 'torch', 'omegaconf'):
            raise ImportError('training dependency imported into ROS: ' + fullname)
sys.meta_path.insert(0, NoTraining())
sys.path.insert(0, {str(toolkit)!r})
__import__({module!r})
""",
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr


def test_vr_config_preserves_positional_topic_argument(bridge_runtime):
    module, Node, _, _ = bridge_runtime
    node = Node()
    bridge = module.R1ProRecapVRBridge(
        node, config=module.R1ProVRRosConfig("/custom/vr_pose")
    )
    assert "/custom/vr_pose" in node.subscriptions
    assert bridge.action_assembler.action_dim == 20


def _arms(assembler, timestamp_ns=1_000_000_000):
    for name, values in {
        "right_arm": [1, 2, 3, 4, 5, 6, 7],
        "right_gripper": [80],
        "left_arm": [11, 12, 13, 14, 15, 16, 17],
        "left_gripper": [90],
    }.items():
        assembler.update_target(name, values, timestamp_ns=timestamp_ns)


def test_native_capture_does_not_require_torso_and_is_left_first():
    assembler = R1ProActionAssembler(action_layout="16d")
    _arms(assembler)
    capture = assembler.capture_target(now_ns=1_010_000_000)
    assert capture.valid and capture.strict_training_valid
    assert capture.source == "vr_target16"
    assert "torso" not in capture.component_timestamps_ns
    np.testing.assert_array_equal(
        capture.values, [11, 12, 13, 14, 15, 16, 17, 90, 1, 2, 3, 4, 5, 6, 7, 80]
    )
    assembler.update_target("torso", [1, 2, 3, 4], timestamp_ns=0)
    assert assembler.capture_target(now_ns=1_010_000_000).valid


def test_default_20d_requires_fresh_torso_and_stays_right_first():
    assembler = R1ProActionAssembler()
    _arms(assembler)
    assert (
        assembler.capture_target(now_ns=1_010_000_000).reason
        == "missing_components:torso"
    )
    assembler.update_target("torso", [21, 22, 23, 24], timestamp_ns=0)
    assert not assembler.capture_target(now_ns=1_010_000_000).valid
    assembler.update_target("torso", [21, 22, 23, 24], timestamp_ns=1_000_000_000)
    capture = assembler.capture_target(now_ns=1_010_000_000)
    assert capture.valid and capture.source == "vr_target20"
    np.testing.assert_array_equal(
        capture.values,
        [1, 2, 3, 4, 5, 6, 7, 80, 11, 12, 13, 14, 15, 16, 17, 90, 21, 22, 23, 24],
    )


@pytest.mark.parametrize("layout", ["16d", "20d"])
def test_capture_retains_component_freshness_and_skew_checks(layout):
    assembler = R1ProActionAssembler(action_layout=layout)
    _arms(assembler)
    assembler.update_target("torso", [0, 0, 0, 0], timestamp_ns=1_000_000_000)
    assert "stale_components" in assembler.capture_target(now_ns=1_300_000_000).reason
    assembler.update_target("left_arm", range(7), timestamp_ns=1_150_000_000)
    assert (
        "unsynchronized_components"
        in assembler.capture_target(now_ns=1_160_000_000).reason
    )
    with pytest.raises(ValueError, match="NaN or Inf"):
        assembler.update_target("left_gripper", [float("nan")])
    assembler.clear_targets()
    assert "missing_components" in assembler.capture_target(now_ns=1_160_000_000).reason


@pytest.fixture
def bridge_runtime(monkeypatch):
    # Only ROS transport types are replaced. The bridge, ACK state machine,
    # callbacks and target assembler below are real production code.
    class Reliability(IntEnum):
        RELIABLE = 1
        BEST_EFFORT = 2

    class Durability(IntEnum):
        VOLATILE = 2

    class QoS:
        def __init__(self, *, depth, reliability, durability):
            self.depth, self.reliability, self.durability = (
                depth,
                reliability,
                durability,
            )

    for name, attrs in {
        "rclpy": {},
        "rclpy.qos": {
            "QoSProfile": QoS,
            "ReliabilityPolicy": Reliability,
            "DurabilityPolicy": Durability,
        },
        "sensor_msgs": {},
        "sensor_msgs.msg": {"JointState": object},
        "std_msgs": {},
        "std_msgs.msg": {"Float64": object},
        "teleoperation_msg_ros2": {},
        "teleoperation_msg_ros2.msg": {"VrPose": object},
        "teleoperation_msg_ros2.srv": {
            "SwitchControlModeVR": SimpleNamespace(Request=SimpleNamespace)
        },
    }.items():
        module = ModuleType(name)
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)

    class Future:
        def add_done_callback(self, callback):
            self.callback = callback

        def result(self):
            return SimpleNamespace(success=True, message="ok")

    class Node:
        def __init__(self):
            self.subscriptions = {}
            self.futures = []

        def create_subscription(self, msg_type, topic, callback, qos):
            self.subscriptions[topic] = (callback, qos)
            return topic

        def create_client(self, *args):
            def call_async(request):
                future = Future()
                self.futures.append(future)
                return future

            return SimpleNamespace(
                wait_for_service=lambda **kwargs: True,
                service_is_ready=lambda: True,
                call_async=call_async,
            )

        def get_logger(self):
            return SimpleNamespace(
                info=lambda message: None, error=lambda message: None
            )

    module = importlib.import_module("recap_vr_bridge")
    monkeypatch.setattr(module.time, "monotonic_ns", lambda: 1_000_000_000)
    return module, Node, Reliability, Durability


@pytest.mark.parametrize("layout", ["16d", "20d"])
def test_bridge_layout_qos_and_post_ack_generation_capture(bridge_runtime, layout):
    module, Node, Reliability, Durability = bridge_runtime
    node = Node()
    config = module.R1ProVRRosConfig(action_layout=layout)
    bridge = module.R1ProRecapVRBridge(node, config=config)
    assert (config.target_torso_topic in node.subscriptions) is (layout == "20d")
    for topic, (_, qos) in node.subscriptions.items():
        if topic != config.vr_pose_topic:
            assert qos.reliability == Reliability.BEST_EFFORT
            assert qos.durability == Durability.VOLATILE

    def feed_targets():
        for topic, values in {
            config.target_arm_right_topic: [1] * 7,
            config.target_arm_left_topic: [2] * 7,
            config.target_gripper_right_topic: [80],
            config.target_gripper_left_topic: [90],
        }.items():
            node.subscriptions[topic][0](SimpleNamespace(position=values))

    node.subscriptions[config.vr_pose_topic][0](SimpleNamespace(control_mode=0))
    feed_targets()
    assert bridge.capture_intervention_action().reason == "vr_mode_not_acknowledged"
    node.futures[-1].callback(node.futures[-1])
    assert not bridge.capture_intervention_action().valid  # Pre-ACK targets discarded.
    feed_targets()
    capture = bridge.capture_intervention_action()
    if layout == "20d":
        assert capture.reason == "missing_components:torso"
        node.subscriptions[config.target_torso_topic][0](
            SimpleNamespace(position=[3] * 4)
        )
        capture = bridge.capture_intervention_action()
    assert capture.valid and capture.strict_training_valid
    assert capture.values.shape == ((16,) if layout == "16d" else (20,))
    assert capture.control_generation == 1
    node.subscriptions[config.vr_pose_topic][0](SimpleNamespace(control_mode=2))
    node.futures[-1].callback(node.futures[-1])
    node.subscriptions[config.vr_pose_topic][0](SimpleNamespace(control_mode=0))
    node.futures[-1].callback(node.futures[-1])
    assert (
        not bridge.capture_intervention_action().valid
    )  # No previous-generation reuse.
