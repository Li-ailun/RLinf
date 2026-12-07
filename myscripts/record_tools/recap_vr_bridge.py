#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""ROS 2 bridge for fail-closed R1 Pro RECAP human intervention collection."""

from __future__ import annotations

import contextlib
import dataclasses
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from recap_intervention_core import (
    R1PRO_WAIST_MODE,
    ActionCapture,
    ModeTransition,
    PolicyPublishResult,
    R1ProActionAssembler,
    VRInterventionGate,
    VRInterventionStateMachine,
)


@dataclasses.dataclass(frozen=True)
class R1ProVRRosConfig:
    vr_pose_topic: str = "/vr_pose"
    switch_control_mode_service: str = "/switch_control_mode_vr"
    target_arm_right_topic: str = "/motion_target/target_joint_state_arm_right"
    target_arm_left_topic: str = "/motion_target/target_joint_state_arm_left"
    target_torso_topic: str = "/motion_target/target_joint_state_torso"
    target_gripper_right_topic: str = "/motion_target/target_position_gripper_right"
    target_gripper_left_topic: str = "/motion_target/target_position_gripper_left"
    gripper_target_type: str = "joint_state"
    qos_depth: int = 10
    service_wait_seconds: float = 15.0
    require_switch_service: bool = True
    target_max_age_seconds: float = 0.2
    target_max_skew_seconds: float = 0.1
    action_layout: str = "20d"


@dataclasses.dataclass(frozen=True)
class ModeServiceAcknowledgement:
    use_vr_mode: bool
    accepted: bool
    control_generation: int
    message: str
    timestamp_ns: int


class R1ProRecapVRBridge:
    """Observe the native VR stack, capture intervention_action, and gate policy publishing."""

    def __init__(
        self,
        node: Any,
        *,
        config: R1ProVRRosConfig | None = None,
        transition_callback: Callable[[ModeTransition, int], None] | None = None,
        mode_ack_callback: Callable[[ModeServiceAcknowledgement], None] | None = None,
    ) -> None:
        self.node = node
        self.config = config or R1ProVRRosConfig()
        self.state_machine = VRInterventionStateMachine()
        self.gate = VRInterventionGate(self.state_machine)
        self.action_assembler = R1ProActionAssembler(action_layout=self.config.action_layout)
        self._transition_callback = transition_callback
        self._mode_ack_callback = mode_ack_callback
        self._control_override_lock = threading.RLock()
        self._policy_override_reason: str | None = None
        self._pending_service_future: Any | None = None
        self._pending_service_target: bool | None = None
        self._pending_service_generation: int | None = None
        self._ack_target: bool | None = None
        self._ack_generation: int | None = None
        self._ack_timestamp_ns: int | None = None
        self._subscriptions: list[Any] = []

        if self.config.gripper_target_type not in {"joint_state", "float64"}:
            raise ValueError("gripper_target_type must be 'joint_state' or 'float64'")
        if self.config.qos_depth <= 0:
            raise ValueError("qos_depth must be positive")
        if self.config.target_max_age_seconds <= 0 or self.config.target_max_skew_seconds < 0:
            raise ValueError("target freshness limits are invalid")

        try:
            from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
            from sensor_msgs.msg import JointState
            from std_msgs.msg import Float64
            from teleoperation_msg_ros2.msg import VrPose
            from teleoperation_msg_ros2.srv import SwitchControlModeVR
        except ImportError as exc:
            raise RuntimeError(
                "R1ProRecapVRBridge requires sourced ROS 2 packages: sensor_msgs, std_msgs, teleoperation_msg_ros2"
            ) from exc

        self._joint_state_type = JointState
        self._float64_type = Float64
        # A BEST_EFFORT reader accepts both RELIABLE and BEST_EFFORT writers.
        # VOLATILE avoids replaying durable pre-takeover targets as fresh data.
        # This changes only observation subscriptions, never command publishers.
        self._target_qos = QoSProfile(
            depth=self.config.qos_depth,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._switch_service_type = SwitchControlModeVR
        self._mode_client = node.create_client(SwitchControlModeVR, self.config.switch_control_mode_service)
        if self.config.require_switch_service and not self._mode_client.wait_for_service(
            timeout_sec=self.config.service_wait_seconds
        ):
            raise RuntimeError(f"VR mode service is unavailable: {self.config.switch_control_mode_service}")

        self._subscriptions.append(
            node.create_subscription(VrPose, self.config.vr_pose_topic, self._vr_pose_callback, self.config.qos_depth)
        )
        self._create_target_subscriptions()
        self.node.get_logger().info(
            f"[intervention] layout={self.action_assembler.action_layout}, "
            f"required_components={','.join(self.action_assembler.component_order)}, "
            "target_qos=best_effort/volatile"
        )

    @staticmethod
    def _joint_positions(message: Any, count: int) -> np.ndarray | None:
        values = np.asarray(message.position, dtype=np.float32).reshape(-1)
        return None if values.size < count else values[:count]

    @staticmethod
    def _gripper_value(message: Any, message_type: str) -> np.ndarray | None:
        if message_type == "joint_state":
            values = np.asarray(message.position, dtype=np.float32).reshape(-1)
            return None if values.size < 1 else values[:1]
        return np.asarray([float(message.data)], dtype=np.float32)

    def _subscribe_joint(self, topic: str, name: str, count: int) -> None:
        def callback(message: Any) -> None:
            values = self._joint_positions(message, count)
            if values is None:
                self.node.get_logger().error(f"Ignoring malformed {name} message on {topic}")
                return
            timestamp_ns = time.monotonic_ns()
            with self._control_override_lock:
                snapshot = self.state_machine.snapshot(now_ns=timestamp_ns)
                if not snapshot.signal_fresh or snapshot.mode is None or int(snapshot.mode.value) != 0:
                    return
                if self._policy_override_reason is not None:
                    return
                if self.config.require_switch_service and not (
                    self._ack_target is True and self._ack_generation == int(snapshot.generation)
                ):
                    return
                self.action_assembler.update_target(name, values, timestamp_ns=timestamp_ns)

        self._subscriptions.append(
            self.node.create_subscription(self._joint_state_type, topic, callback, self._target_qos)
        )

    def _subscribe_gripper(self, topic: str, name: str) -> None:
        ros_type = self._joint_state_type if self.config.gripper_target_type == "joint_state" else self._float64_type

        def callback(message: Any) -> None:
            values = self._gripper_value(message, self.config.gripper_target_type)
            if values is None:
                self.node.get_logger().error(f"Ignoring malformed {name} message on {topic}")
                return
            timestamp_ns = time.monotonic_ns()
            with self._control_override_lock:
                snapshot = self.state_machine.snapshot(now_ns=timestamp_ns)
                if not snapshot.signal_fresh or snapshot.mode is None or int(snapshot.mode.value) != 0:
                    return
                if self._policy_override_reason is not None:
                    return
                if self.config.require_switch_service and not (
                    self._ack_target is True and self._ack_generation == int(snapshot.generation)
                ):
                    return
                self.action_assembler.update_target(name, values, timestamp_ns=timestamp_ns)

        self._subscriptions.append(
            self.node.create_subscription(ros_type, topic, callback, self._target_qos)
        )

    def _create_target_subscriptions(self) -> None:
        self._subscribe_joint(self.config.target_arm_right_topic, "right_arm", 7)
        self._subscribe_gripper(self.config.target_gripper_right_topic, "right_gripper")
        self._subscribe_joint(self.config.target_arm_left_topic, "left_arm", 7)
        self._subscribe_gripper(self.config.target_gripper_left_topic, "left_gripper")
        if "torso" in self.action_assembler.component_order:
            self._subscribe_joint(self.config.target_torso_topic, "torso", 4)

    def _desired_service_target(self, snapshot: Any) -> bool | None:
        """Return the hardware control target for the current collector state.

        During an explicit reset override, policy/reset control wins even if the
        headset still reports Mode 0.  Outside that narrow window, the native VR
        control mode remains authoritative.
        """
        if self._policy_override_reason is not None:
            return False
        if snapshot.mode is None:
            return None
        return snapshot.mode.value == 0

    def _vr_pose_callback(self, message: Any) -> None:
        timestamp_ns = time.monotonic_ns()
        reported_mode = int(message.control_mode)
        effective_mode = 2 if reported_mode == R1PRO_WAIST_MODE else reported_mode
        with self._control_override_lock:
            try:
                transition = self.state_machine.update_signal(
                    control_mode=effective_mode,
                    timestamp_ns=timestamp_ns,
                )
            except ValueError as exc:
                self.node.get_logger().error(str(exc))
                return
            snapshot = self.state_machine.snapshot(now_ns=timestamp_ns)
            if transition.changed:
                # Never reuse target messages from the previous controller generation.
                self.action_assembler.clear_targets()
                if self._transition_callback is not None:
                    try:
                        self._transition_callback(transition, snapshot.generation)
                    except Exception as exc:
                        self.node.get_logger().error(f"R1 Pro transition callback failed: {exc!r}")
            desired = self._desired_service_target(snapshot)
            if desired is not None:
                self._ensure_mode_service_target(
                    use_vr_mode=desired,
                    control_generation=snapshot.generation,
                )

    def _ensure_mode_service_target(self, *, use_vr_mode: bool, control_generation: int) -> None:
        if self._ack_target == use_vr_mode and self._ack_generation == control_generation:
            return
        if self._pending_service_future is not None:
            return
        if not self._mode_client.service_is_ready():
            if self.config.require_switch_service:
                self.node.get_logger().error("VR mode service became unavailable")
            return
        request = self._switch_service_type.Request()
        request.use_vr_mode = bool(use_vr_mode)
        future = self._mode_client.call_async(request)
        self._pending_service_future = future
        self._pending_service_target = bool(use_vr_mode)
        self._pending_service_generation = int(control_generation)
        future.add_done_callback(self._mode_service_done)

    def _mode_service_done(self, future: Any) -> None:
        timestamp_ns = time.monotonic_ns()
        with self._control_override_lock:
            target = self._pending_service_target
            generation = self._pending_service_generation
            self._pending_service_future = None
            self._pending_service_target = None
            self._pending_service_generation = None
            try:
                response = future.result()
                success = bool(response is not None and getattr(response, "success", False))
                message = "" if response is None else str(getattr(response, "message", ""))
            except Exception as exc:
                success = False
                message = repr(exc)
                self.node.get_logger().error(f"VR mode switch service failed: {exc!r}")

            if success:
                self._ack_target = target
                self._ack_generation = generation
                self._ack_timestamp_ns = timestamp_ns
                # The intervention cache is intentionally empty at the VR ACK boundary.
                # Therefore the first valid intervention_action can only be assembled
                # from target callbacks observed after the hardware switched to VR control.
                if target is True:
                    self.action_assembler.clear_targets()
                self.node.get_logger().info(f"VR mode switch acknowledged: use_vr_mode={target}")
            else:
                self.node.get_logger().error(
                    f"VR mode switch rejected: use_vr_mode={target}, message={message!r}"
                )

            if self._mode_ack_callback is not None and target is not None and generation is not None:
                self._mode_ack_callback(
                    ModeServiceAcknowledgement(
                        use_vr_mode=target,
                        accepted=success,
                        control_generation=generation,
                        message=message,
                        timestamp_ns=timestamp_ns,
                    )
                )

            snapshot = self.state_machine.snapshot(now_ns=timestamp_ns)
            desired = self._desired_service_target(snapshot)
            if desired is not None and (success or desired != target):
                self._ensure_mode_service_target(
                    use_vr_mode=desired,
                    control_generation=snapshot.generation,
                )

    def is_mode_acknowledged(self, *, use_vr_mode: bool, control_generation: int) -> bool:
        with self._control_override_lock:
            return (
                self._ack_target is bool(use_vr_mode)
                and self._ack_generation == int(control_generation)
                and self._ack_timestamp_ns is not None
            )

    def requested_snapshot(self, *, now_ns: int | None = None) -> Any:
        """Expose the fresh/raw headset request for collector audit labels."""
        return self.state_machine.snapshot(now_ns=now_ns)

    def capture_intervention_action(self, *, now_ns: int | None = None) -> ActionCapture:
        with self._control_override_lock:
            decision = self.gate.decide(now_ns=now_ns)
            if self._policy_override_reason is not None:
                return ActionCapture.invalid("control_override_active", source=self.action_assembler.source)
            if not decision.intervention_active:
                return ActionCapture.invalid("vr_intervention_inactive", source=self.action_assembler.source)
            if self.config.require_switch_service and not self.is_mode_acknowledged(
                use_vr_mode=True,
                control_generation=decision.snapshot.generation,
            ):
                return ActionCapture.invalid("vr_mode_not_acknowledged", source=self.action_assembler.source)
            capture = self.action_assembler.capture_target(
                now_ns=now_ns,
                max_age_seconds=self.config.target_max_age_seconds,
                max_skew_seconds=self.config.target_max_skew_seconds,
            )
            return dataclasses.replace(capture, control_generation=decision.snapshot.generation)

    def publish_policy_action_if_allowed(
        self,
        action: Any,
        publisher: Callable[[np.ndarray], None],
        *,
        expected_control_generation: int | None = None,
        now_ns: int | None = None,
    ) -> PolicyPublishResult:
        with self._control_override_lock:
            decision = self.gate.decide(now_ns=now_ns)
            if (
                expected_control_generation is not None
                and decision.snapshot.generation != int(expected_control_generation)
            ):
                return PolicyPublishResult(
                    False,
                    "stale_policy_control_generation",
                    decision.snapshot,
                )
            if self._policy_override_reason is not None:
                return PolicyPublishResult(
                    False,
                    f"policy_control_overridden:{self._policy_override_reason}",
                    decision.snapshot,
                )
            if self.config.require_switch_service and not self.is_mode_acknowledged(
                use_vr_mode=False,
                control_generation=decision.snapshot.generation,
            ):
                return PolicyPublishResult(False, "policy_mode_not_acknowledged", decision.snapshot)
            return self.gate.publish_policy_action_if_allowed(action, publisher, now_ns=now_ns)

    def begin_policy_control_override(
        self,
        reason: str,
        *,
        allow_from_intervention: bool = False,
        now_ns: int | None = None,
    ) -> PolicyPublishResult:
        """Arm an explicit control override used only for post-episode reset.

        If S/F was pressed while Mode 0 is active, the operator remains in VR
        control while the episode is paused.  Pressing R calls this method with
        ``allow_from_intervention=True``; the bridge then forces
        ``/switch_control_mode_vr`` to policy/reset control and waits for an ACK
        before any reset target is published.
        """
        reason = str(reason).strip()
        if not reason:
            raise ValueError("Policy control override reason must be non-empty")
        with self._control_override_lock:
            decision = self.gate.decide(now_ns=now_ns)
            if not decision.snapshot.signal_fresh:
                return PolicyPublishResult(False, "vr_signal_missing_or_stale", decision.snapshot)
            if self._policy_override_reason is not None:
                return PolicyPublishResult(False, "policy_control_override_already_active", decision.snapshot)
            if decision.intervention_active and not allow_from_intervention:
                return PolicyPublishResult(False, "vr_intervention_active", decision.snapshot)
            if decision.intervention_active and not self.config.require_switch_service:
                return PolicyPublishResult(
                    False,
                    "override_from_intervention_requires_mode_service",
                    decision.snapshot,
                )
            if not decision.intervention_active and not decision.publish_policy_action:
                return PolicyPublishResult(False, decision.blocked_reason, decision.snapshot)

            self._policy_override_reason = reason
            if self.config.require_switch_service:
                self._ensure_mode_service_target(
                    use_vr_mode=False,
                    control_generation=decision.snapshot.generation,
                )
            return PolicyPublishResult(True, None, decision.snapshot)

    def is_control_override_ready(self, reason: str, *, now_ns: int | None = None) -> bool:
        """Return True only when reset commands have exclusive hardware control."""
        with self._control_override_lock:
            decision = self.gate.decide(now_ns=now_ns)
            if self._policy_override_reason != str(reason):
                return False
            if not decision.snapshot.signal_fresh:
                return False
            if self.config.require_switch_service:
                return self.is_mode_acknowledged(
                    use_vr_mode=False,
                    control_generation=decision.snapshot.generation,
                )
            return bool(decision.publish_policy_action)

    def publish_control_override_if_allowed(
        self,
        callback: Callable[[], None],
        *,
        reason: str,
        now_ns: int | None = None,
    ) -> PolicyPublishResult:
        """Publish a reset target only while the explicit override is valid."""
        with self._control_override_lock:
            decision = self.gate.decide(now_ns=now_ns)
            if self._policy_override_reason != reason:
                return PolicyPublishResult(False, "policy_control_override_not_active", decision.snapshot)
            if not decision.snapshot.signal_fresh:
                return PolicyPublishResult(False, "vr_signal_missing_or_stale", decision.snapshot)
            if self.config.require_switch_service:
                if not self.is_mode_acknowledged(
                    use_vr_mode=False,
                    control_generation=decision.snapshot.generation,
                ):
                    return PolicyPublishResult(False, "policy_mode_not_acknowledged", decision.snapshot)
            elif not decision.publish_policy_action:
                return PolicyPublishResult(False, decision.blocked_reason, decision.snapshot)

            # _vr_pose_callback uses the same RLock, so controller generation
            # cannot change while the reset callback publishes one target set.
            callback()
            return PolicyPublishResult(True, None, decision.snapshot)

    def end_policy_control_override(self, reason: str) -> bool:
        with self._control_override_lock:
            if self._policy_override_reason != reason:
                return False
            self._policy_override_reason = None
            snapshot = self.state_machine.snapshot()
            desired = self._desired_service_target(snapshot)
            if desired is not None:
                self._ensure_mode_service_target(
                    use_vr_mode=desired,
                    control_generation=snapshot.generation,
                )
            return True

    def close(self) -> None:
        for subscription in self._subscriptions:
            with contextlib.suppress(Exception):
                self.node.destroy_subscription(subscription)
        self._subscriptions.clear()
