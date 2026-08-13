#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""R1 Pro ROS rollout client with RTC and operator episode classification."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

_TOOLKIT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_TOOLKIT_DIR))

from episode_staging_writer import (  # noqa: E402
    EpisodeStagingWriter,
    ensure_round_manifest,
    recover_partial_episodes,
)
from keyboard_episode_controller import (  # noqa: E402
    ControlAction,
    EpisodeKeyboardController,
    EpisodePhase,
    TerminalKeyReader,
)


def _load_openpi_client_module(openpi_root: Path):
    server_dir = openpi_root / "myscripts/server"
    client_package = openpi_root / "packages/openpi-client/src"
    if not (server_dir / "r1pro_ros_client_node.py").is_file():
        raise FileNotFoundError(f"R1 Pro ROS client not found under {server_dir}")
    sys.path.insert(0, str(server_dir))
    sys.path.insert(0, str(client_package))
    import r1pro_ros_client_node

    return r1pro_ros_client_node


def _parse_rollout_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--openpi-root",
        type=Path,
        default=Path(os.environ.get("OPENPI_ROOT", "/home/lixiang/PROJECT/openpi")),
    )
    parser.add_argument(
        "--rollout-root",
        type=Path,
        default=Path("/home/lixiang/PROJECT/RLinf/rollouts/r1pro_recap"),
    )
    parser.add_argument(
        "--reset-duration-sec",
        type=float,
        default=3.0,
        help="Minimum physical dual-arm reset duration before the next episode.",
    )
    parser.add_argument(
        "--round-id",
        type=int,
        required=True,
        help="Positive RECAP rollout round ID; data is isolated under round_XXX.",
    )
    parser.add_argument(
        "--policy-id",
        required=True,
        help="Human-readable policy identifier, e.g. pi05_r1pro_finetune_2500 or cfg_v1.",
    )
    rollout_args, remaining = parser.parse_known_args()
    return rollout_args, remaining


def _parse_base_args(module, remaining: list[str]):
    """Parse OpenPI arguments and separate ROS-specific arguments."""
    original = sys.argv
    try:
        sys.argv = [original[0], *remaining]
        parsed = module.parse_args()
    finally:
        sys.argv = original
    if isinstance(parsed, tuple) and len(parsed) == 2:
        return parsed[0], parsed[1]
    return parsed, []


RESET_ARM_POSITIONS = (0.25, 0.0, 0.0, -2.018, 0.0, 0.0, 0.0)
RESET_LEFT_ARM_NAMES = (
    "left_arm_joint1",
    "left_arm_joint2",
    "left_arm_joint3",
    "left_arm_joint4",
    "left_arm_joint5",
    "left_arm_joint6",
    "left_arm_joint7",
)
RESET_RIGHT_ARM_NAMES = (
    "right_arm_joint1",
    "right_arm_joint2",
    "right_arm_joint3",
    "right_arm_joint4",
    "right_arm_joint5",
    "right_arm_joint6",
    "right_arm_joint7",
)


def _make_rollout_client_class(base_module):
    class R1ProRecapRolloutClient(base_module.R1ProRosOpenPIClient):
        """Add classified episode recording around the validated OpenPI client."""

        def __init__(
            self,
            args,
            *,
            rollout_root: Path,
            reset_duration_sec: float,
            round_id: int,
            policy_id: str,
        ):
            super().__init__(args)
            self._round_id = int(round_id)
            self._policy_id = str(policy_id).strip()
            round_manifest = ensure_round_manifest(
                rollout_root,
                round_id=self._round_id,
                policy_id=self._policy_id,
                prompt=self.prompt,
            )
            recovered = recover_partial_episodes(rollout_root)
            if recovered:
                self.get_logger().warn(
                    f"Recovered {len(recovered)} incomplete episodes as discarded"
                )
            self.episode_writer = EpisodeStagingWriter(rollout_root)
            self.episode_controller = EpisodeKeyboardController()
            self.key_reader = TerminalKeyReader()
            self.key_reader.start()
            self._minimum_valid_request_id = 1
            self._shutdown_started = False
            self._last_step_record = None
            self._reset_duration_sec = max(float(reset_duration_sec), 0.0)
            self._reset_deadline = None
            self._reset_status_logged = False
            self.get_logger().info(
                f"[round] round_{self._round_id:03d}, policy={self._policy_id}, "
                f"root={rollout_root}, manifest={round_manifest}"
            )
            self.get_logger().info(
                "Episode keys: [Enter/Space] start, [S] success, [F] failure, "
                "[D] discard, [Esc] emergency stop, [R] reset arms, [Q] quit"
            )

        def _control_timer(self):
            for key in self.key_reader.poll():
                event = self.episode_controller.handle_key(key)
                if event is not None:
                    self._handle_control_event(event)

            if self.episode_controller.phase == EpisodePhase.RESETTING:
                self._publish_reset_targets()
                self._maybe_complete_reset()
                return
            if self.episode_controller.phase != EpisodePhase.RUNNING:
                return
            super()._control_timer()

        def _start_episode(self) -> bool:
            if not self._ready():
                self.get_logger().error(
                    "Cannot start: cameras or R1 Pro joint feedback are not ready"
                )
                return False
            self._invalidate_policy_state()
            episode_id = self.episode_writer.start(
                prompt=self.prompt,
                metadata={
                    "execute": self.execute,
                    "rate_hz": float(self.args.rate_hz),
                    "model_horizon": 50,
                    "requery_steps": int(self.args.requery_steps),
                    "rtc_enabled": bool(self.rtc_enabled),
                    "rtc_execution_horizon": int(self.args.rtc_execution_horizon),
                    "rtc_max_guidance_weight": float(self.args.rtc_max_guidance_weight),
                    "reset_duration_sec": self._reset_duration_sec,
                    "round_id": self._round_id,
                    "policy_id": self._policy_id,
                },
            )
            self.episode_controller.phase = EpisodePhase.RUNNING
            self.get_logger().info(f"[episode] started {episode_id}")
            return True

        def _handle_control_event(self, event) -> None:
            if event.action == ControlAction.START:
                if not self._start_episode():
                    self.episode_controller.phase = EpisodePhase.READY
                return

            if event.action == ControlAction.FINALIZE:
                self._hold_and_invalidate()
                try:
                    destination = self.episode_writer.finalize(event.decision)
                except Exception as error:
                    self.get_logger().error(f"Episode finalize failed: {error}")
                    self.episode_controller.handle_key("\x1b")
                    return
                self.get_logger().info(
                    f"[episode] {event.decision.value}: {destination}"
                )
                self.episode_controller.complete_finalize()
                self.get_logger().info(
                    "[episode] press R to reset both arms for "
                    f"{self._reset_duration_sec:.1f}s"
                )
                return

            if event.action == ControlAction.EMERGENCY_STOP:
                self._hold_and_invalidate()
                destination = self.episode_writer.abort_to_discarded(
                    "operator_emergency_stop"
                )
                self.get_logger().error(
                    f"[episode] EMERGENCY STOP; partial data={destination}"
                )
                return

            if event.action == ControlAction.RESET:
                self._invalidate_policy_state()
                self._reset_deadline = time.monotonic() + self._reset_duration_sec
                self._reset_status_logged = False
                self.get_logger().info(
                    "[episode] dual-arm reset started; inference and recording paused"
                )
                return

            if event.action == ControlAction.QUIT:
                self._request_shutdown()

        def _publish_reset_targets(self) -> None:
            """Publish the fixed dual-arm reset targets during the reset phase."""
            if not self.execute:
                if not self._reset_status_logged:
                    self.get_logger().info(
                        "[episode] dry-run reset: no robot targets published"
                    )
                    self._reset_status_logged = True
                return
            stamp = self.get_clock().now().to_msg()
            left = base_module.JointState()
            left.header.stamp = stamp
            left.header.frame_id = "base_link"
            left.name = list(RESET_LEFT_ARM_NAMES)
            left.position = list(RESET_ARM_POSITIONS)
            right = base_module.JointState()
            right.header.stamp = stamp
            right.header.frame_id = "base_link"
            right.name = list(RESET_RIGHT_ARM_NAMES)
            right.position = list(RESET_ARM_POSITIONS)
            self.pub_left_arm.publish(left)
            self.pub_right_arm.publish(right)

        def _maybe_complete_reset(self) -> None:
            if self._reset_deadline is None or time.monotonic() < self._reset_deadline:
                return
            if not self._ready():
                if not self._reset_status_logged:
                    self.get_logger().warn(
                        "[episode] reset duration elapsed; waiting for camera and "
                        "joint feedback before starting the next episode"
                    )
                    self._reset_status_logged = True
                return
            self._reset_deadline = None
            self.episode_controller.complete_reset()
            self.get_logger().info(
                "[episode] dual-arm reset complete; press Enter/Space to start "
                "the next episode"
            )

        def _record_step(self, raw_action, safe_action, safety_summary: str):
            super()._record_step(raw_action, safe_action, safety_summary)
            self._last_step_record = (
                np.asarray(raw_action, dtype=np.float32).copy(),
                np.asarray(safe_action, dtype=np.float32).copy(),
                str(safety_summary),
            )

        def _publish_one_action(self, raw_action20, obs: dict, now: float):
            chunk_index = max(int(self.action_index) - 1, 0)
            super()._publish_one_action(raw_action20, obs, now)
            if not self.episode_writer.active or self._last_step_record is None:
                return
            raw_action, safe_action, safety_summary = self._last_step_record
            try:
                self.episode_writer.append_frame(
                    images={
                        name: np.asarray(image).copy()
                        for name, image in obs["images"].items()
                    },
                    state20=np.asarray(obs["state"], dtype=np.float32),
                    action20=safe_action,
                    raw_action20=raw_action,
                    timestamp_ns=time.time_ns(),
                    safety=safety_summary,
                    action_chunk_index=chunk_index,
                    policy_query_id=int(self.query_count),
                )
            except Exception as error:
                self.get_logger().error(
                    f"[episode] recording failed; entering emergency stop: {error}"
                )
                self.episode_controller.phase = EpisodePhase.EMERGENCY_STOP
                self._hold_and_invalidate()
                destination = self.episode_writer.abort_to_discarded(
                    f"recording_failure:{type(error).__name__}"
                )
                self.get_logger().error(
                    f"[episode] partial data preserved at {destination}"
                )

        def _async_query_worker(
            self,
            request_id: int,
            obs: dict,
            reason: str,
            action_index_at_request: int,
        ):
            started = time.monotonic()
            try:
                actions = self._query_policy(obs)
                elapsed_ms = (time.monotonic() - started) * 1000.0
                info = {
                    "request_id": request_id,
                    "reason": reason,
                    "elapsed_ms": elapsed_ms,
                    "ready_time": time.monotonic(),
                    "action_index_at_request": action_index_at_request,
                }
                with self.async_lock:
                    stale = request_id < self._minimum_valid_request_id
                    if not stale:
                        self.async_next_chunk = actions
                        self.async_next_info = info
                        self.async_completed_count += 1
                        if reason != "initial":
                            self.rtc_latency_max_ms = max(
                                self.rtc_latency_max_ms,
                                elapsed_ms,
                            )
                    self.async_inflight = False
                    self.async_failure_count = 0
                    self.async_next_retry_time = 0.0
                    self.async_last_error = None
                if stale:
                    self.get_logger().info(
                        f"[async] discarded stale policy query #{request_id}"
                    )
                else:
                    self.get_logger().info(
                        f"[async] policy query #{request_id} ready: "
                        f"shape={actions.shape}, elapsed_ms={elapsed_ms:.1f}, "
                        f"reason={reason}"
                    )
            except Exception as error:
                with self.async_lock:
                    self.async_inflight = False
                    self.async_last_error = repr(error)
                    self.async_failure_count += 1
                    backoff = min(
                        2.0,
                        0.25 * (2 ** min(self.async_failure_count - 1, 3)),
                    )
                    self.async_next_retry_time = time.monotonic() + backoff
                self.get_logger().error(
                    f"[async] policy query #{request_id} failed: {error}"
                )

        def _invalidate_policy_state(self) -> None:
            with self.async_lock:
                self._minimum_valid_request_id = self.async_started_count + 1
                self.async_next_chunk = None
                self.async_next_info = None
            self.action_chunk_raw = None
            self.action_index = 0
            self._last_step_record = None

        def _hold_and_invalidate(self) -> None:
            self._invalidate_policy_state()
            if self.execute and self._ready():
                self._publish_action20(self._build_state20())

        def _request_shutdown(self):
            if self._shutdown_started:
                return
            self._shutdown_started = True
            self._hold_and_invalidate()
            self.episode_writer.close()
            self.key_reader.close()
            super()._request_shutdown()

    return R1ProRecapRolloutClient


def main() -> None:
    """Run the RLinf rollout node using OpenPI's proven ROS/WebSocket contract."""
    rollout_args, remaining = _parse_rollout_args()
    if rollout_args.round_id <= 0:
        raise ValueError("--round-id must be positive")
    if not str(rollout_args.policy_id).strip():
        raise ValueError("--policy-id must be non-empty")

    openpi_root = rollout_args.openpi_root.expanduser().resolve()
    round_root = (
        rollout_args.rollout_root.expanduser().resolve()
        / f"round_{rollout_args.round_id:03d}"
    )
    base_module = _load_openpi_client_module(openpi_root)
    args, ros_args = _parse_base_args(base_module, remaining)
    client_class = _make_rollout_client_class(base_module)

    base_module.rclpy.init(args=ros_args)
    node = client_class(
        args,
        rollout_root=round_root,
        reset_duration_sec=rollout_args.reset_duration_sec,
        round_id=rollout_args.round_id,
        policy_id=rollout_args.policy_id,
    )
    try:
        base_module.rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._request_shutdown()  # noqa: SLF001
        node.destroy_node()
        if base_module.rclpy.ok():
            base_module.rclpy.shutdown()


if __name__ == "__main__":
    main()
