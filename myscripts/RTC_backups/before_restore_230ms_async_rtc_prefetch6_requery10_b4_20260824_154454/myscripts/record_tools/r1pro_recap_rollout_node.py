#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""R1 Pro RECAP collector: autonomous rollout plus VR intervention trajectories."""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

_TOOLKIT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_TOOLKIT_DIR))

from episode_staging_writer import EpisodeStagingWriter, ensure_round_manifest, recover_partial_episodes  # noqa: E402
from keyboard_episode_controller import (  # noqa: E402
    ControlAction,
    EpisodeDisposition,
    EpisodeKeyboardController,
    EpisodePhase,
    TerminalKeyReader,
)
from recap_intervention_core import ControlPhase  # noqa: E402
from recap_vr_bridge import R1ProRecapVRBridge, R1ProVRRosConfig  # noqa: E402

RESET_OVERRIDE_REASON = "recap_keyboard_home_reset"
RESET_ARM_POSITIONS = (0.25, 0.0, 0.0, -2.018, 0.0, 0.0, 0.0)
RESET_LEFT_ARM_NAMES = tuple(f"left_arm_joint{i}" for i in range(1, 8))
RESET_RIGHT_ARM_NAMES = tuple(f"right_arm_joint{i}" for i in range(1, 8))
RESET_LEFT_GRIPPER_NAMES = ("R1PRO_left_gripper_joint",)
RESET_RIGHT_GRIPPER_NAMES = ("R1PRO_right_gripper_joint",)
RESET_GRIPPER_POSITION = 100.0
RESET_RATE_HZ = 20.0


def _load_r1pro_client_module():
    repo_root = Path(__file__).resolve().parents[2]
    inference_dir = repo_root / "myscripts/inference_tools"
    client_package = repo_root / "packages/openpi-client/src"

    client_path = inference_dir / "r1pro_ros_client_node.py"
    if not client_path.is_file():
        raise FileNotFoundError(f"R1 Pro ROS client not found: {client_path}")

    for path in (client_package, inference_dir):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)

    import r1pro_ros_client_node

    return r1pro_ros_client_node


def _parse_rollout_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--rollout-root",
        type=Path,
        default=Path("/home/lixiang/PROJECT/RLinf/datasets/r1pro_recap"),
    )
    parser.add_argument("--reset-duration-sec", type=float, default=3.0)
    parser.add_argument("--round-id", type=int, required=True)
    parser.add_argument("--policy-id", required=True)
    parser.add_argument("--mode-service-wait-seconds", type=float, default=15.0)
    parser.add_argument("--allow-missing-mode-service", action="store_true")
    parser.add_argument("--vr-target-max-age-sec", type=float, default=0.2)
    parser.add_argument("--vr-target-max-skew-sec", type=float, default=0.1)
    rollout_args, remaining = parser.parse_known_args()
    return rollout_args, remaining


def _parse_base_args(module, remaining: list[str]):
    original = sys.argv
    try:
        sys.argv = [original[0], *remaining]
        parsed = module.parse_args()
    finally:
        sys.argv = original
    if isinstance(parsed, tuple) and len(parsed) == 2:
        return parsed[0], parsed[1]
    return parsed, []


def _make_rollout_client_class(base_module):
    class R1ProRecapRolloutClient(base_module.R1ProRosOpenPIClient):
        """One process owns POLICY↔VR control, raw staging, reset, and A/D routing."""

        def __init__(
            self,
            args,
            *,
            rollout_root: Path,
            reset_duration_sec: float,
            round_id: int,
            policy_id: str,
            mode_service_wait_seconds: float,
            allow_missing_mode_service: bool,
            vr_target_max_age_sec: float,
            vr_target_max_skew_sec: float,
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
                self.get_logger().warning(f"Recovered {len(recovered)} incomplete attempts into discarded/")

            self.episode_writer = EpisodeStagingWriter(rollout_root)
            self.episode_controller = EpisodeKeyboardController()
            self.key_reader = TerminalKeyReader()
            self.key_reader.start()
            self._minimum_valid_request_id = 1
            self._shutdown_started = False
            self._last_step_record = None
            self._last_policy_publish_succeeded = False
            self._last_policy_publish_monotonic_ns: int | None = None
            self._control_tick_index = -1
            self._current_control_tick_index = -1
            self._current_tick_monotonic_ns = 0
            self._current_tick_wall_ns = 0
            self._current_control_generation = -1
            self._last_gate_log_ns = 0
            self._last_intervention_rejection_log_ns = 0
            self._reset_duration_sec = max(float(reset_duration_sec), 0.1)
            self._mode_service_wait_seconds = max(float(mode_service_wait_seconds), 0.1)
            self._vr_target_max_age_sec = float(vr_target_max_age_sec)
            self._vr_target_max_skew_sec = float(vr_target_max_skew_sec)
            self._control_phase = ControlPhase.POLICY_ACTIVE
            self._reset_thread: threading.Thread | None = None
            self._reset_done = threading.Event()
            self._reset_error: str | None = None
            self._reset_override_active = False
            self._emergency_active = False

            # EXP2: During Mode 0 the robot remains exclusively under VR
            # control, while the normal async + RTC policy timeline continues
            # virtually. Shadow policy actions are consumed only on the virtual
            # timeline: they are never published and never recorded as behavior.
            self._shadow_mode0_virtual_steps = 0
            self._shadow_mode0_switches_at_takeover = 0
            self._shadow_mode0_takeover_generation = None
            self._shadow_mode0_last_status_ns = 0

            bridge_config = R1ProVRRosConfig(
                gripper_target_type=args.gripper_target_type,
                service_wait_seconds=float(mode_service_wait_seconds),
                require_switch_service=not allow_missing_mode_service,
                target_max_age_seconds=float(vr_target_max_age_sec),
                target_max_skew_seconds=float(vr_target_max_skew_sec),
            )
            self.bridge = R1ProRecapVRBridge(
                self,
                config=bridge_config,
                transition_callback=self._on_mode_transition,
            )

            self._reset_left_arm_pub = self.create_publisher(
                base_module.JointState,
                "/motion_target/target_joint_state_arm_left",
                10,
            )
            self._reset_right_arm_pub = self.create_publisher(
                base_module.JointState,
                "/motion_target/target_joint_state_arm_right",
                10,
            )
            self._reset_left_gripper_pub = self.create_publisher(
                base_module.JointState,
                "/motion_target/target_position_gripper_left",
                10,
            )
            self._reset_right_gripper_pub = self.create_publisher(
                base_module.JointState,
                "/motion_target/target_position_gripper_right",
                10,
            )

            self.get_logger().info(
                f"[round] round_{self._round_id:03d}, policy={self._policy_id}, "
                f"root={rollout_root}, manifest={round_manifest}"
            )
            self.get_logger().info(
                "Keys: READY Enter/Space=start, Q=quit; RUNNING S/F=seal+pause immediately; "
                "PAUSED R=reset; after reset A=accept, D=discard, Q=discard+quit; "
                "after A/D use Enter/Space for next episode or Q to stop; Esc=e-stop"
            )
            self.get_logger().info(
                "VR intervention: POLICY and intervention are each recorded at 15 Hz. "
                "Mode-switch waiting intervals are not recorded. EXP2 shadow-RTC mode is active: "
                "during Mode 0 VR remains the only physical controller while the normal async + RTC "
                "policy timeline continues virtually without publishing or recording policy actions."
            )

        # ------------------------------------------------------------------
        # Mode transitions and control loop
        # ------------------------------------------------------------------
        def _set_control_phase(self, phase: ControlPhase) -> None:
            if phase == self._control_phase:
                return
            self._control_phase = phase
            self.get_logger().info(f"[control] phase -> {phase.value}")

        def _on_mode_transition(
            self,
            transition,
            control_generation: int,
        ) -> None:
            """Change physical ownership without resetting the shadow RTC timeline."""
            now_ns = time.monotonic_ns()

            if transition.takeover_started:
                if (
                    self.episode_writer.active
                    and self.episode_controller.phase
                    == EpisodePhase.RUNNING
                ):
                    self.episode_writer.note_intervention_request()

                self._shadow_mode0_virtual_steps = 0
                self._shadow_mode0_switches_at_takeover = int(
                    self.async_switched_count
                )
                self._shadow_mode0_takeover_generation = int(
                    control_generation
                )

                # Do not allow an old pre-VR published action to participate in
                # optional publish smoothing or an emergency hold after VR has
                # moved the physical robot. This does NOT alter action_chunk_raw
                # or the RTC shadow trajectory.
                if hasattr(self, "last_safe_action20"):
                    self.last_safe_action20 = None

                with self.async_lock:
                    inflight = bool(self.async_inflight)
                    ready = self.async_next_chunk is not None

                self._set_control_phase(
                    ControlPhase.WAITING_INTERVENTION
                )

                self.get_logger().info(
                    f"[MODE 0][shadow-rtc] requested "
                    f"generation={control_generation}; "
                    "VR becomes the only physical action source, while "
                    "policy async+RTC state is preserved and advanced virtually. "
                    f"action_index={self.action_index}, "
                    f"chunk_present={self.action_chunk_raw is not None}, "
                    f"inflight={inflight}, ready={ready}. "
                    "No shadow policy action will be published or recorded."
                )

            elif transition.takeover_ended:
                if self.episode_writer.active:
                    self.episode_writer.end_intervention_segment(
                        reason="vr_release_requested",
                        finished_at_ns=time.time_ns(),
                        finished_monotonic_ns=now_ns,
                    )

                with self.async_lock:
                    inflight = bool(self.async_inflight)
                    ready = self.async_next_chunk is not None

                shadow_switches = max(
                    0,
                    int(self.async_switched_count)
                    - int(self._shadow_mode0_switches_at_takeover),
                )

                self._set_control_phase(
                    ControlPhase.WAITING_POLICY
                )

                self.get_logger().info(
                    f"[POLICY][shadow-rtc] requested "
                    f"generation={control_generation}; "
                    "intervention recording stopped. "
                    "The existing shadow RTC timeline is preserved for "
                    "direct policy resume. "
                    f"virtual_steps={self._shadow_mode0_virtual_steps}, "
                    f"rtc_switches={shadow_switches}, "
                    f"action_index={self.action_index}, "
                    f"chunk_present={self.action_chunk_raw is not None}, "
                    f"inflight={inflight}, ready={ready}. "
                    "Behavior recording waits for the first allowed "
                    "policy action."
                )

        def _shadow_mode0_tick(self, obs: dict) -> None:
            """Advance the normal async + RTC queue without publishing actions.

            The virtual action index advances exactly once for each valid
            15-Hz Mode0 behavior tick. Therefore the policy planner keeps the
            same chunk/requery clock it would have had in POLICY mode, while
            the physical robot is controlled only by intervention_action.
            """

            if not self.async_enabled or not self.rtc_enabled:
                now_ns = time.monotonic_ns()
                if (
                    now_ns - self._shadow_mode0_last_status_ns
                    >= 1_000_000_000
                ):
                    self._shadow_mode0_last_status_ns = now_ns
                    self.get_logger().warning(
                        "[shadow-rtc] EXP2 requires async RTC, but "
                        f"async_enabled={self.async_enabled}, "
                        f"rtc_enabled={self.rtc_enabled}; "
                        "no shadow policy step was advanced."
                    )
                return

            # Same initial-chunk behavior as normal async control, except
            # there is no physical publish at the end of this method.
            if self.action_chunk_raw is None:
                if not self._promote_async_chunk_if_ready(
                    "initial"
                ):
                    self._maybe_start_async_query(
                        obs,
                        "initial",
                    )
                    return

            # Same 10-step async chunk replacement rule as POLICY mode.
            if self.action_index >= self.args.requery_steps:
                switched_before = int(
                    self.async_switched_count
                )

                if not self._promote_async_chunk_if_ready(
                    "requery_steps"
                ):
                    self.async_missed_requery_count += 1

                    now_ns = time.monotonic_ns()
                    if (
                        now_ns - self._shadow_mode0_last_status_ns
                        >= 1_000_000_000
                    ):
                        self._shadow_mode0_last_status_ns = now_ns

                        with self.async_lock:
                            inflight = bool(
                                self.async_inflight
                            )

                        self.get_logger().warning(
                            "[shadow-rtc] next RTC chunk not ready "
                            "at virtual requery boundary; "
                            f"continuing current shadow chunk at "
                            f"index={self.action_index}, "
                            f"inflight={inflight}, "
                            f"misses={self.async_missed_requery_count}"
                        )

                elif (
                    int(self.async_switched_count)
                    != switched_before
                ):
                    self.get_logger().info(
                        "[shadow-rtc] virtual RTC chunk switched: "
                        f"action_index_reset={self.action_index}, "
                        f"virtual_steps="
                        f"{self._shadow_mode0_virtual_steps}"
                    )

            # Reuse the EXACT normal reason string so _obs_with_rtc()
            # applies the same planned handoff-delay semantics:
            #
            #   action_index 6 -> query
            #   action_index10 -> promote
            #   inference_delay 4
            #
            if self.action_index >= self.args.async_prefetch_steps:
                self._maybe_start_async_query(
                    obs,
                    f"prefetch_at_{self.action_index}",
                )

            # Extremely defensive horizon fallback. Normally requery_steps=10
            # means this branch is never reached.
            if self.action_index >= len(self.action_chunk_raw):
                if self._promote_async_chunk_if_ready(
                    "horizon_end"
                ):
                    pass
                else:
                    self._maybe_start_async_query(
                        obs,
                        "horizon_end_no_action",
                    )

                    now_ns = time.monotonic_ns()
                    if (
                        now_ns - self._shadow_mode0_last_status_ns
                        >= 1_000_000_000
                    ):
                        self._shadow_mode0_last_status_ns = now_ns
                        self.get_logger().warning(
                            "[shadow-rtc] virtual action horizon "
                            "exhausted; waiting for another policy "
                            "chunk. Nothing is published."
                        )
                    return

            # This is the key difference from normal _control_timer_async():
            #
            # normal POLICY:
            #     action = chunk[index]
            #     index += 1
            #     _publish_one_action(action)
            #
            # Mode0 shadow RTC:
            #     index += 1
            #     NO publish
            #     NO behavior recording
            self.action_index += 1
            self._shadow_mode0_virtual_steps += 1

            if (
                self._shadow_mode0_virtual_steps <= 3
                or self._shadow_mode0_virtual_steps % 10 == 0
            ):
                with self.async_lock:
                    inflight = bool(self.async_inflight)
                    ready = self.async_next_chunk is not None

                self.get_logger().info(
                    "[shadow-rtc] virtual policy step consumed "
                    "without publish: "
                    f"virtual_steps="
                    f"{self._shadow_mode0_virtual_steps}, "
                    f"action_index={self.action_index}, "
                    f"inflight={inflight}, ready={ready}"
                )

        def _record_intervention_cycle(
            self,
            *,
            now_ns: int,
            control_generation: int,
            requested_control_mode: int,
        ) -> bool:
            capture = self.bridge.capture_intervention_action(now_ns=now_ns)
            if not (
                capture.valid
                and capture.strict_training_valid
                and capture.values is not None
                and capture.control_generation == control_generation
            ):
                return False
            obs = self._build_obs()
            try:
                self.episode_writer.start_intervention_segment(
                    control_generation=control_generation,
                    started_at_ns=self._current_tick_wall_ns,
                    started_monotonic_ns=self._current_tick_monotonic_ns,
                )
                self.episode_writer.append_intervention_frame(
                    images={name: np.asarray(image).copy() for name, image in obs["images"].items()},
                    state20=np.asarray(obs["state"], dtype=np.float32),
                    intervention_action20=np.asarray(capture.values, dtype=np.float32),
                    timestamp_ns=self._current_tick_wall_ns,
                    monotonic_timestamp_ns=self._current_tick_monotonic_ns,
                    control_tick_index=self._current_control_tick_index,
                    control_generation=control_generation,
                    intervention_action_timestamp_ns=int(capture.timestamp_ns),
                    requested_control_mode=requested_control_mode,
                    control_phase=ControlPhase.INTERVENTION_ACTIVE.value,
                )
            except Exception as error:
                self.get_logger().error(f"[intervention] recording failed: {error}")
                return False
            self._set_control_phase(ControlPhase.INTERVENTION_ACTIVE)
            return True

        def _control_timer(self):
            for key in self.key_reader.poll():
                event = self.episode_controller.handle_key(key)
                if event is not None:
                    self._handle_control_event(event)

            if self.episode_controller.phase == EpisodePhase.RESETTING:
                self._maybe_finish_reset()
                return
            if self.episode_controller.phase != EpisodePhase.RUNNING:
                return
            if not self._ready():
                self._enter_emergency_stop("runtime_observation_not_ready")
                return

            now_ns = time.monotonic_ns()
            snapshot = self.bridge.requested_snapshot(now_ns=now_ns)
            if not snapshot.signal_fresh or snapshot.mode is None:
                self._enter_emergency_stop("vr_signal_missing_or_stale")
                return
            requested_mode = int(snapshot.mode.value)
            raw_generation = int(snapshot.generation)

            # These timestamps describe the candidate behavior sample.  A logical
            # control tick is committed only if POLICY or intervention writes one
            # real active-control frame.  Controller-switch waiting therefore
            # consumes wall-clock time but no dataset frame/tick.
            next_tick = self._control_tick_index + 1
            self._current_control_tick_index = next_tick
            self._current_tick_monotonic_ns = now_ns
            self._current_tick_wall_ns = time.time_ns()
            self._current_control_generation = raw_generation
            before_count = self.episode_writer.timeline_frame_count

            if requested_mode == 0:
                if before_count <= 0:
                    self._enter_emergency_stop("intervention_before_first_policy_frame")
                    return
                if not self.bridge.is_mode_acknowledged(
                    use_vr_mode=True,
                    control_generation=raw_generation,
                ):
                    return
                # EXP2: VR remains the sole physical and behavior action
                # source. Advance the policy's virtual async+RTC timeline,
                # but NEVER publish or record its shadow action.
                self._shadow_mode0_tick(self._build_obs())

                wrote = self._record_intervention_cycle(
                    now_ns=now_ns,
                    control_generation=raw_generation,
                    requested_control_mode=requested_mode,
                )
                if not wrote:
                    self.episode_writer.note_invalid_intervention_action()
                    return
            else:
                if not self.bridge.is_mode_acknowledged(
                    use_vr_mode=False,
                    control_generation=raw_generation,
                ):
                    return
                # EXP2: do not reset or replace the policy queue here.
                # Mode0 has already advanced action_chunk_raw/action_index
                # virtually with the normal async+RTC timing. The inherited
                # controller now resumes physical publication from that exact
                # live shadow RTC state.
                super()._control_timer()
                wrote = self.episode_writer.timeline_frame_count == before_count + 1
                if not wrote:
                    return
                self._set_control_phase(ControlPhase.POLICY_ACTIVE)

            if self.episode_controller.phase != EpisodePhase.RUNNING:
                return
            after_count = self.episode_writer.timeline_frame_count
            if after_count != before_count + 1 or self.episode_writer.last_timeline_control_tick != next_tick:
                self.get_logger().error(
                    f"[timeline] active-control cycle produced {after_count - before_count} frames "
                    f"at logical_tick={next_tick}; expected exactly 1"
                )
                self._enter_emergency_stop("behavior_tick_not_exactly_once")
                return
            self._control_tick_index = next_tick

        # ------------------------------------------------------------------
        # Keyboard lifecycle: Enter -> S/F pause -> R -> A/D/Q -> Enter/Q
        # ------------------------------------------------------------------
        def _start_episode(self) -> bool:
            if not self._ready():
                self.get_logger().error("Cannot start: cameras or R1 Pro joint feedback are not ready")
                return False

            decision = self.bridge.gate.decide()
            generation = int(decision.snapshot.generation)
            if decision.intervention_active:
                self.get_logger().error(
                    "Cannot start a RECAP correction episode in Mode 0. Start in POLICY mode, "
                    "record at least one policy frame, then intervene."
                )
                return False
            elif decision.publish_policy_action:
                if not self.bridge.is_mode_acknowledged(
                    use_vr_mode=False,
                    control_generation=generation,
                ):
                    self.get_logger().error(
                        "Cannot start: POLICY mode is active but policy control is not acknowledged/fresh"
                    )
                    return False
                initial_source = "policy"
            else:
                self.get_logger().error(
                    f"Cannot start: no fresh acknowledged controller ({decision.blocked_reason})"
                )
                return False

            self._invalidate_policy_state()
            self._emergency_active = False
            self._control_phase = ControlPhase.POLICY_ACTIVE
            self._control_tick_index = -1
            self._current_control_tick_index = -1
            self._current_tick_monotonic_ns = 0
            self._current_tick_wall_ns = 0
            self._current_control_generation = generation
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
                    "initial_control_source": initial_source,
                    "initial_control_generation": generation,
                    "initial_control_phase": self._control_phase.value,
                    "timeline_semantics": "active_control_segments_concat",
                    "transition_wait_recording": "excluded",
                    "episode_boundary_semantics": "S_or_F_immediately_seals_recording_before_reset",
                    "intervention_action_semantics": "mode0_absolute_robot_facing_target20",
                    "intervention_record_rate_hz": float(self.args.rate_hz),
                    "temporal_stitch_rate_hz": float(self.args.rate_hz),
                    "temporal_stitch_clock": "monotonic_ns_for_segment_and_transition_audit",
                    "vr_target_max_age_sec": self._vr_target_max_age_sec,
                    "vr_target_max_skew_sec": self._vr_target_max_skew_sec,
                },
            )
            self.get_logger().info(
                f"[episode] started {episode_id}; initial_source={initial_source}, generation={generation}"
            )
            return True

        def _handle_control_event(self, event) -> None:
            if event.action == ControlAction.START:
                if not self._start_episode():
                    self.episode_controller.phase = EpisodePhase.READY
                return

            if event.action == ControlAction.SET_OUTCOME:
                self._pause_episode_with_outcome(event.outcome.value)
                return

            if event.action == ControlAction.REQUEST_RESET:
                self._request_episode_reset()
                return

            if event.action == ControlAction.DISPOSITION:
                self._finalize_disposition(event.disposition)
                return

            if event.action == ControlAction.EMERGENCY_STOP:
                self._enter_emergency_stop("operator_emergency_stop")
                return

            if event.action == ControlAction.QUIT:
                self._request_shutdown()

        def _pause_episode_with_outcome(self, outcome: str) -> None:
            """Make S/F the exact end of the recorded behavior episode."""
            if not self.episode_writer.active:
                self.get_logger().error("[episode] cannot pause: no active episode")
                self.episode_controller.phase = EpisodePhase.EMERGENCY_STOP
                return
            pause_wall_ns = time.time_ns()
            pause_mono_ns = time.monotonic_ns()
            try:
                self.episode_writer.pause_recording(
                    outcome=outcome,
                    reason=f"operator_{outcome}",
                    paused_at_ns=pause_wall_ns,
                    paused_monotonic_ns=pause_mono_ns,
                )
            except Exception as error:
                self.get_logger().error(f"[episode] failed to seal S/F boundary: {error}")
                self._enter_emergency_stop(f"episode_pause_failure:{type(error).__name__}")
                return

            # No hold command is published here.  In POLICY mode this stops all
            # further policy output; in Mode 0 the VR operator remains physically
            # in control, but recording is sealed and no more data enters episode.
            self._invalidate_policy_state()
            decision = self.bridge.gate.decide(now_ns=pause_mono_ns)
            source = "intervention" if decision.intervention_active else "policy" if decision.publish_policy_action else "blocked"
            self.get_logger().info(
                f"[episode] {outcome.upper()} -> PAUSED immediately; recording sealed after "
                f"control_tick={self.episode_writer.last_timeline_control_tick}, source={source}. "
                "No further episode frames or policy actions will be produced. Press R to reset."
            )

        def _request_episode_reset(self) -> None:
            if not self.episode_writer.active:
                self.get_logger().warning("[RESET] no active episode")
                return
            if self.episode_controller.phase == EpisodePhase.PAUSED:
                if self.episode_controller.outcome is None or not self.episode_writer.recording_paused:
                    self.get_logger().warning("[RESET] R ignored: S/F must first seal the episode")
                    return
            elif self.episode_controller.phase != EpisodePhase.EMERGENCY_STOP:
                self.get_logger().warning(
                    f"[RESET] R ignored from phase={self.episode_controller.phase.value}; press S/F first"
                )
                return

            result = self.bridge.begin_policy_control_override(
                RESET_OVERRIDE_REASON,
                allow_from_intervention=True,
                now_ns=time.monotonic_ns(),
            )
            if not result.published:
                self.get_logger().warning(
                    f"[RESET] R ignored: unable to arm reset control override; {result.blocked_reason}"
                )
                return

            self._reset_override_active = True
            self._invalidate_policy_state()
            self.episode_controller.begin_reset()
            self._reset_done.clear()
            self._reset_error = None
            self._reset_thread = threading.Thread(
                target=self._run_reset_worker,
                daemon=True,
                name="r1pro-recap-reset",
            )
            self._reset_thread.start()
            self.get_logger().info(
                "[RESET] requested. Waiting for exclusive reset-control ACK if needed; "
                f"then publish both arms + both grippers at {RESET_RATE_HZ:g} Hz for "
                f"{self._reset_duration_sec:.1f}s."
            )

        def _run_reset_worker(self) -> None:
            period = 1.0 / RESET_RATE_HZ
            limit = max(1, int(np.ceil(self._reset_duration_sec * RESET_RATE_HZ)))
            try:
                acquire_deadline = time.monotonic() + self._mode_service_wait_seconds
                while not self.bridge.is_control_override_ready(
                    RESET_OVERRIDE_REASON,
                    now_ns=time.monotonic_ns(),
                ):
                    if self._shutdown_started:
                        self._reset_error = "collector_shutdown"
                        return
                    if time.monotonic() >= acquire_deadline:
                        self._reset_error = "reset_control_override_ack_timeout"
                        return
                    time.sleep(0.01)

                next_tick = time.monotonic()
                for _ in range(limit):
                    if self._shutdown_started:
                        self._reset_error = "collector_shutdown"
                        break
                    result = self.bridge.publish_control_override_if_allowed(
                        self._publish_reset_targets,
                        reason=RESET_OVERRIDE_REASON,
                        now_ns=time.monotonic_ns(),
                    )
                    if not result.published:
                        self._reset_error = result.blocked_reason or "reset_publish_blocked"
                        break
                    next_tick += period
                    time.sleep(max(0.0, next_tick - time.monotonic()))
            except Exception as exc:
                self._reset_error = f"reset_exception:{type(exc).__name__}:{exc}"
            finally:
                self._invalidate_policy_state()
                self._reset_done.set()

        def _maybe_finish_reset(self) -> None:
            if not self._reset_done.is_set():
                return
            thread = self._reset_thread
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=0.1)
            self._reset_thread = None
            if self._reset_error is not None:
                self.get_logger().error(f"[RESET] aborted: {self._reset_error}")
                if self._reset_override_active:
                    self.bridge.end_policy_control_override(RESET_OVERRIDE_REASON)
                    self._reset_override_active = False
                self.episode_controller.phase = EpisodePhase.EMERGENCY_STOP
                return
            self.episode_controller.complete_reset()
            self.get_logger().info(
                "[RESET] completed. Recording remains sealed and control remains blocked. "
                "Press A accept, D discard, or Q discard+quit."
            )

        def _finalize_disposition(self, disposition: EpisodeDisposition) -> None:
            if not self.episode_writer.active:
                self.get_logger().error("[episode] no active episode to finalize")
                return
            if disposition == EpisodeDisposition.ACCEPT and self._emergency_active:
                self.get_logger().error("[episode] emergency-stop attempt cannot be accepted; press D or Q")
                return
            if (
                disposition == EpisodeDisposition.ACCEPT
                and self.episode_writer.intervention_requested
                and self.episode_writer.intervention_frame_count <= 0
            ):
                self.get_logger().error(
                    "[episode] correction attempt has no valid intervention_action frames; cannot accept. Press D or Q."
                )
                return
            try:
                if disposition == EpisodeDisposition.ACCEPT:
                    outcome = None if self.episode_controller.outcome is None else self.episode_controller.outcome.value
                    destination = self.episode_writer.finalize_accept(outcome=outcome)
                    self.get_logger().info(f"[ACCEPTED] {destination}")
                else:
                    reason = "operator_discard" if disposition == EpisodeDisposition.DISCARD else "operator_quit"
                    destination = self.episode_writer.finalize_discard(reason=reason)
                    self.get_logger().info(f"[DISCARDED] {destination}")
            except Exception as error:
                self.get_logger().error(f"Episode finalization failed: {error}")
                return

            if self._reset_override_active:
                self.bridge.end_policy_control_override(RESET_OVERRIDE_REASON)
                self._reset_override_active = False
            quit_round = disposition == EpisodeDisposition.QUIT
            self.episode_controller.complete_disposition(quit_round=quit_round)
            self._emergency_active = False
            if quit_round:
                self._request_shutdown()
            else:
                self.get_logger().info(
                    "[episode] disposition complete -> READY; press Enter/Space to start the next episode, or Q to stop"
                )

        def _enter_emergency_stop(self, reason: str) -> None:
            self._emergency_active = True
            self.episode_controller.phase = EpisodePhase.EMERGENCY_STOP
            if self.episode_writer.active and not self.episode_writer.recording_paused:
                with contextlib.suppress(Exception):
                    self.episode_writer.pause_recording(
                        outcome=None,
                        reason=reason,
                        paused_at_ns=time.time_ns(),
                        paused_monotonic_ns=time.monotonic_ns(),
                    )
            self._invalidate_policy_state()
            if self.execute and self._ready():
                with contextlib.suppress(Exception):
                    self._publish_action20(self._build_state20())
            self.get_logger().error(
                f"[episode] EMERGENCY STOP: {reason}. Release VR if needed, press R, then D or Q."
            )

        # ------------------------------------------------------------------
        # Reset target publication
        # ------------------------------------------------------------------
        @staticmethod
        def _joint_message(names, positions, *, frame_id: str = ""):
            message = base_module.JointState()
            message.header.stamp.sec = 0
            message.header.stamp.nanosec = 0
            message.header.frame_id = frame_id
            message.name = list(names)
            message.position = list(positions)
            message.velocity = []
            message.effort = []
            return message

        def _publish_reset_targets(self) -> None:
            if not self.execute:
                return
            arm = tuple(float(v) for v in RESET_ARM_POSITIONS)
            self._reset_left_arm_pub.publish(
                self._joint_message(RESET_LEFT_ARM_NAMES, arm, frame_id="base_link")
            )
            self._reset_right_arm_pub.publish(
                self._joint_message(RESET_RIGHT_ARM_NAMES, arm, frame_id="base_link")
            )
            self._reset_left_gripper_pub.publish(
                self._joint_message(RESET_LEFT_GRIPPER_NAMES, (RESET_GRIPPER_POSITION,))
            )
            self._reset_right_gripper_pub.publish(
                self._joint_message(RESET_RIGHT_GRIPPER_NAMES, (RESET_GRIPPER_POSITION,))
            )

        # ------------------------------------------------------------------
        # Policy recording + final publish gate
        # ------------------------------------------------------------------
        def _record_step(self, raw_action, safe_action, safety_summary: str):
            super()._record_step(raw_action, safe_action, safety_summary)
            self._last_step_record = (
                np.asarray(raw_action, dtype=np.float32).copy(),
                np.asarray(safe_action, dtype=np.float32).copy(),
                str(safety_summary),
            )

        def _publish_action20(self, action20: np.ndarray) -> None:
            self._last_policy_publish_succeeded = False
            self._last_policy_publish_monotonic_ns = None

            def publish_and_stamp(action: np.ndarray) -> None:
                super(R1ProRecapRolloutClient, self)._publish_action20(action)
                self._last_policy_publish_monotonic_ns = time.monotonic_ns()

            result = self.bridge.publish_policy_action_if_allowed(
                action20,
                publish_and_stamp,
                expected_control_generation=self._current_control_generation,
            )
            self._last_policy_publish_succeeded = bool(result.published)
            if not result.published:
                now_ns = time.monotonic_ns()
                if now_ns - self._last_gate_log_ns >= 1_000_000_000:
                    self._last_gate_log_ns = now_ns
                    self.get_logger().warning(f"[policy] publish blocked: {result.blocked_reason}")

        def _publish_one_action(self, raw_action20, obs: dict, now: float):
            chunk_index = max(int(self.action_index) - 1, 0)
            self._last_policy_publish_succeeded = False
            super()._publish_one_action(raw_action20, obs, now)
            if (
                not self._last_policy_publish_succeeded
                or not self.episode_writer.active
                or self._last_step_record is None
            ):
                return
            raw_action, safe_action, safety_summary = self._last_step_record
            requested_snapshot = self.bridge.requested_snapshot(now_ns=self._current_tick_monotonic_ns)
            if (
                requested_snapshot.mode is not None
                and int(requested_snapshot.mode.value) == 2
                and self._control_phase == ControlPhase.WAITING_POLICY
            ):
                self._set_control_phase(ControlPhase.POLICY_ACTIVE)
            if self._last_policy_publish_monotonic_ns is None:
                self._enter_emergency_stop("policy_publish_timestamp_missing")
                return
            try:
                self.episode_writer.append_frame(
                    images={name: np.asarray(image).copy() for name, image in obs["images"].items()},
                    state20=np.asarray(obs["state"], dtype=np.float32),
                    action20=safe_action,
                    raw_action20=raw_action,
                    timestamp_ns=self._current_tick_wall_ns,
                    monotonic_timestamp_ns=self._current_tick_monotonic_ns,
                    control_tick_index=self._current_control_tick_index,
                    control_generation=self._current_control_generation,
                    policy_publish_monotonic_ns=int(self._last_policy_publish_monotonic_ns),
                    safety=safety_summary,
                    action_chunk_index=chunk_index,
                    policy_query_id=int(self.query_count),
                    requested_control_mode=(
                        None if requested_snapshot.mode is None else int(requested_snapshot.mode.value)
                    ),
                    control_phase=self._control_phase.value,
                )
            except Exception as error:
                self.get_logger().error(f"[episode] policy-frame recording failed: {error}")
                self._enter_emergency_stop(f"policy_recording_failure:{type(error).__name__}")

        def _async_query_worker(self, request_id: int, obs: dict, reason: str, action_index_at_request: int):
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
                            self.rtc_latency_max_ms = max(self.rtc_latency_max_ms, elapsed_ms)
                    self.async_inflight = False
                    self.async_failure_count = 0
                    self.async_next_retry_time = 0.0
                    self.async_last_error = None
                if stale:
                    self.get_logger().info(f"[async] discarded stale policy query #{request_id}")
                else:
                    self.get_logger().info(
                        f"[async] policy query #{request_id} ready: shape={actions.shape}, "
                        f"elapsed_ms={elapsed_ms:.1f}, reason={reason}"
                    )
            except Exception as error:
                with self.async_lock:
                    self.async_inflight = False
                    self.async_last_error = repr(error)
                    self.async_failure_count += 1
                    backoff = min(2.0, 0.25 * (2 ** min(self.async_failure_count - 1, 3)))
                    self.async_next_retry_time = time.monotonic() + backoff
                self.get_logger().error(f"[async] policy query #{request_id} failed: {error}")

        def _invalidate_policy_state(self) -> None:
            with self.async_lock:
                self._minimum_valid_request_id = (
                    self.async_started_count + 1
                )
                self.async_next_chunk = None
                self.async_next_info = None

            self.action_chunk_raw = None
            self.action_index = 0

            if hasattr(self, "last_safe_action20"):
                self.last_safe_action20 = None

            self._last_step_record = None
            self._last_policy_publish_succeeded = False
            self._last_policy_publish_monotonic_ns = None

        def _request_shutdown(self):
            if self._shutdown_started:
                return
            self._shutdown_started = True
            self._invalidate_policy_state()
            if self._reset_thread is not None and self._reset_thread is not threading.current_thread():
                self._reset_thread.join(timeout=self._reset_duration_sec + 1.0)
            if self._reset_override_active:
                with contextlib.suppress(Exception):
                    self.bridge.end_policy_control_override(RESET_OVERRIDE_REASON)
                self._reset_override_active = False
            self.episode_writer.close()
            self.key_reader.close()
            super()._request_shutdown()

        def destroy_node(self):
            with contextlib.suppress(Exception):
                self.bridge.close()
            return super().destroy_node()

    return R1ProRecapRolloutClient


def main() -> None:
    rollout_args, remaining = _parse_rollout_args()
    if rollout_args.round_id <= 0:
        raise ValueError("--round-id must be positive")
    if not str(rollout_args.policy_id).strip():
        raise ValueError("--policy-id must be non-empty")
    if rollout_args.reset_duration_sec <= 0:
        raise ValueError("--reset-duration-sec must be positive")

    round_root = rollout_args.rollout_root.expanduser().resolve() / f"round_{rollout_args.round_id:03d}"
    base_module = _load_r1pro_client_module()
    args, ros_args = _parse_base_args(base_module, remaining)
    client_class = _make_rollout_client_class(base_module)

    base_module.rclpy.init(args=ros_args)
    node = client_class(
        args,
        rollout_root=round_root,
        reset_duration_sec=rollout_args.reset_duration_sec,
        round_id=rollout_args.round_id,
        policy_id=rollout_args.policy_id,
        mode_service_wait_seconds=rollout_args.mode_service_wait_seconds,
        allow_missing_mode_service=rollout_args.allow_missing_mode_service,
        vr_target_max_age_sec=rollout_args.vr_target_max_age_sec,
        vr_target_max_skew_sec=rollout_args.vr_target_max_skew_sec,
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
