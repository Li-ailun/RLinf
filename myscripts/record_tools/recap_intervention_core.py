#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""ROS-independent fail-closed VR intervention core for R1 Pro RECAP collection.

This module deliberately contains only the pieces RECAP needs:
1. interpret /vr_pose control_mode as POLICY or INTERVENTION/VR,
2. fail closed when the mode heartbeat is stale,
3. assemble a strict 16D/20D intervention_action from the corresponding VR target topics.

It contains no SetFlow policy shadow-action logic, no shadow inference, and no correction-window builder.
"""

from __future__ import annotations

import dataclasses
import enum
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

# ROS uses a separate Python environment; importing rlinf would pull in
# training dependencies. Match the inference client's lightweight helper load.
_LAYOUT_DIR = Path(__file__).resolve().parents[2] / "rlinf/utils"
if str(_LAYOUT_DIR) not in sys.path:
    sys.path.append(str(_LAYOUT_DIR))

from r1pro_layout import (  # noqa: E402
    LAYOUT_16D,
    LAYOUT_20D,
    canonical_layout,
    physical_dim,
)

R1PRO_ACTION_DIM = 20
R1PRO_COMPONENT_DIMS: dict[str, int] = {
    "right_arm": 7,
    "right_gripper": 1,
    "left_arm": 7,
    "left_gripper": 1,
    "torso": 4,
}
R1PRO_COMPONENT_ORDER = tuple(R1PRO_COMPONENT_DIMS)
R1PRO_WAIST_MODE = 1


class ControlMode(enum.IntEnum):
    """Control modes emitted by the R1 Pro VR controller."""

    VR = 0
    POLICY = 2


class ControlPhase(str, enum.Enum):
    """Runtime control/recording phase; only ACTIVE phases produce behavior frames."""

    POLICY_ACTIVE = "policy_active"
    WAITING_INTERVENTION = "waiting_intervention"
    INTERVENTION_ACTIVE = "intervention_active"
    WAITING_POLICY = "waiting_policy"


@dataclasses.dataclass(frozen=True)
class ModeTransition:
    previous: ControlMode | None
    current: ControlMode
    changed: bool
    takeover_started: bool
    takeover_ended: bool


@dataclasses.dataclass(frozen=True)
class VRSignalSnapshot:
    mode: ControlMode | None
    intervention_active: bool
    signal_fresh: bool
    signal_age_seconds: float | None
    generation: int
    signal_timestamp_ns: int | None


class VRInterventionStateMachine:
    """Thread-safe interpretation of the native /vr_pose mode heartbeat."""

    def __init__(self, *, signal_timeout_seconds: float = 0.5) -> None:
        if signal_timeout_seconds <= 0:
            raise ValueError("signal_timeout_seconds must be positive")
        self._signal_timeout_seconds = float(signal_timeout_seconds)
        self._lock = threading.RLock()
        self._mode: ControlMode | None = None
        self._last_signal_ns: int | None = None
        self._generation = 0

    @property
    def signal_timeout_seconds(self) -> float:
        return self._signal_timeout_seconds

    def update_signal(self, *, control_mode: int, timestamp_ns: int | None = None) -> ModeTransition:
        try:
            current = ControlMode(int(control_mode))
        except ValueError as exc:
            raise ValueError(f"Unsupported VR control_mode={control_mode}; expected 0 or 2") from exc
        now_ns = time.monotonic_ns() if timestamp_ns is None else int(timestamp_ns)
        if now_ns < 0:
            raise ValueError("timestamp_ns must be non-negative")
        with self._lock:
            previous = self._mode
            changed = current != previous
            if changed:
                self._generation += 1
            self._mode = current
            self._last_signal_ns = now_ns
            return ModeTransition(
                previous=previous,
                current=current,
                changed=changed,
                takeover_started=changed and current is ControlMode.VR,
                takeover_ended=changed and previous is ControlMode.VR,
            )

    def snapshot(self, *, now_ns: int | None = None) -> VRSignalSnapshot:
        current_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
        with self._lock:
            if self._last_signal_ns is None:
                age_seconds = None
                fresh = False
            else:
                age_seconds = max(0.0, (current_ns - self._last_signal_ns) / 1e9)
                fresh = age_seconds <= self._signal_timeout_seconds
            return VRSignalSnapshot(
                mode=self._mode,
                intervention_active=self._mode is ControlMode.VR and fresh,
                signal_fresh=fresh,
                signal_age_seconds=age_seconds,
                generation=self._generation,
                signal_timestamp_ns=self._last_signal_ns,
            )

    def run_if_policy_control(self, callback: Callable[[], None], *, now_ns: int | None = None) -> VRSignalSnapshot:
        """Atomically perform the final publish only under fresh POLICY control."""
        current_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
        with self._lock:
            if self._last_signal_ns is None:
                age_seconds = None
                fresh = False
            else:
                age_seconds = max(0.0, (current_ns - self._last_signal_ns) / 1e9)
                fresh = age_seconds <= self._signal_timeout_seconds
            snapshot = VRSignalSnapshot(
                mode=self._mode,
                intervention_active=self._mode is ControlMode.VR and fresh,
                signal_fresh=fresh,
                signal_age_seconds=age_seconds,
                generation=self._generation,
                signal_timestamp_ns=self._last_signal_ns,
            )
            if snapshot.signal_fresh and snapshot.mode is ControlMode.POLICY:
                callback()
            return snapshot


@dataclasses.dataclass(frozen=True)
class GateDecision:
    publish_policy_action: bool
    intervention_active: bool
    blocked_reason: str | None
    snapshot: VRSignalSnapshot


@dataclasses.dataclass(frozen=True)
class PolicyPublishResult:
    published: bool
    blocked_reason: str | None
    snapshot: VRSignalSnapshot


class VRInterventionGate:
    """Fail-closed policy/VR control gate."""

    def __init__(self, state_machine: VRInterventionStateMachine) -> None:
        self._state_machine = state_machine

    def decide(self, *, now_ns: int | None = None) -> GateDecision:
        snapshot = self._state_machine.snapshot(now_ns=now_ns)
        if not snapshot.signal_fresh:
            return GateDecision(False, False, "vr_signal_missing_or_stale", snapshot)
        if snapshot.mode is ControlMode.VR:
            return GateDecision(False, True, None, snapshot)
        if snapshot.mode is ControlMode.POLICY:
            return GateDecision(True, False, None, snapshot)
        return GateDecision(False, False, "unknown_control_mode", snapshot)

    def publish_policy_action_if_allowed(
        self,
        action: Any,
        publisher: Callable[[np.ndarray], None],
        *,
        action_dim: int = R1PRO_ACTION_DIM,
        now_ns: int | None = None,
    ) -> PolicyPublishResult:
        action_array = np.asarray(action, dtype=np.float32).reshape(-1)
        if action_array.shape != (action_dim,):
            raise ValueError(f"policy action must have shape ({action_dim},), got {action_array.shape}")
        if not np.all(np.isfinite(action_array)):
            raise ValueError("policy action contains NaN or Inf")
        published = False

        def guarded_publish() -> None:
            nonlocal published
            publisher(action_array.copy())
            published = True

        snapshot = self._state_machine.run_if_policy_control(guarded_publish, now_ns=now_ns)
        if published:
            reason = None
        elif not snapshot.signal_fresh:
            reason = "vr_signal_missing_or_stale"
        elif snapshot.mode is ControlMode.VR:
            reason = "vr_intervention_active"
        else:
            reason = "unknown_control_mode"
        return PolicyPublishResult(published, reason, snapshot)


@dataclasses.dataclass(frozen=True)
class ActionCapture:
    """One strict absolute intervention_action in the configured physical layout."""

    values: np.ndarray | None
    valid: bool
    strict_training_valid: bool
    source: str
    reason: str | None
    timestamp_ns: int | None
    component_timestamps_ns: dict[str, int] = dataclasses.field(default_factory=dict)
    control_generation: int | None = None

    @classmethod
    def invalid(cls, reason: str, *, source: str = "unavailable") -> "ActionCapture":
        return cls(None, False, False, source, reason, None)


@dataclasses.dataclass(frozen=True)
class _TimedComponent:
    values: np.ndarray
    timestamp_ns: int


class R1ProActionAssembler:
    """Capture native left-first 16D or legacy right-first 20D VR targets."""

    def __init__(self, *, action_layout: str = LAYOUT_20D) -> None:
        self.action_layout = canonical_layout(action_layout)
        self.action_dim = physical_dim(self.action_layout)
        self.component_order = (
            ("left_arm", "left_gripper", "right_arm", "right_gripper")
            if self.action_layout == LAYOUT_16D
            else R1PRO_COMPONENT_ORDER
        )
        self.source = f"vr_target{self.action_dim}"
        self._lock = threading.RLock()
        self._targets: dict[str, _TimedComponent] = {}

    @staticmethod
    def _validate_component(name: str, values: Any, timestamp_ns: int) -> _TimedComponent:
        if name not in R1PRO_COMPONENT_DIMS:
            raise KeyError(f"Unknown R1Pro action component: {name}")
        array = np.asarray(values, dtype=np.float32).reshape(-1)
        expected = R1PRO_COMPONENT_DIMS[name]
        if array.shape != (expected,):
            raise ValueError(f"{name} must have shape ({expected},), got {array.shape}")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} contains NaN or Inf")
        if timestamp_ns < 0:
            raise ValueError("timestamp_ns must be non-negative")
        return _TimedComponent(array.copy(), int(timestamp_ns))

    def update_target(self, name: str, values: Any, *, timestamp_ns: int | None = None) -> None:
        timestamp = time.monotonic_ns() if timestamp_ns is None else int(timestamp_ns)
        component = self._validate_component(name, values, timestamp)
        with self._lock:
            self._targets[name] = component

    def clear_targets(self) -> None:
        with self._lock:
            self._targets.clear()

    def capture_target(
        self,
        *,
        now_ns: int | None = None,
        max_age_seconds: float = 0.2,
        max_skew_seconds: float = 0.1,
    ) -> ActionCapture:
        current_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
        with self._lock:
            targets = dict(self._targets)
        missing = [name for name in self.component_order if name not in targets]
        if missing:
            return ActionCapture.invalid(f"missing_components:{','.join(missing)}", source=self.source)
        timestamps = {name: targets[name].timestamp_ns for name in self.component_order}
        oldest = min(timestamps.values())
        newest = max(timestamps.values())
        age_seconds = max(0.0, (current_ns - oldest) / 1e9)
        skew_seconds = (newest - oldest) / 1e9
        if age_seconds > max_age_seconds:
            return ActionCapture.invalid(
                f"stale_components:age={age_seconds:.6f}s>max={max_age_seconds:.6f}s",
                source=self.source,
            )
        if skew_seconds > max_skew_seconds:
            return ActionCapture.invalid(
                f"unsynchronized_components:skew={skew_seconds:.6f}s>max={max_skew_seconds:.6f}s",
                source=self.source,
            )
        action = np.concatenate([targets[name].values for name in self.component_order]).astype(np.float32)
        if action.shape != (self.action_dim,):
            return ActionCapture.invalid(f"assembled_shape:{action.shape}", source=self.source)
        return ActionCapture(
            values=action,
            valid=True,
            strict_training_valid=True,
            source=self.source,
            reason=None,
            timestamp_ns=newest,
            component_timestamps_ns=timestamps,
        )
