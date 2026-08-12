#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Terminal keyboard state machine for classified R1 Pro rollout episodes."""

from __future__ import annotations

import os
import queue
import select
import sys
import termios
import threading
import tty
from dataclasses import dataclass
from enum import Enum


class EpisodePhase(str, Enum):
    """Operator-visible lifecycle of one rollout episode."""

    READY = "ready"
    RUNNING = "running"
    FINALIZING = "finalizing"
    RESET_REQUIRED = "reset_required"
    RESETTING = "resetting"
    EMERGENCY_STOP = "emergency_stop"
    STOPPED = "stopped"


class EpisodeDecision(str, Enum):
    """Terminal operator classification for a recorded episode."""

    SUCCESS = "success"
    FAILURE = "failure"
    DISCARD = "discard"


class ControlAction(str, Enum):
    """Action emitted to the ROS rollout loop."""

    START = "start"
    FINALIZE = "finalize"
    EMERGENCY_STOP = "emergency_stop"
    QUIT = "quit"
    RESET = "reset"


@dataclass(frozen=True)
class ControlEvent:
    """A debounced episode-control event."""

    action: ControlAction
    decision: EpisodeDecision | None = None


class EpisodeKeyboardController:
    """Translate keys into legal, explicit episode state transitions."""

    def __init__(self) -> None:
        self.phase = EpisodePhase.READY

    def handle_key(self, key: str) -> ControlEvent | None:
        """Consume one key and return an event only for a legal transition."""
        normalized = key.lower()
        if key == "\x1b":
            self.phase = EpisodePhase.EMERGENCY_STOP
            return ControlEvent(ControlAction.EMERGENCY_STOP)

        if self.phase == EpisodePhase.READY:
            if key in {"\r", "\n", " "}:
                self.phase = EpisodePhase.RUNNING
                return ControlEvent(ControlAction.START)
            if normalized == "q":
                self.phase = EpisodePhase.STOPPED
                return ControlEvent(ControlAction.QUIT)
            return None

        if self.phase == EpisodePhase.RUNNING:
            decisions = {
                "s": EpisodeDecision.SUCCESS,
                "f": EpisodeDecision.FAILURE,
                "d": EpisodeDecision.DISCARD,
            }
            if normalized in decisions:
                self.phase = EpisodePhase.FINALIZING
                return ControlEvent(ControlAction.FINALIZE, decisions[normalized])
            return None

        if (
            self.phase
            in {
                EpisodePhase.RESET_REQUIRED,
                EpisodePhase.EMERGENCY_STOP,
            }
            and normalized == "r"
        ):
            self.phase = EpisodePhase.RESETTING
            return ControlEvent(ControlAction.RESET)
        return None

    def complete_finalize(self) -> None:
        """Return to READY only after the episode writer has committed data."""
        if self.phase != EpisodePhase.FINALIZING:
            raise RuntimeError(f"Cannot complete finalize from phase {self.phase}")
        self.phase = EpisodePhase.RESET_REQUIRED

    def complete_reset(self) -> None:
        """Return to READY after the physical reset interval has elapsed."""
        if self.phase != EpisodePhase.RESETTING:
            raise RuntimeError(f"Cannot complete reset from phase {self.phase}")
        self.phase = EpisodePhase.READY


class TerminalKeyReader:
    """Read single keys on a background thread without requiring a GUI window."""

    def __init__(self) -> None:
        self._events: queue.SimpleQueue[str] = queue.SimpleQueue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._fd: int | None = None
        self._original_attributes = None

    def start(self) -> None:
        """Put stdin into cbreak mode and start the non-blocking reader."""
        if self._thread is not None:
            return
        if not sys.stdin.isatty():
            raise RuntimeError("Keyboard episode control requires an interactive TTY")
        self._fd = sys.stdin.fileno()
        self._original_attributes = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def poll(self) -> list[str]:
        """Return all queued keys without blocking the ROS control timer."""
        keys = []
        while True:
            try:
                keys.append(self._events.get_nowait())
            except queue.Empty:
                return keys

    def close(self) -> None:
        """Stop the reader and restore the original terminal settings."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._fd is not None and self._original_attributes is not None:
            termios.tcsetattr(
                self._fd,
                termios.TCSADRAIN,
                self._original_attributes,
            )
        self._fd = None
        self._original_attributes = None

    def _run(self) -> None:
        assert self._fd is not None
        while not self._stop.is_set():
            readable, _, _ = select.select([self._fd], [], [], 0.1)
            if readable:
                value = os.read(self._fd, 1)
                if value:
                    self._events.put(value.decode(errors="ignore"))
