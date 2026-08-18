#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Terminal state machine for R1 Pro RECAP rollout + intervention collection."""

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
    """Operator-visible lifecycle for one recorded attempt."""

    READY = "ready"
    RUNNING = "running"
    PAUSED = "paused"
    RESETTING = "resetting"
    AWAITING_DISPOSITION = "awaiting_disposition"
    EMERGENCY_STOP = "emergency_stop"
    STOPPED = "stopped"


class EpisodeOutcome(str, Enum):
    SUCCESS = "success"
    FAILURE = "failure"


class EpisodeDisposition(str, Enum):
    ACCEPT = "accept"
    DISCARD = "discard"
    QUIT = "quit"


class ControlAction(str, Enum):
    START = "start"
    SET_OUTCOME = "set_outcome"
    REQUEST_RESET = "request_reset"
    DISPOSITION = "disposition"
    EMERGENCY_STOP = "emergency_stop"
    QUIT = "quit"


@dataclass(frozen=True)
class ControlEvent:
    action: ControlAction
    outcome: EpisodeOutcome | None = None
    disposition: EpisodeDisposition | None = None


class EpisodeKeyboardController:
    """Enforce Enter -> S/F pause -> R reset -> A/D/Q -> Enter/Q.

    S/F is the exact episode boundary: once pressed, the controller leaves
    RUNNING immediately.  The ROS loop therefore cannot publish or record
    another behavior tick until a new episode is explicitly started.
    """

    def __init__(self) -> None:
        self.phase = EpisodePhase.READY
        self.outcome: EpisodeOutcome | None = None

    def handle_key(self, key: str) -> ControlEvent | None:
        normalized = key.lower()

        if key == "\x1b" and self.phase == EpisodePhase.RUNNING:
            self.phase = EpisodePhase.EMERGENCY_STOP
            return ControlEvent(ControlAction.EMERGENCY_STOP)

        if self.phase == EpisodePhase.READY:
            if key in {"\r", "\n", " "}:
                self.phase = EpisodePhase.RUNNING
                self.outcome = None
                return ControlEvent(ControlAction.START)
            if normalized == "q":
                self.phase = EpisodePhase.STOPPED
                return ControlEvent(ControlAction.QUIT)
            return None

        if self.phase == EpisodePhase.RUNNING:
            outcome = {
                "s": EpisodeOutcome.SUCCESS,
                "f": EpisodeOutcome.FAILURE,
            }.get(normalized)
            if outcome is not None:
                self.outcome = outcome
                self.phase = EpisodePhase.PAUSED
                return ControlEvent(ControlAction.SET_OUTCOME, outcome=outcome)
            # R is intentionally illegal while RUNNING.  S/F must first seal
            # the recording boundary so reset commands can never enter data.
            return None

        if self.phase in {EpisodePhase.PAUSED, EpisodePhase.EMERGENCY_STOP}:
            if normalized == "r":
                return ControlEvent(ControlAction.REQUEST_RESET)
            return None

        if self.phase == EpisodePhase.AWAITING_DISPOSITION:
            disposition = {
                "a": EpisodeDisposition.ACCEPT,
                "d": EpisodeDisposition.DISCARD,
                "q": EpisodeDisposition.QUIT,
            }.get(normalized)
            if disposition is not None:
                return ControlEvent(ControlAction.DISPOSITION, disposition=disposition)
            return None

        return None

    def begin_reset(self) -> None:
        if self.phase not in {EpisodePhase.PAUSED, EpisodePhase.EMERGENCY_STOP}:
            raise RuntimeError(f"Cannot begin reset from phase {self.phase}")
        self.phase = EpisodePhase.RESETTING

    def complete_reset(self) -> None:
        if self.phase != EpisodePhase.RESETTING:
            raise RuntimeError(f"Cannot complete reset from phase {self.phase}")
        self.phase = EpisodePhase.AWAITING_DISPOSITION

    def complete_disposition(self, *, quit_round: bool) -> None:
        if self.phase != EpisodePhase.AWAITING_DISPOSITION:
            raise RuntimeError(f"Cannot complete disposition from phase {self.phase}")
        self.outcome = None
        self.phase = EpisodePhase.STOPPED if quit_round else EpisodePhase.READY


class TerminalKeyReader:
    """Read single keys on a background thread without requiring a GUI window."""

    def __init__(self) -> None:
        self._events: queue.SimpleQueue[str] = queue.SimpleQueue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._fd: int | None = None
        self._original_attributes = None

    def start(self) -> None:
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
        keys = []
        while True:
            try:
                keys.append(self._events.get_nowait())
            except queue.Empty:
                return keys

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._fd is not None and self._original_attributes is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._original_attributes)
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
