# R1 Pro gripper opt-in implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** All current R1 Pro task launch commands default to no gripper stabilization, with documented explicit controls.

**Architecture:** Keep the existing client-side algorithm unchanged. Remove automatic activation from the native16 profile and current 20D commands, add an explicit disable override to the shared client, and log the effective state. Document the current CLI rather than inventing new inference functionality.

**Tech Stack:** Bash, Python argparse, pytest, Markdown.

**Spec:** User request on 2026-12-08: default gripper gate OFF for all task inference entries; document explicit options under `readme/推理端显式指令的功能/` and identify other existing features.

## Global constraints

- Work in the existing RLinf checkout; leave changes uncommitted as requested previously.
- No OpenPI, environment, checkpoint, dataset, ROS service or robot changes.
- Do not rewrite sealed RTC backups or historical experiment snapshots.
- Preserve existing RTC, async timing, crossfade, EMA, VR, reset, safety and rollout behavior.
- Retain the existing 7/7 and 20/60 native16 gate tuning for explicit opt-in; the generic parser's lock default remains 0 and docs must distinguish it.
- `--enable-gripper-stabilizer` and new `--disable-gripper-stabilizer` share a destination; the last explicit switch wins, with default False.

## Review focus

- Native16 and screwdriver wrappers must not silently activate the gate.
- Explicit activation must still hold both grippers until seven confirmation frames and block reversal during the lock.
- Explicit disable must bypass all gate behavior, including intermediate threshold values, for both physical layouts.
- Current 20D documentation must not re-enable the gate; native16 timing remains 15/25, not the legacy 16/20 timing.
- CLI docs must separate server/client options, safe offline checks from ROS-connected dry-run, and optional gates from ordinary safety limits.

## Task 1: Defaults, override and offline regressions

**Files:** `myscripts/record_tools/run_r1pro_native16_rollout.sh`, `myscripts/inference_tools/r1pro_ros_client_node.py`, `tests/unit_tests/test_r1pro_dual_interface_launchers.py`, `tests/unit_tests/test_r1pro_dual_interface_control.py`.

- [x] Update launcher tests to require gate OFF by default, retaining timing and no implicit execute assertions; run and observe failure.
- [x] Add actual client publication tests with fake ROS/network boundaries: both layouts, default OFF, explicit ON, explicit OFF and last-switch precedence, including gate reactivation behavior.
- [x] Remove automatic enable from native16; add argparse disable override and a disabled-state startup log without changing the gate algorithm.
- [x] Run targeted tests, then the complete hardware-independent R1 Pro CPU suite.

## Task 2: Explicit-option documentation and independent review

**Files:** New `readme/推理端显式指令的功能/` guide; three current files in `readme/推理功能.md/`; current `readme/steps_simple.md` command; append current status in `toolkits/recap_r1pro/DUAL_INTERFACE.md`.

- [x] Document opt-in/out examples, wrapper versus parser defaults, RTC/async, crossfade/EMA, safety, diagnostics, recording/VR/reset and relevant server controls.
- [x] Remove gate activation from current default commands and link the guide; retain old dated experiment results as history.
- [x] Run shell syntax, relevant Ruff checks, Markdown command/link checks and git diff checks.
- [x] Request a fresh read-only review; fix blocking findings and record verification.

## Execution ledger

- Scope confirmed by the explicit implementation request; no additional algorithm design or hardware experiment is required.
- User's in-place/uncommitted preference takes precedence over worktree/commit workflow defaults.
- Verification is confined to the hardware-independent R1 Pro CPU suite: the repository-wide distributed/GPU/realworld tests are not safe or necessary to launch for this CLI change.
- RED: the two targeted files reported 17 expected failures / 34 passes (auto-enable still injected, disable switch unknown, missing disabled-state log).
- GREEN: targeted launcher/control tests 51 passed; complete `tests/unit_tests/test_r1pro_*.py` run 291 passed, 264 dependency/CPU warnings, 20.12 seconds. Command: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src:packages/openpi-client/src:.:tests/unit_tests .venv/bin/python -m pytest tests/unit_tests/test_r1pro_*.py -q --tb=short --disable-warnings`.
- Changed test files pass Ruff check/format. Client-wide Ruff still reports four pre-existing findings, confirmed against `git show HEAD:myscripts/inference_tools/r1pro_ros_client_node.py`: copyright notice, import ordering, and two semicolon statements. These unrelated legacy style findings are preserved, not silently called clean.
- Review fix: the initial disabled-gate log incorrectly implied limits were always active even if a user explicitly disabled absolute clipping. Three offline cases (default limits, disabled absolute clip, enabled step limits) failed first; the log now reports actual `configured_abs_clip` and `configured_step_limit`, and all three pass. Help/docs say safety settings are unchanged, not forced ON.
- Final regression after the review fix: **294 passed**, 264 dependency/CPU warnings, 20.13 seconds, using the complete R1 Pro CPU command above. Changed test Ruff/format, three launcher `bash -n` checks and `git diff --check` pass. No active launcher injects `--enable-gripper-stabilizer` automatically.
- Fresh read-only review found no remaining Critical/Important issues. The matching documentation clarification is addressed. Real robot response, physical RTC latency and VR hardware behavior remain untested; neither ROS nor a model server was started. Current task documentation and shortcuts are updated; sealed historical snapshots remain unchanged.
