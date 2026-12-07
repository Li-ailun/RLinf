# R1 Pro screwdriver inference entry implementation plan

> **For agentic workers:** Use superpowers:executing-plans for this small, single-task adaptation; keep the user's existing uncommitted work.

**Goal:** Run the converted b394-3000 policy with screwdriver stats and prompt through the existing native16 inference/collection chain.

**Architecture:** Add an explicit norm-stats file option to the plain native16 server and two task-specific shell profiles delegating to the existing native16 scripts. Preserve generic 7000/legacy20 defaults and all control algorithms.

**Tech Stack:** Bash, argparse, existing OpenPI/RLinf transforms, CPU pytest.

**Spec:** User request, 2026-12-07: checkpoint `checkpoints/openpi/pi05-r1pro-16d-fp32-b394-3000`; asset `lixiang/hang_screwdriver_on_tool_rack_16d/norm_stats.json`; prompt `hang screwdriver on tool rack`; reuse RTC, async, smoothing, VR and rollout.

## Global constraints

- Work in the current RLinf directory, leave changes uncommitted as previously requested.
- No OpenPI, environment, checkpoint, original dataset, or user-maintained readme edits.
- No ROS/server startup or real robot operation in automated verification.
- Preserve FP32, native16 left-first layout, model dimension 32 and horizon 50.
- Do not change CFG training or checkpoint-bound CFG assets in this task.

## Review focus

- Explicit stats must reach the model transforms, not silently fall back to plates assets.
- Missing/malformed/20D stats must fail before model allocation.
- The new stats argument must not bypass trained CFG asset binding or be ignored by legacy20.
- Collector prompt and policy identity must match the new task; data must use a separate root.
- Shell forwarding must retain existing RTC/smoothing/layout defaults and never imply `--execute`.

## Task 1: Select the screwdriver model end to end

**Files:** Modify `myscripts/inference_tools/serve_r1pro_policy.py`; create `myscripts/inference_tools/run_r1pro_screwdriver_server.sh`, `myscripts/record_tools/run_r1pro_screwdriver_rollout.sh`; extend `tests/unit_tests/test_r1pro_native_rtc.py` and `test_r1pro_dual_interface_launchers.py`; document commands in `toolkits/recap_r1pro/SCREWDRIVER_B394.md`.

**Interface:** `--norm-stats-path PATH` selects an existing `norm_stats.json` only for `--backend native16`. Omission preserves existing defaults. New profiles delegate to existing native16 profiles; collector defaults to `datasets/r1pro_recap_screwdriver_b394_3000`, policy ID `pi05-r1pro-16d-fp32-b394-3000`, and the specified prompt.

- [x] Add CPU tests for explicit stats selection, missing/invalid assets, and rejection for other backends; run and observe expected failures.
- [x] Add executable shell-profile tests with inert final delegates, including argument overrides and no implicit execution; observe expected failures.
- [x] Implement the minimal server option and two profiles; rerun both test files.
- [x] Document exact two-terminal commands, data destination, and preserved behavior/verification limits.
- [x] Run relevant CPU regression, shell syntax, lint, and broader safe suite checks; record any environment limitations without installing dependencies.
- [x] Obtain independent review and leave all changes uncommitted.

## Execution notes

The user already specified the desired switch and asked to continue implementation. Task-specific profiles are an implementation choice to preserve the working 7000 and 20D entry points. No additional algorithm design is needed.

Verification: expected RED (10 missing-feature failures, then 2 backend-specific rejection failures); GREEN 45 targeted tests; all 231 R1 Pro CPU tests pass; 752 repository unit tests collect. Broader distributed/GPU/ROS tests were not executed. Ruff check/format, shell syntax and `git diff --check` pass. Actual b394 asset/header verifier reports PASS again; the new server wrapper's `--help` exits without starting a server.

Test-environment ruling: the ambient ROS pytest auto-plugin fails on missing `lark`. Disable automatic plugin loading and set the repository Python paths for test processes only; no dependency installation or environment edits. Nonfinite test stats serialize to null, so the existing finite-value guard now rejects nonnumeric arrays with the same clear validation error.

Independent review found no blocking issue. Minor deferred: the new entry test verifies the real data factory at the model-allocation boundary rather than exercising the full production eval-builder wiring. Current wiring was traced to both Normalize and Unnormalize. Full GPU inference, real-robot latency/success and unrelated preexisting CFG modifications were outside this review; no claims of verification are made for them.

User follow-up: additionally create three per-model command documents under the existing directory `readme/推理功能.md/`; do not edit existing user-maintained files. Documentation writing is tracked by the three new files themselves.
