# R1 Pro bounded-memory per-episode export implementation plan

> **For agentic workers:** Use superpowers:executing-plans for integration and test-driven development for each change. Leave changes uncommitted in the current checkout, as requested.

**Goal:** Preserve each successfully exported episode; delete only explicitly authorized overlong same-source 15 Hz episodes, continue with dense LeRobot indices, and bound conversion image buffering.

**Architecture:** Keep the existing atomic-directory transaction, but commit one episode plus all its metadata/index at a time. Preflight sources without encoding; isolate each production CLI episode conversion in a fresh subprocess and use a bounded, error-propagating image writer. Keep a durable deletion audit outside disposable transactions.

**Tech Stack:** Existing Python 3.11, LeRobot v2.1, PyAV/SVT-AV1, Pillow/OpenCV, pytest. No environment changes.

**Spec:** User approval in this conversation on 2026-12-10: remove abnormal raw episodes automatically, preserve other source names, continue continuous LeRobot numbering, retain completed conversions after failure, prevent accumulating image/worker memory. This document records the implementation decisions; user explicitly asked to proceed, not another approval round.

## Global Constraints

- Do not run real conversion, delete real recordings, touch OpenPI, start ROS/training, or commit Git during implementation/testing.
- Preserve 16D/20D layouts, camera resolution, AV1/yuv420p/CRF30/GOP2, labels, existing payloads, return/advantage freeze protections, and historical v4 adoption.
- Default overlong same-source interval tolerance remains 35 ms at 15 Hz. Never delete on unrelated errors or delete already committed source episodes.
- Source deletion is permanent, constrained to one validated accepted leaf episode, with manifest identity/fingerprint checks and durable intent/result audit. Other source names are not renumbered. A keep/error option disables deletion.
- Use source/output locks; source/output overlap, symlink escape, wrong rate/layout, corrupt/frozen old exports must fail before deletion.
- The CLI uses sequential fresh workers, a bounded image queue (default 16 images), bounded writer count and bounded encoder parallelism. This is not a guarantee against disk failures or arbitrary OS termination.

## Review Focus

- Bad episode plus unrelated validation or media fault must not cause unjustified source deletion.
- Failure at new episode N leaves earlier commits intact; retry neither renumbers nor re-encodes them.
- Empty/all-rejected input, first/last rejected episode, already indexed sources and legacy datasets.
- Queue backpressure, asynchronous write error propagation, zero-thread mode, and worker failure cleanup.
- Full source/root/symlink checks, audit write failure, changed source identity, and freeze detection before destructive effects.

## Task 1: Incremental commits and narrow rejection handling

**Files:** `myscripts/record_tools/finalize_lerobot_dataset.py`, `recap_export_transaction.py`, new `recap_rejected_episode.py`; `tests/unit_tests/test_r1pro_incremental_export.py`, new `test_r1pro_episode_rejection.py`.

- [x] Write and run RED tests for partial success retention/retry, typed time error, safe permanent rejection/continuous output numbering, first/all bad input, opt-out, unrelated errors and safety checks.
- [x] Implement complete non-encoding preflight, typed interval failure, constrained audited deletion and single-episode publication with refreshed metadata.
- [x] Run targeted tests and retain all existing provenance/freeze/layout validations.

## Task 2: Bounded image writer and isolated episode worker

**Files:** new `myscripts/record_tools/recap_export_worker.py`, `tests/unit_tests/test_r1pro_export_memory.py`; integrate into finalizer.

**Interfaces:** `BoundedImageWriter(num_threads=8, max_queue_size=16)` supports `save_image`, `wait_until_done`, `stop`; `write_episode_isolated(input_root, output_root, repo_id, episode_dir, options, previous)` returns `(episodes, frames)`. Workers invoke `_write_dataset` for exactly one source, never `convert_dataset`, never deletion. Parent owns transactions and index publication.

- [x] Prove bounded enqueue blocks producers and propagates write errors with temporary fixtures.
- [x] Implement the fresh subprocess and bounded AV1 resource configuration, preserving format.
- [x] Prove worker success/abnormal exit cleanup and real small video export. Main-loop tests can exercise the in-process API; CLI defaults to subprocess isolation.

## Task 3: Integration, instructions, and regression

**Files:** three task documents under `readme/数据转换功能/`, `toolkits/recap_r1pro/DUAL_INTERFACE.md`.

- [x] Update docs with irreversible rejection semantics, audit path, per-episode resume, bounded queue and worker behavior, and remaining limits.
- [x] Run conversion/loader tests, all R1 Pro tests, lint and full repository pytest collection/run where safe; report unrelated blockers honestly.
- [x] Obtain independent review of deletion/atomicity/memory behavior; fix important findings with RED→GREEN tests.
- [x] Provide unchanged/simple production conversion command in the task guides; handoff must explicitly note no real source data was removed during this task.

Verification: final R1 Pro suite 421 passed; Ruff and documentation Bash syntax checks passed. Whole-repository pytest collection is blocked by the unrelated `gymnasium.envs` import in `toolkits/realworld_check/test_dosw1_controller.py`. Formal sources were only inspected, never converted/deleted. Changes remain uncommitted.
