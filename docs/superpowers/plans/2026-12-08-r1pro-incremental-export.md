# R1 Pro incremental LeRobot export implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans task-by-task. Steps use checkbox syntax.

**Goal:** Repeating the existing conversion command appends only new accepted episodes, preserving the old episode IDs and media.

**Architecture:** Validate a local export snapshot and stable raw episode identities. Continue the installed LeRobot v2.1 writer from metadata in an isolated sibling directory with copied metadata and hard-linked old payloads. Publish complete output using Linux atomic directory exchange; a stable sibling flock serializes converter processes. Keep the current v4 RECAP provenance/report schemas and add a separate incremental fingerprint index.

**Tech stack:** Python, local LeRobot v2.1, PyArrow/PyAV, POSIX flock, Linux renameat2, pytest.

**Spec:** User explicitly requested implementation on 2026-12-08, and clarified that round 1 remains open for collection/conversion until first-round training. Same CLI must continue exporting without requiring a new output name.

## Constraints and decisions

- Existing RLinf checkout, uncommitted edits; do not touch OpenPI, environments, actual recordings or converted datasets.
- Existing accepted-root path plus category-relative episode path is the identity, never basename or discovery position. Missing/reused known raw episodes are rejected.
- New index stores source fingerprints; legacy v4 outputs are adopted by cross-checking temporal audit and numeric parquet against raw trajectories. Old image history without a saved hash cannot be reconstructed; document this limitation.
- FPS, layout, features/storage, H50, temporal tolerances, source root and round/policy must remain compatible; preserve task IDs and cumulative stats.
- No-new-data is a non-mutating no-op. New-data append to a frozen/derived-label dataset fails rather than deleting or silently leaving stale returns/advantages.
- No network/HF fallback, old-media decode or re-encoding. Temporary writes are isolated; failed append leaves the original dataset intact. Never overwrite arbitrary existing directories.
- Linux atomic exchange is required for replacing an existing output. Unsupported filesystems fail safely instead of falling back to a non-atomic two-rename update.
- Stop recording/training/readers during conversion. Converter locks protect against other converters, not unrelated external writers.

## Review focus

1. Legacy v4 output adoption, duplicate category basenames, and newly inserted paths sorting before old episodes. The initially audited 18-episode formal output is not an automated test fixture.
2. Idempotence, frozen labels, changed source/settings, malformed metadata and existing output symlinks.
3. Video encoder/write/publish exceptions and retries must preserve original bytes and IDs.
4. Correct frame/global/task indices, complete stats/provenance/report and training-loader compatibility for 16D/20D and image/video.
5. Lock and hardlink isolation: mutable metadata is copied, old payloads are never overwritten, no ambiguous fallback publication.

## Task 1: Incremental export with offline evidence

**Files:** `myscripts/record_tools/finalize_lerobot_dataset.py`, new `myscripts/record_tools/recap_export_transaction.py`, new `tests/unit_tests/test_r1pro_incremental_export.py`.

- [x] Add failing tests for append/idempotence, preserving old media/index/task identities, and legacy adoption.
- [x] Implement transactional snapshot/publish and write-only local LeRobot resume; extend provenance/report/sidecar cumulatively.
- [x] Add and verify source/settings/derived-label rejection, fault recovery, locking and successful retry tests.
- [x] Run the entire hardware-independent R1 Pro CPU suite, including actual small AV1 encodes and loader checks. No formal dataset conversion.

## Task 2: User instructions and final review

- [x] Update three conversion guides under `readme/数据转换功能.md/` and current deployment notes with same-command append, freeze-before-training and failure semantics.
- [x] Record round ID as a collection-round convention, not an automatic training count; do not merge different source roots implicitly.
- [x] Review the whole uncommitted change with a fresh read-only reviewer; validate shell snippets, Ruff and diff.

## Ledger

- Read-only audit: current installed v2.1 writer can resume metadata-only without loading old media. `save_episode()` mutates metadata before all checks complete, hence isolated staging is required.
- No task action converted, moved, deleted or modified real recordings/exports. During read-only checks the initially observed formal export and accepted episodes disappeared from their original paths through an external workflow; therefore final verification uses isolated synthetic fixtures, not the initial 18-episode export. This limitation was reported to the user.
- TDD: initial append/legacy/no-op tests failed on the old `FileExistsError` behavior. Review regressions then reproduced unsafe absolute templates/residual images, incomplete statistics, external source references, and missing round/policy labels. Known historical v4 variants initially failed on their older audit fields; all were fixed and retested.
- Read-only review: corrected six Important findings in one implementation pass. Standard relative v2.1 templates and chunk size are mandatory; future-episode image residuals are rejected before writer creation; raw references must remain inside the fingerprinted tree; round/policy identity treats missing labels as distinct; numeric per-episode statistics must be complete; compatibility recognizes the exact `0fc8062c` and `228a9f67` field variants without weakening common audit checks. Also removed repeated cumulative-report reads inside the append loop.
- Fresh final verification: **338 passed, 624 warnings, 26.01 s**, including **44 incremental-export tests**. Actual AV1 and image storage, 16D/20D, no-op hashes/mtimes, failure rollback/retry, frozen labels and metadata guards are covered. After append, returns are `[-2, -1, 0, -300, 0]` on the five-frame fixture; ValueDataset joins all five frames and the official SFT loader yields `(1,32)` state and `(1,50,32)` actions for both layouts/storage modes. This is loader compatibility, not model training or real-robot validation.
- Test-harness note: the official SFT iterator repeats indefinitely, even with evaluation ordering; integration tests consume its reported five batches explicitly instead of materializing an unbounded iterator.
- Three touched Python files pass Ruff lint; new helper/test files pass Ruff formatting. New converter blocks were formatted without reformatting unrelated legacy code. `git diff --check` passes. Existing lint configuration emits four preview-rule notices; the test run reports dependency/CPU-environment warnings.
- Uncommitted, in-place changes only. No OpenPI, environment, checkpoint, ROS launch, formal-data conversion or training action was performed.

Final regression command:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1 \
PYTHONPATH=src:packages/openpi-client/src:.:tests/unit_tests \
.venv/bin/python -m pytest tests/unit_tests/test_r1pro_*.py \
  -q --tb=short --show-capture=no --disable-warnings
```
