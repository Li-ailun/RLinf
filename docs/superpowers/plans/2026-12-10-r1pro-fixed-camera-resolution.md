# R1 Pro fixed camera resolution implementation plan

> **For agentic workers:** Use superpowers:executing-plans and test-driven-development; leave changes uncommitted in the current checkout.

**Goal:** All newly exported R1 Pro LeRobot images/videos use head 640×360 and wrists 640×480 in both 16D/20D layouts.

**Architecture:** Match OpenPI's Pillow RGB + conditional Lanczos resize; already matching inputs skip resize. Keep strict image decoding, bounded workers/queues and per-episode commits. Reject incompatible existing exports without rewriting them or touching raw recordings.

**Tech Stack:** Existing Python, Pillow, LeRobot v2.1, PyAV, pytest.

**Spec:** User instruction on 2026-12-10: inherit OpenPI fixed camera sizes, check each image first, resize only when necessary. This is a small, fully specified follow-up to the preceding comparison, not a new design request.

## Global Constraints

- Width×height: head 640×360; left/right wrists 640×480. Same policy for image/video storage and 16D/20D.
- Preserve RGB/channel order; no crop/pad; use Pillow LANCZOS like OpenPI.
- User clarification: preserve scene geometry/field of view. Require head source aspect 16:9 and wrist source aspect 4:3; reject anomalous ratios without stretching/deleting. For 1920×1080→640×360 both axes scale by 1/3.
- Do not modify OpenPI, environments, raw recordings, labels, timestamps, actions, or existing datasets. Test only temporary fixtures.
- Keep corrupted-image rejection before automatic source deletion and preserve existing memory protections.
- Existing nonconforming output must fail before any raw deletion/publication; user can select a new output directory.

## Review Focus

- Already matching input must skip resampling (pixel identity before video compression).
- Nonmatching and mixed source resolutions must produce fixed outputs.
- Only same-aspect source resolutions may normalize; invalid aspect ratios must fail without source deletion.
- Image/video metadata and decoded video dimensions must agree.
- Existing incompatible output must fail without source deletion or existing byte changes.
- Success/failure/VR/action labels, dense numbering and incremental append must remain intact.

## Task 1: Export normalization and compatibility

**Files:** `myscripts/record_tools/finalize_lerobot_dataset.py`; new `tests/unit_tests/test_r1pro_export_resolution.py`; existing video/incremental/memory export tests.

- [x] Add failing tests for conditional resize, both output types/layouts, decoded dimensions, incompatible existing export, and preserving raw bytes.
- [x] Run tests and verify failures reflect missing normalization.
- [x] Add fixed HWC camera shapes and `read_rgb(path, target_shape)` using conditional Pillow RGB/LANCZOS. Use fixed shapes when building datasets; preflight still fully decodes original images but does not reject valid resizable input.
- [x] Reject incompatible existing camera metadata and check new encoded video dimensions/frame counts. Update old tests that intentionally expected arbitrary resolutions.
- [x] Run resolution/export tests and full R1 Pro regression; attempt whole-repository pytest and report unrelated blockers. Run Ruff/diff checks.

## Task 2: Documentation and final review

**Files:** three guides under `readme/数据转换功能/`, `toolkits/recap_r1pro/DUAL_INTERFACE.md`.

- [x] Document fixed dimensions, conditional Lanczos resize, unchanged raw sources, unchanged commands, and incompatible-existing-output behavior.
- [x] Obtain fresh read-only review of the complete diff, address important findings with tests, then hand off without converting formal data or committing Git.

Final verification:432 R1 Pro tests passed; full-repository pytest blocked by6 hardware/environment collection errors (Gymnasium, pyrealsense2 and Ray), recorded in the task ledger. Fresh review approved implementation; regression includes mixed same-aspect input sizes. No formal conversion or Git commit performed.
