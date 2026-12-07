# R1 Pro Keyboard Replay Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans for inline implementation and a fresh read-only final review. User explicitly requested implementation in the current RLinf checkout; no commit or worktree switch.

**Goal:** Replace the documented Rerun workflow with an offline OpenCV keyboard viewer like the user's OpenPI reference, with synchronized action/state curves for both grippers and both arm joint0 channels; add torso joint0 only for 20D.

**Architecture:** A lightweight local v2.1 reader loads numeric columns and streams media (PyAV for AV1 MP4, bounded Parquet image batches). A keyboard viewer owns transport state, a cached OpenCV curve panel, and a three-camera layout. No training-stack imports, ROS, network, or runtime OpenPI dependency.

**Tech Stack:** Existing Python, NumPy, pandas/pyarrow, OpenCV, PyAV, pytest.

**Spec:** User's request in this conversation; reference `/home/lixiang/PROJECT/openpi/myscripts/16d/lerobot_tools/replay_lerobot_v21_parquet_images_keyboard.py`, read-only. Keep h/ls/p/n/b/g/i/rate/r/s/q terminal commands and window shortcuts; Space pauses. Proposed display overlays action/state, shows source/outcome/frame, and caches curves so pause does not decode repeatedly.

## Global Constraints

- Edit RLinf only; preserve existing data, original OpenPI scripts/environment and prior code. No robot control or replay publication.
- v2.1 16D left-first and 20D right-first; use metadata channel names when present, validate/fail on ambiguous mappings instead of silently swapping sides.
- Three cameras, embedded image and independent video storage; clean up decoders on replay/switch/exit/error.
- No new dependencies, no commits. CPU/headless checks only in this session; interactive desktop is a user verification boundary.
- Entire repository includes distributed GPU/ROS tests: do not run hardware/service tests. Run the relevant complete R1Pro CPU suite and report that scope explicitly.

## Review Focus

- 16D/20D side mapping, named/reordered fields, mismatched shape/name metadata.
- Frame indices, timestamps, video offsets and single-frame episodes.
- Missing/corrupt media; no stale previous frame substituted for a failed camera.
- Pause/seek/replay/next/previous keep curve cursor on displayed image and close resources.
- Long AV1/image episodes keep image memory bounded and remain usable headlessly for testing.

## Task 1: Local episode/media reader

Files: create `myscripts/lerobots_tools/r1pro_replay_io.py`, `tests/unit_tests/test_r1pro_replay_io.py`.

- [x] Write failing tests for local metadata/episode discovery, numeric ordering, image bytes and AV1 sequential/reverse reads, malformed indices and missing media.
- [x] Implement `ReplayDataset(root)`, `load_episode(episode_index)` and `EpisodeMedia(dataset, episode).read(frame_position)` with context-manager cleanup.
- [x] Run new tests RED then GREEN with offline/bytecode-disabled Python. Keep only one episode's numeric arrays and bounded image batches.

## Task 2: Keyboard transport and synchronized curves

Files: create `myscripts/lerobots_tools/replay_r1pro_lerobot_keyboard.py`, `tests/unit_tests/test_r1pro_keyboard_replay.py`.

- [x] Write failing semantic mapping, plot rendering, transport and CLI tests (no GUI/network).
- [x] Implement default four/five semantic curves, cached canvas and frame cursor; preserve OpenPI-style commands and three-camera arrangement.
- [x] Add `--headless --max-frames N` to exercise the same read/render path without GUI; it does not write media or control robots.
- [x] Run new tests RED then GREEN; run bounded actual 16D AV1 and legacy20 image headless samples.

## Task 3: Documentation and verification

Files: three existing Markdown files in `readme/lerobot数据集可视化功能.md/`.

- [x] Replace Rerun commands with per-model keyboard commands; keep category HTML/TensorBoard sections, document controls, required display, semantic indices and no robot control.
- [x] Verify CLI/help, shell syntax, links, Ruff and complete R1Pro CPU tests; fresh independent read-only review and address significant findings.

## Progress / Rulings

- Baseline: `51ffd899`, clean main. User chose the reference and explicitly requested immediate modification; no additional design approval pause. Existing instructions authorize uncommitted changes in this checkout.
- Ruling: use installed PyAV rather than OpenPI's FFmpeg subprocess helper; retain AV1 support and bounded streaming without extra external process lifecycle or new packages.
- Ruling: create a new dedicated entry and retain old historical viewer; update all three user-facing instructions to the new entry.

## Final verification and review

- Initial RED: reader 10 tests failed on missing module; GREEN 10/10. Viewer RED 12 failed on missing module/entry; GREEN 12/12. Final new-feature coverage is 28 tests after review regressions.
- Independent read-only review found three Important issues. All fixed in one pass: persisted pandas RangeIndex vs physical image row (2 RED tests); reverse stepping decoded from start (video and image-batch RED tests); missing PTS/corrupt decoded frames accepted (2 RED tests). All 6 regressions now pass.
- Video now seeks to preceding keyframes and validates PTS. Image batches use row-group indexing and an eight-batch bounded LRU cache. Initialization also closes partially opened video containers on exceptions.
- Actual local samples: b394 native16 AV1 and legacy20 embedded images both decoded/rendered three frames; the 16D composed canvas was visually inspected from a temporary PNG, not a live GUI. Late-episode native16 video reads at frames 349/348/347 measured 28.40/16.51/11.90 ms in this run, versus roughly 1.5 seconds per backwards step before the fix.
- Final command: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src:packages/openpi-client/src:.:tests/unit_tests .venv/bin/python -m pytest tests/unit_tests/test_r1pro_*.py -q --tb=short --disable-warnings` → **275 passed, 264 dependency warnings, 19.70s**.
- Ruff check/format with preview, CLI help, Markdown Bash syntax/relative links and `git diff --check` pass.
- Final ruling on review boundaries: physical window shortcuts/display and general throughput on other machines remain user desktop verification; no GUI/ROS was launched here. The absent 2500/7000 converted paths are documented prerequisites, not fabricated datasets; 20D support was checked using existing legacy20 data and synthetic fixtures.
- All work remains uncommitted in current RLinf. OpenPI, dataset files, ROS/inference/training code and environment configuration were not changed. No deferred code findings remain; interactive GUI acceptance is still outstanding.
