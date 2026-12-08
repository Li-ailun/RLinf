# Native16 cumulative dataset defaults — implementation plan

> **For agentic workers:** Use `superpowers:executing-plans` inline. Leave changes uncommitted in the existing checkout as requested by the user.

**Goal:** Default the native16 RECAP launcher to all completed, real rollout datasets for the anchor dataset's exact task and physical layout, with one frozen collection across returns/value/advantages/CFG.

**Architecture:** A CPU-only metadata selector discovers immediate children of an explicit training root (default: anchor's parent), validates provenance, excludes held-out sources, rejects duplicate episodes, and persists a versioned manifest in the log directory. A launcher preflight composes Hydra overrides without mutating the user's config, then passes the frozen explicit dataset list to the existing stages. Direct entrypoints reject unresolved collection recipes instead of silently training the anchor only.

**Tech Stack:** Python, pathlib/json, Hydra/OmegaConf, existing native16 validator, pytest.

**Spec (user-approved):** Same task and same action layout only; all completed rounds; one frozen list for all four stages; exclude temporary exports, dry-run, evaluation data and duplicate copies. Do not change weights, RTC, training steps, recorded data, OpenPI, or the user's root readme.md. Explicit lists and single-dataset operation remain available.

## Global constraints

- Work in `/home/lixiang/PROJECT/RLinf`; no commits, training, ROS, downloads, or real-data writes during implementation.
- Keep the legacy 20D path unchanged. Native16 is left-first physical 16D, H50, 15 Hz.
- Discovery is shallow and metadata-based, never a workspace-wide search.
- Keep validation data out of training; reject ambiguous or overlapping exports.
- Freeze by collection tag; a new collection/tag is required to add rounds or change data.
- Preserve explicit overrides, sample weights, optimizer/model configuration and sidecar semantics.

## Review focus

1. Different task/layout, hidden or incomplete exports, and unsafe provenance.
2. Duplicate real paths, source copies and overlapping staging episode IDs; evaluation aliases.
3. Added rounds or changed datasets between stages, tags, or resume attempts.
4. CLI/Hydra precedence, paths containing spaces, explicit opt-out and direct-entrypoint guard.
5. Return scale across the full collection; missing stage inputs; read-only preview.

## Task 1: Selection and frozen collection

**Files:** create `rlinf/utils/r1pro_training_collection.py` and `tests/unit_tests/test_r1pro_training_collection.py`.

**Interface:** `prepare_collection(cfg, stage, *, freeze=False) -> dict` returns dataset entries, records, manifest path and version metadata without modifying cfg; `require_prepared_collection(cfg, stage)` checks the launch contract.

- [x] Write behavioral tests for two-round discovery, exclusions, duplicate rejection, freezing, changed data, missing sidecars and explicit mode.
- [x] Run tests and observe failure from the missing implementation.
- [x] Implement metadata-only selection and atomic manifest persistence; keep stage validation before freezing.
- [x] Re-run selection tests and existing native CFG config tests.

## Task 2: Launcher, configuration and documentation

**Files:** create `toolkits/recap_r1pro/prepare_native16_collection.py` and shared collection YAML; modify native16 launcher, four native16 recipes, four entrypoints, config tests and `toolkits/recap_r1pro/NATIVE_CFG.md`.

**Interface:** launcher preflight emits one Hydra list override plus manifest/resolved overrides; preview and return-range modes exit before models, Ray or writes. Four training entrypoints use the read-only guard.

- [x] Add failing tests for actual launcher preview and identical selected paths across four composed recipes.
- [x] Wire defaults/preflight/guards, keeping explicit user lists authoritative.
- [x] Document cumulative roots, frozen manifests, new tags, common return extrema and explicit mode.
- [x] Run targeted regressions, lint, shell syntax and diff checks; attempt the project-wide suite and report environment/hardware limitations by name.
- [x] Obtain one fresh read-only review and address important findings with RED→GREEN tests.

## Execution notes

- Baseline: 11 native CFG config tests passed with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`.
- The unmodified default pytest command fails during ROS launch_testing plugin import because `lark` is absent. Disable external plugin autoload for task tests; do not install or alter environments.
- User approved in-place edits; no worktree or commit is created.
