# R1 Pro Native CFG Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans. Track completion below; leave all changes uncommitted.

**Goal:** Train and redeploy native16 FP32 RECAP CFG without switching to legacy HF.

**Architecture:** Parameter-free CFG native wrapper and shared guided RTC sampler;
native mapping loader with existing RECAP labels; strict checkpoint provenance;
separate configs and explicit serving backend.

**Tech Stack:** PyTorch, existing Pi0 core, FSDP, Hydra, LeRobot v2.1, pytest.

**Spec:** `docs/superpowers/specs/2026-12-04-r1pro-native-cfg-design.md`

## Global Constraints

- Work directly in current RLinf checkout; do not commit or modify OpenPI/envs.
- Do not modify existing checkpoints, datasets, GELU, ROS/RTC timing or user readmes.
- Native16 left-first, internal32, H50, prompt200; FP32 parameters/embeddings/compute.
- Keep legacy20 and plain native16 APIs and defaults working.
- Preserve rollout S/F and intervention forced-positive final labels; no boundary mask.
- No live robot/server, formal training or downloads in automated tests.

## Review Focus

- Trained checkpoint loaded with wrong/missing stats or mistaken for base (Task 2/3).
- Negative and forced-positive frames routed incorrectly, missing/duplicate joins (Task 1/2).
- Guidance velocity/RTC derivative or state-token padding differs from training (Task 1/3).
- FSDP mixed frozen/trainable native blocks and activation checkpointing (Task 1/2).
- New config silently selects legacy interpreter/backend/precision (Task 2/3).

### Task 1: Native CFG model and guided sampler

**Files:** New `rlinf/models/embodiment/openpi_rlinf/cfg_action_model.py`;
modify native `__init__.py`, `utils/model_builders.py`, `rtc_sampler.py`;
new focused native CFG tests. If needed, shared lightweight routing helper and
legacy re-export, without changing semantics.

**Interfaces:** `OpenPiPytorchCFGActionModel` uses the native EvalActionModel
transform API and owns unchanged `model`; `forward(data, noise=None, time=None,
random_values=None)` returns `(scalar_loss, dict)` with legacy CFG count/loss_sum
keys. `sample_actions_native_guided(model, observation, request, *, num_steps,
noise=None, conditional_observation=None, guidance_scale=0.0)` returns model-space
actions; existing `sample_actions_native_rtc` retains compatibility.

- [x] Write RED tests for mixed-label routing, all-negative/all-positive/dropout,
  normalized native observations, real tiny Pi0 backward/SGD, metric sums/counts.
- [x] Implement CFG wrapper/factory task, strict FP32 native loading, positive-only
  guidance validation, expert-only freeze and native wrap boundaries. No core edits.
- [x] Write RED tests for literal CFG velocities w=0/1/2 and RTC mixed-velocity VJP.
- [x] Implement sampler preserving exact plain no-RTC fast path and validate inputs.
- [x] Run focused tests/Ruff, report RED/GREEN and independently review task.

### Task 2: Data/worker, checkpoint provenance and executable training configs

**Files:** `rlinf/data/datasets/recap/cfg_model.py`,
`rlinf/workers/sft/fsdp_cfg_worker.py`, new
`rlinf/utils/r1pro_native_cfg_checkpoint.py`, native configs in
`examples/offline_rl/config/`, and native RECAP launcher in `toolkits/recap_r1pro/`;
new data/checkpoint/config tests.

**Interfaces:** `CFGDataLoaderImpl(..., native=False)` keeps legacy default;
native mappings contain guidance pairs and actions. Shared
`build_cfg_model_transforms(data_config)` replaces exactly one TokenizePrompt.
`save_native_cfg_metadata(actor_dir, model_cfg, data_cfg)` writes
`native_cfg.json` and relative `assets/<asset_id>/norm_stats.json` with SHA256.
`load_native_cfg_metadata(checkpoint_dir)` resolves actor directory, validates
schema/layout/dtypes/horizon/asset hash and returns model config for serving.

- [x] RED tests for real finalized native16 LeRobot, tagged advantage join,
  native CFG batch mapping, delta/absolute/padding, malformed sidecars.
- [x] Implement loader selection, explicit normstats kwargs, native checkpointing
  preservation and strict sidecar validation without changing legacy defaults.
- [x] RED tests for checkpoint manifest/assets roundtrip, mismatch rejection,
  independent output assets, and worker save integration.
- [x] Implement native-only save metadata hook and checked reload/provenance.
- [x] Add separate return/Value/advantage/CFG Hydra configs; native FP32 expert-only,
  use_orig_params, activation checkpointing, AMP off, no legacy backbone exclusion.
- [x] Add launcher selecting RLinf .venv, explicit dataset/tags/checkpoint inputs,
  bounded smoke overrides and reliable error exit; test with fake interpreter.
- [x] Run data/config/unit tests and independently review task.

### Task 3: Explicit native CFG serving and end-to-end handoff

**Files:** `rlinf/models/embodiment/openpi_rlinf/r1pro_policy_adapter.py`,
`myscripts/inference_tools/serve_r1pro_policy.py`, new native CFG server wrapper,
offline smoke utility, `toolkits/recap_r1pro/NATIVE_CFG.md`, integration tests.

**Interfaces:** Server backend `native16-cfg` loads Task 2's manifest and Task 1's
factory wrapper; plain `native16` unchanged. Adapter dispatches guided sampler
with token branches produced by the same transforms as training and reports
effective guidance in timing/metadata; physical output remains H50x16.

- [x] RED tests for trained-native vs base identity, config/stats mismatches,
  same state-aware prompt tokens as loader, no-RTC initial and guided subsequent
  request; guidance scales 0/1/>1, invalid negative positive-only guidance.
- [x] Implement explicit backend and wrapper command without touching ROS client.
- [x] Add offline bounded CFG data/forward/backward/checkpoint/reload/infer smoke
  (real-data input optional; full GPU tests only when accessible; no weight overwrite).
- [x] Document commands, smoke vs production limits, training precision/memory,
  checkpoints/assets, logs and next-round usage. No user README changes.
- [x] Run relevant whole regression, lint, shell syntax, collect full test suite,
  inspect diff; independent whole-change review; fix findings and report limits.
