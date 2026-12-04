# R1 Pro Dual Interface Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans. Steps use checkbox syntax for tracking.

**Goal:** Native FP32 16D RTC deployment and trainable recording/export, retaining the legacy20D pipeline.
**Architecture:** Existing robot-facing right-first20D buffers and state machines, explicit left-first16D transport/export boundaries. A NumPy-only common layout module; native16 policy never publishes torso targets.
**Tech Stack:** Python, NumPy, PyTorch, existing OpenPI transforms, WebSocket, ROS2 interfaces, LeRobot v2.1, pytest.
**Spec:** `docs/superpowers/specs/2026-12-04-r1pro-dual-interface-rtc-rollout-design.md` (latest no-torso instruction overrides former waist-anchor proposal).

## Global Constraints

- Work directly in `/home/lixiang/PROJECT/RLinf`; leave all changes uncommitted (user explicitly chose this).
- No edits to OpenPI project/env/checkpoint, GELU, existing datasets, user readme files.
- No actual ROS/service/robot startup. Use fake transport; GPU tests are offline.
- Native16 FP32 parameters/compute, H50/internal32, left7,left_gripper,right7,right_gripper. Legacy20 right7,right_gripper,left7,left_gripper,torso4.
- Native16 does NOT send any torso commands, including holds/handback. No waist anchor or new reset behavior.
- Native16 torso feedback in raw20 is audit-only, not a fabricated training action. Preserve provenance and intervention/outcome semantics.
- No native CFG algorithm migration. Tests of data/SFT do not imply CFG training complete.
- Independent file ownership enables parallel work per developer instruction; agents do not commit or subdelegate.

## Review Focus

- Distinct left/right sentinels expose truncation/swapping (T0/2/3).
- Bad RTC/metadata/NaN fails before publication (T1/2).
- Native16 no-torso guarantee includes hold/emergency paths; old20 unchanged (T2).
- Native16 cannot export invented20D waist targets (T3).
- Actual dtype, batch shapes and sidecar keys, not just YAML, are checked (T1/3/4).

## Task 0: Shared layout contract (main)

**Files:** `rlinf/utils/r1pro_layout.py`, `tests/unit_tests/test_r1pro_layout.py`.
**Interfaces:** `LAYOUT_16D='r1pro_16d_left_first'`, `LAYOUT_20D='r1pro_20d_right_first'`; `canonical_layout(layout: str)->str` accepts16d/20d aliases; `physical_dim(layout)->int`; `robot20_to_policy(values,layout)->np.ndarray`; `policy_to_robot20(values,layout,torso_feedback=None)->np.ndarray`; `validate_policy_metadata(metadata,layout)->None`.
- [x] Write failing sentinel, width/NaN and metadata tests and run them.
- [x] Implement NumPy-only shape-preserving copy/reorder.16D expansion requires explicit torso feedback, never a command.
- [x] New16 metadata requires `action_layout`, `physical_action_dim`, `model_action_dim`, `action_horizon`, `model_type='openpi_rlinf'`, `dtype='float32'`. Known old cfg_model/20/32/50 can omit layout/dtype.
- [x] Run tests and share module availability.

## Task 1: Native FP32 RTC service (agent: model/server ownership)

**Files:** new `rlinf/models/embodiment/openpi_rlinf/r1pro_policy_adapter.py`, `rtc_sampler.py`; modify `myscripts/inference_tools/serve_r1pro_policy.py`; new `tests/unit_tests/test_r1pro_native_rtc.py`.
**Interfaces:** `R1ProNativePolicy` exposes metadata and `infer(observation,*,noise=None)` returning actions[50,16] and old policy_timing keys. Constructor takes native eval wrapper/device/num_steps. Server `--backend cfg20|native16`, defaultcfg20; native uses `pi05_r1pro_16d_delta`/copied norm stats, no CFG prompts.
- [x] Write failing tests for output contract, current-state prefix normalization, disabled RTC and VJP.
- [x] Implement adapter and native sampler reusing generic CfgRtcRequest/apply_rtc_velocity_guidance and native prefix/suffix/velocity. RTC off delegates original sampler. Freeze parameters but permit action VJP.
- [x] Lazy server backend selection, correct warmup dimensions. Do not apply HF component compilation to native; legacy CLI behavior remains.
- [x] Verify fullFP32 and finite noise/output, RTC bounds. Run old/new focused tests; report RED/GREEN and changes.

## Task 2: ROS/rollout interface bridge (agent: client/collector ownership)

**Files:** modify `myscripts/inference_tools/r1pro_ros_client_node.py`, `myscripts/record_tools/r1pro_recap_rollout_node.py`; new `tests/unit_tests/test_r1pro_dual_interface_control.py`.
**Consumes:** T0 helpers, T1 metadata. CLI `--policy-layout 20d|16d`, default20d.
**Produces:** native wire16 observation/RTC tails; responses expanded to robot20 using feedback waist audit-only. Episode metadata `policy_action_layout`, `policy_action_dim`, `policy_torso_commanded` (false16/true20), `raw_action_layout`.
- [x] Write failing fake-ROS/transport tests for mappings, RTC tail, wrong metadata, no torso publishing for16, legacy20 publishing.
- [x] Retain internal obs/queue/safety/staging20; map only request/response boundaries including async; no double delta or caller mutation.
- [x] Skip every policy torso publish in16, including hold paths; reject force-fixed-torso option for16. No waist anchors/new control modes.
- [x] Preserve VR ACK/generation/invalidated futures, post-VR first nonRTC prefetch, keyboard/reset/READY; annotate audit-only waist metadata.
- [x] Run relevant old/new tests without actual ROS services; report RED/GREEN.

## Task 3: Export/loader compatibility (agent: data ownership)

**Files:** `myscripts/record_tools/finalize_lerobot_dataset.py`, `rlinf/data/datasets/openpi_rlinf/__init__.py`, `rlinf/data/datasets/recap/value_dataset.py`, `rlinf/models/embodiment/value_model/recap/checkpoint_utils.py`, `examples/offline_rl/advantage_labeling/recap/process/compute_advantages.py`, necessary provenance recognition; new `tests/unit_tests/test_r1pro_dual_interface_data.py`.
**Consumes:** T0 mappings and T2 metadata. CLI `--action-layout 20d|16d`, default20d. Explicit `r1pro_16d` value/critic/env alias; old r1pro remains20D.
- [x] Write failing sentinel policy→VR→policy export tests with success/failure and old20 behavior.
- [x] Project state/actual behavior action at add_frame only, with accurate shapes/names/provenance. Native16 episodes reject20 training export; retain raw20 audit and strict source/outcome checks.
- [x] Maintain v2.1 output, indices/labels/cameras/timing, rollout returns and intervention-positive semantics. No edits to existing datasets.
- [x] Register r1pro native SFT routing to existing official loader; add explicit16D ValueDataset, critic transforms and advantage key mapping. Never mix norm stats.
- [x] Exercise temporary real LeRobot exports/loaders and sidecar joins where available, not fake production sidecars; report tests and any gaps.

## Task 4: Integration/profiles/verification (main)

**Files:** new explicit16D launch wrappers under existing inference_tools/record_tools, offline smoke utility and usage under toolkits/recap_r1pro; integration tests as needed.
- [x] Add wrappers using old launchers with explicit native16/model/assets/prompt. Formal defaults15Hz/k20/q16/RTC10/xfade4/EMA0.36/gripper7/7/20/60. No execute by default; old defaults unchanged.
- [x] Real temporary16/20 dataset loader batches and offline checkpoint FP32 forward/RTC/SFT loss+gradient smoke within resources. No silent BF16 downgrade.
- [x] Focused regression, lint and repository-wide test attempt without ROS pytest plugin autoload; record environment failures precisely.
- [x] Independent code review; fix important issues and rerun covering tests.
- [x] Document commands and verified/unverified bounds. Do not commit.

## Final verification (2026-12-04)

- Scoped implementation complete, reviewed, uncommitted. All task checkboxes describe offline functionality, not robot real-time approval.
- Fresh CPU regression: 122 passed, 1 existing optional Gemma3 import skip. Entire unit-test collection succeeds; distributed/Ray/hardware suites were not executed.
- Ruff passed all 17 new/changed model/data/test/smoke Python files; 6 pre-existing diagnostics remain in the two legacy control scripts, reproduced against HEAD. Bash syntax and git diff whitespace checks pass.
- Actual FP32 checkpoint: plain + RTC repeated forward finite; synthetic and actual temporary LeRobot v2.1 batches complete projection-only backward/SGD step. No saved model updates. Reports: results/r1pro_dual_interface_20261204/native_smoke.json and native_dataset_smoke.json.
- Repeated measured RTC 0.56–0.59s exceeds q16→k20 window 0.267s at15Hz. Keep latency as an explicit unverified real-time boundary; no silent precision or schedule changes.
- Independent review: initial no-tail RTC, finite feedback/action guards, native prompt, contradictory provenance and invalid norm stats corrected and retested; no remaining implementation blockers. Real ROS/VR/robot performance, full-parameter fine-tuning, trained critic quality and native CFG remain unverified/out of scope.
- Usage: toolkits/recap_r1pro/DUAL_INTERFACE.md. User readme files untouched. Worktree retained per user choice; no commits/merges/pushes by implementation agents.
