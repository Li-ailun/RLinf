# R1 Pro RECAP real-world rollout

This directory keeps the real-robot deployment and data collection additions
inside RLinf. The validated R1 Pro ROS topics, safety limiter, asynchronous
WebSocket client, and RTC request fields are reused from the read-only OpenPI
workspace. RLinf owns model loading, CFG + RTC inference, episode labeling,
staging data, and LeRobot conversion.

## 1. Start the policy server

The checkpoint directory supplies model weights. The assets directory supplies
the original R1 Pro normalization statistics, so they may be different paths.

```bash
bash toolkits/recap_r1pro/run_r1pro_policy_server.sh \
  /path/to/cfg_checkpoint \
  /home/lixiang/PROJECT/RLinf/checkpoints/torch/pi05_r1pro_finetune_2500 \
  --guidance-scale 1.0 \
  --port 8000
```

Before opening the port, the server runs both the initial and RTC-prefix warmup
paths. Each response is required to contain a finite physical `(50, 20)` action
chunk. Use `--no-warmup-rtc` only for diagnostics.

## 2. Start a dry-run rollout client

```bash
PROMPT="hang the wire stripper on the wall hook" \
bash toolkits/recap_r1pro/run_r1pro_recap_rollout.sh
```

The launcher defaults to 15 Hz, requery every 10 actions, RTC execution horizon
10, and no robot command publication. Add `--execute` only after server warmup,
camera/state readiness, and dry-run action inspection all pass.

Episode keys are read from the terminal:

- `Enter` or `Space`: start a new episode.
- `S`: retain the active episode as success.
- `F`: retain the active episode as failure.
- `D`: retain it only under `discarded/` and exclude it from training.
- `Esc`: emergency hold and move partial data to `discarded/`.
- `R`: start the dual-arm physical reset after an episode or emergency stop.
- `Q`: quit while READY.

## Project progress ledger (source of truth)

Last updated: **2026-08-13, Asia/Shanghai**.

This section is the persistent handoff record for both the user and future
Codex sessions. At the start of future work, read this file first, then inspect
`git status`, `git log`, the referenced source files, and the latest test/log
artifacts. Do not infer completion from chat history when it conflicts with this
ledger or the current repository state.

### Repository baseline

- Repository: `/home/lixiang/PROJECT/RLinf`
- Branch: `main`
- Last committed implementation baseline: `77f9ba41` (`fix: harden R1 Pro
  rollout launcher`)
- Earlier R1 Pro commits:
  - `d1969b97`: R1 Pro RECAP rollout, model/data integration, and tests.
  - `ecdb6b44`: dual-arm reset between episodes.
- Current uncommitted behavior change: after physical reset the controller
  returns to `READY` and waits for `Enter`/`Space`; it no longer starts the next
  episode automatically. The source, README, and regression test are modified
  together.
- `/home/lixiang/PROJECT/openpi` is a read-only integration dependency for this
  work. Its R1 Pro ROS topics, safety limiter, WebSocket client contract, and RTC
  request construction are reused without modifying that repository.

### Fixed R1 Pro model and data contract

- Physical state/action dimension: **20**.
- Dimension order:
  `right_arm[7], right_gripper[1], left_arm[7], left_gripper[1], torso[4]`.
- OpenPI internal state/action width after padding: **32**.
- Model action horizon and training supervision horizon: **50**.
- Flow-matching inference steps: **10**.
- Real-robot control rate: **15 Hz**.
- Deployment requery/effective execution interval: normally **10 actions**.
- RTC execution horizon: **10** in the current launcher.
- Required cameras:
  - `cam_high`: `(360, 640, 3)` RGB.
  - `cam_left_wrist`: `(480, 640, 3)` RGB.
  - `cam_right_wrist`: `(480, 640, 3)` RGB.
- R1 Pro transforms use delta actions for the masked arm/torso dimensions,
  absolute gripper actions, and 20D-to-32D model padding.

### Completed and verified in code

- [x] `pi05_r1pro` DataConfig and policy transform.
- [x] Three-camera mapping and exact 20D state/action ordering.
- [x] 50-step action windows and 32D OpenPI padding.
- [x] Success and synthetic-failure `is_success -> terminal reward -> return`
  branches, including exact row/key checks.
- [x] R1 Pro ValueDataset joins returns by `(episode_index, frame_index)` and
  supplies observation/prompt/target values to the RECAP value model.
- [x] Value Model forward, finite loss, backward, finite gradients, optimizer
  step, and a 20-step smoke run.
- [x] `compute_advantages` produces continuous and boolean advantages for every
  frame in the 739-frame smoke dataset.
- [x] CFG loader and training forward/backward/optimizer smoke.
- [x] PyTorch CFG sampling combined with the OpenPI/LeRobot RTC VJP guidance
  path.
- [x] RLinf WebSocket policy server returns finite physical `(50, 20)` chunks.
- [x] ROS client uses asynchronous inference, RTC overlap, queue-delay cropping,
  stale-response rejection, safety limiting, and optional real execution.
- [x] Keyboard episode classification and crash-recoverable atomic staging.
- [x] Dual-arm physical reset was exercised on the real R1 Pro.
- [x] RLinf pi0.5 inference, RTC execution, keyboard data collection, episode
  classification, and physical reset have been exercised end-to-end on the real
  robot.

### Current model status

The deployment code always instantiates the CFG-capable
`OpenPi0ForCFGActionPrediction` architecture. The actual policy weights are
selected by the first argument to `run_r1pro_policy_server.sh`.

- Initial R1 Pro pi0.5 weights and normalization assets:
  `checkpoints/torch/pi05_r1pro_finetune_2500`.
- The real-robot bring-up validated the initial pi0.5 policy through the
  CFG-compatible server and RTC path. It did **not** validate a fully trained
  RECAP CFG policy.
- Value smoke checkpoint:
  `logs/value_sft/recap_value_model_sft_r1pro_smoke-20260812-09:54:30/`
  `r1pro_value_sft_smoke/checkpoints/global_step_20/actor/`
  `model_state_dict/full_weights.pt`.
- CFG smoke checkpoint:
  `logs/cfg_rl/cfg_rl_openpi-20260812-10:57:38/cfg_sft/checkpoints/`
  `global_step_1/actor/model_state_dict/full_weights.pt`.
- The CFG checkpoint is a successful **one-step smoke artifact**, not a model
  for formal evaluation or later rollout rounds. A previous 20-step CFG attempt
  reached step 19 but failed during checkpoint handling and is not the accepted
  model artifact.
- Current default `--guidance-scale 1.0` selects the conditional prediction
  without greater-than-one CFG extrapolation.

The intended iterative experiment is:

```text
R1 Pro pi0.5
  -> formal Round 1 real-robot success/failure data
  -> returns -> Value Model -> advantages -> CFG v1
  -> collect Round 2 with CFG v1
  -> continue from CFG v1 to CFG v2
  -> repeat with versioned, preferably cumulative data
```

After CFG v1, later model weights may continue from the previous CFG checkpoint
instead of restarting from the initial pi0.5 weights. The `pi05_r1pro` transform
contract and fixed normalization assets are still required. Keep the initial
pi0.5 checkpoint as the current normalization source and rollback baseline until
those assets are copied into a separately versioned asset directory.

### Verified smoke dataset and RECAP preprocessing

- Original successful demonstration dataset (never modify in RLinf work):
  `/home/lixiang/PROJECT/openpi/datasets/lerobot/lixiang/`
  `hang_wire_stripper_on_wall_hook_20d`
  - 158 episodes, 31,922 frames, 15 Hz.
- Copied mixed smoke dataset:
  `/home/lixiang/PROJECT/RLinf/test_data/r1pro_recap_smoke_mixed`
  - 3 episodes, 739 frames, 15 Hz.
  - Contains successful data plus a synthetic failure branch for pipeline
    validation; it is not the formal real-robot training round.
- Return sidecar:
  `meta/returns_smoke_mixed.parquet`, exactly 739 rows.
- Return normalization observed by ValueDataset:
  `return_min=-529`, `return_max=0`, normalized to `[-1, 0]`.
- Accepted advantage sidecar:
  `meta/advantages_smoke_mixed_N10_ckpt20_q30.parquet`, exactly 739 rows.
- Small `*_test8.parquet` advantage output is diagnostic only.

### Current rollout data inventory

Staging root: `/home/lixiang/PROJECT/RLinf/rollouts/r1pro_recap`.

| Classification | Frames | `execute` | Status |
| --- | ---: | --- | --- |
| success | 74 | `false` | dry-run only |
| success | 43 | `false` | dry-run only |
| failure | 59 | `false` | dry-run only |
| success | 168 | `true` | real execution bring-up |
| discarded | 11 | mixed/diagnostic | excluded from training |
| `.partial` | 22 | unfinished | not accepted; recover as discarded |

The four accepted episodes contain 344 frames. A full read-only validation
confirmed all image files decode, all frame indices are contiguous, state/action
vectors are finite 20D values, camera shapes match the fixed contract, and the
median frame interval is 66.67 ms. However, only the 168-frame `execute=true`
episode represents real commands sent to the robot. The three `execute=false`
episodes must not enter a formal training round.

The current converter validates structure but does not yet reject
`metadata.execute=false`. Filter those episodes manually or add a default
execute-only guard before formal conversion.

### Keyboard and physical reset state machine

1. `Enter`/`Space` in `READY` starts policy inference and staging for one
   episode.
2. `S`, `F`, or `D` ends the active episode as success, failure, or discarded.
3. `Esc` invalidates policy state, commands a software hold when possible, and
   moves a partial episode to discarded.
4. After classification or emergency stop, press `R` to enter `RESETTING`.
5. In execute mode, repeatedly publish `sensor_msgs/msg/JointState` targets for
   both arms for 3 seconds. The target is
   `[0.25, 0.0, 0.0, -2.018, 0.0, 0.0, 0.0]` for each arm with `base_link` as
   the frame.
6. Inference and recording remain paused during reset, and late asynchronous
   responses from the preceding episode are rejected.
7. Reset completion returns to `READY`. It does **not** create another episode;
   the operator must press `Enter`/`Space` again.

Use `--reset-duration-sec` to override the three-second interval. In dry-run
mode the state transition and wait still occur, but no robot reset targets are
published. Hardware emergency stops must be released by the operator; software
reset never bypasses the hardware interlock.

### Staging and LeRobot formats

Accepted episodes are written atomically under:

```text
rollouts/r1pro_recap/accepted/success/
rollouts/r1pro_recap/accepted/failure/
```

Each episode contains `manifest.json`, `frames.jsonl`, and one JPEG directory for
each camera. Every JSONL row stores the observation-side `state20`, the
safety-limited absolute `action20`, the original `raw_action20`, timestamp,
safety report, chunk index, and policy query id. In `execute=true`, `action20` is
the target sent to the robot; in dry-run it is only the target that would have
been sent.

Convert one formal accepted round with:

```bash
.venv/bin/python toolkits/recap_r1pro/finalize_lerobot_dataset.py \
  --input rollouts/r1pro_recap/accepted \
  --output rollouts/lerobot/r1pro_recap_round_001 \
  --repo-id lixiang/r1pro_recap_round_001 \
  --fps 15
```

Conversion refuses to overwrite an existing output. It creates the exact
three-camera/20D LeRobot schema, copies the prompt as the task, writes constant
`is_success` for every frame, and sets `done=True` only on the final frame. The
result is then ready for `compute_returns`.

### Main code and command map

- Policy server launcher: `toolkits/recap_r1pro/run_r1pro_policy_server.sh`
- Policy server: `toolkits/recap_r1pro/serve_r1pro_policy.py`
- CFG + RTC policy adapter:
  `rlinf/models/embodiment/openpi_cfg/r1pro_policy_adapter.py`
- CFG + RTC sampler:
  `rlinf/models/embodiment/openpi_cfg/cfg_rtc_sampler.py`
- Real-robot rollout launcher:
  `toolkits/recap_r1pro/run_r1pro_recap_rollout.sh`
- ROS rollout, keyboard integration, reset, and recording:
  `toolkits/recap_r1pro/r1pro_recap_rollout_node.py`
- Keyboard state machine:
  `toolkits/recap_r1pro/keyboard_episode_controller.py`
- Atomic episode writer:
  `toolkits/recap_r1pro/episode_staging_writer.py`
- Staging-to-LeRobot conversion:
  `toolkits/recap_r1pro/finalize_lerobot_dataset.py`
- Returns:
  `examples/offline_rl/advantage_labeling/recap/process/run_compute_returns.sh`
- Value Model training:
  `examples/offline_rl/advantage_labeling/recap/run_value_sft.sh`
- Advantages:
  `examples/offline_rl/advantage_labeling/recap/process/`
  `run_compute_advantages.sh`
- CFG training:
  `examples/offline_rl/policy_optimization/cfg_rl/run_cfg_rl.sh`
- R1 Pro CFG configuration:
  `examples/offline_rl/config/cfg_rl_openpi_r1pro.yaml`
- R1 Pro Value smoke configuration:
  `examples/offline_rl/config/recap_value_model_sft_r1pro_smoke.yaml`

### Not yet completed

- [ ] Collect the formal Round 1 dataset with `execute=true`, including both
  successful and failed real-robot episodes.
- [ ] Prevent dry-run episodes from entering formal LeRobot conversion by
  default, or place formal runs under a clean versioned rollout root.
- [ ] Convert and validate the formal Round 1 LeRobot dataset.
- [ ] Run formal Round 1 returns, Value Model training, advantage computation,
  and CFG training. Existing artifacts are smoke-test artifacts only.
- [ ] Deploy and evaluate CFG v1 on the real robot.
- [ ] Record checkpoint path/hash and normalization asset provenance in every
  episode manifest; current manifests do not identify the exact policy weights.
- [ ] Consider moving JPEG compression and disk I/O out of the 15 Hz control
  callback before long collection runs.
- [ ] Harden secondary failures during finalize/abort when storage is full.

### Next formal experiment

1. Use a new clean rollout root such as
   `rollouts/r1pro_recap_round_001` so bring-up data cannot be mixed into formal
   data.
2. Start the server with the initial
   `checkpoints/torch/pi05_r1pro_finetune_2500` policy and its matching assets.
3. Start the rollout client with `--execute`; collect and label real success and
   failure episodes.
4. Audit episode counts, frame counts, `metadata.execute`, prompt, images,
   state/action dimensions, and labels.
5. Convert only that round to LeRobot, then run returns, Value Model,
   advantages, and CFG training.
6. Treat the resulting full CFG checkpoint as CFG v1 only after finite-loss,
   checkpoint reload, server warmup, dry-run, and real-robot validation.

### Last local verification

The most recent focused regression completed with **16 passed** and no failures:

```bash
PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -q \
  tests/unit_tests/test_r1pro_episode_control.py \
  tests/unit_tests/test_r1pro_cfg_rtc_sampler.py \
  tests/unit_tests/test_r1pro_policy_adapter.py \
  tests/unit_tests/test_r1pro_cfg_config.py \
  tests/unit_tests/test_r1pro_openpi_transforms.py \
  tests/unit_tests/test_r1pro_recap_compute_advantages.py
```

Ruff checks for the changed first-party files, shell syntax checks for both
launchers, ROS argument parsing through the rollout launcher, and
`git diff --check` also passed. GPU policy forward and hardware behavior are not
covered by these unit tests; the real-robot observations above are separate
manual verification.

### Update template

Append or revise this ledger after each meaningful experiment using:

```text
Date / commit:
Model checkpoint and assets:
Dataset / episode counts / frame counts:
Completed:
Code-tested:
Hardware-verified:
Not yet verified:
Known issues:
Next action:
Last test command and result:
```
