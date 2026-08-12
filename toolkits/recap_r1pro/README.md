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
- `R`: return to READY after an emergency stop.
- `Q`: quit while READY.

## Development status

The current keyboard controller records and classifies episodes. After a normal
`S`, `F`, or `D` finalization it returns directly to `READY`; after `Esc`, `R`
only clears the software emergency-stop state. It does not yet command a
physical arm reset.

The next implementation step is an explicit reset phase between episodes:

1. After success, failure, discard, or emergency stop, wait for the operator to
   press `R`.
2. In execute mode, repeatedly publish `sensor_msgs/msg/JointState` targets for
   both arms for 3 seconds. Use the existing left and right arm publishers and
   the target `[0.25, 0.0, 0.0, -2.018, 0.0, 0.0, 0.0]` with `base_link` as the
   frame.
3. Disable policy inference and episode recording throughout the reset phase,
   and invalidate pending asynchronous policy responses.
4. When the reset interval completes, automatically start policy inference and
   recording for the next episode. `Esc` must remain available during reset.

Hardware emergency stops must be released by the operator before commanding a
reset; the software state machine must not bypass the hardware interlock.

Accepted episodes are written atomically under:

```text
rollouts/r1pro_recap/accepted/success/
rollouts/r1pro_recap/accepted/failure/
```

The recorded training action is the safety-limited absolute 20D target actually
published by the client. Raw policy actions and safety reports remain in staging
for auditing.

## 3. Convert accepted episodes to LeRobot

Run conversion with the RLinf virtual environment after the collection session:

```bash
.venv/bin/python toolkits/recap_r1pro/finalize_lerobot_dataset.py \
  --input rollouts/r1pro_recap/accepted \
  --output rollouts/lerobot/r1pro_recap_round_001 \
  --repo-id lixiang/r1pro_recap_round_001 \
  --fps 15
```

Conversion refuses to overwrite an existing output. It writes constant
`is_success` for every frame and sets `done=True` only on the final frame. The
result is ready for the existing RECAP `compute_returns` pipeline.
