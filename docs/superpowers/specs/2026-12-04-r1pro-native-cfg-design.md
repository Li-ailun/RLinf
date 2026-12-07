# R1 Pro native FP32 RECAP / CFG adaptation

## Intent and authority

Implement the remaining training-to-deployment path for the converted native
`openpi_rlinf` Pi0.5 checkpoint. The user requested direct implementation in this
RLinf checkout, uncommitted, with no further design approval loop. Existing
`cfg20` and plain `native16` behavior must remain available.

## Constraints

- All writes stay in RLinf; no OpenPI/environment/checkpoint/source-data edits.
- No real robot, ROS services, formal training, or original dataset mutation.
- Native physical layout is left arm 7, left gripper, right arm 7, right gripper;
  model width 32, horizon 50, prompt length 200. Keep native GELU/core unchanged.
- Policy parameters, embeddings and computation remain FP32, AMP/TF32 disabled.
- Reuse delta-arm/absolute-gripper transforms and checkpoint norm stats exactly.
- Mixed POLICY/VR trajectories are rollout, not SFT demonstrations. Preserve
  whole episodes, H50 source-boundary windows, outcome/returns and continuous
  advantages. Only existing intervention override determines final labels.
- No RTC timing, queue, smoothing, keyboard, VR handback or robot-control changes.
- Preserve user-maintained readmes; document here and in a separate native CFG guide.

## Approaches and decision

1. Convert back to legacy HF `openpi_cfg`: rejected because it changes the model
   execution path whose native FP32 fidelity the user selected.
2. Add a parameter-free CFG wrapper around the existing native Pi0 core: chosen
   by the implementer under the user's direct-execution authorization. Reuses
   native loss/velocity functions and existing label/routing semantics.
3. Rewrite all of RECAP: unnecessary; Value/returns/advantage components already
   exist independently of the policy backend.

## Architecture

Native factory gains `openpi.task=cfg`. A CFG wrapper owns the unchanged `model`
and inference transforms, accepts `data={observation, actions, advantage}`, and
returns scalar flow loss plus the metrics consumed by FSDPCfgWorker. Select one
token branch per sample before one native flow loss call. With
`positive_only_conditional=true`, positive samples use conditional tokens except
dropout p=0.1, negatives always use task-only tokens. Unconditional means without
the advantage annotation, not without task/state.

Both loader and inference use the same guidance tokenizer after normalization
and before state/action padding. Native loader yields a mapping preserving base,
positive and negative token/mask pairs. Native Observation is built only after
branch selection. Existing legacy observation loader remains default.

Sampling uses `v=(1-w)*v_task+w*v_positive`: w=0 task-only, w=1 conditional only,
w>1 extrapolation. `no_guide` uses task-only; negative guidance is invalid for
positive-only training. Construct needed prefix caches once. RTC applies to the
mixed velocity once, with its x_t VJP intact. Plain native sampling is unchanged.

The CFG wrapper adds no learned weights, so native wrapper checkpoint keys remain
`model.*`. Native CFG initialization/reload rejects non-FP32, legacy HF and partial
weights. Persist a native CFG manifest and matching normalization assets next to
each saved actor checkpoint. Deployment requires this provenance and hash match;
a base checkpoint cannot accidentally be advertised as CFG-trained. Native CFG
checkpoint reuse for a new round and same-run resume are separate operations.

Reuse the CFG worker, TensorBoard, optimizer/scheduler and existing FSDP save/
resume machinery. For native only, preserve activation checkpointing, pass
explicit norm stats into DataConfig, select native mapping loader, and save the
manifest/assets. Native expert-only freeze follows existing native PPO's precise
expert-0 module selection; do not use legacy HF backbone exclusion. Use original
parameters and native block wrapping when frozen/trainable tensors coexist.

## Configurations and operational scope

Provide separate native16 return, Value, advantage and CFG configurations plus a
launcher that always chooses RLinf's Python. Keep N=10/q30 and explicit tags;
share train-derived return normalization with evaluation/scoring. No official
long job launches during adaptation. A smoke configuration uses tiny step counts;
production step counts are user-selected, not a convergence claim.

FP32 expert-only training is not guaranteed to fit a 24GB card. Keep precision
explicit and document memory/distributed limitations rather than silently using
BF16, TF32 or projection-only training as the production recipe.

## Acceptance

CPU tests cover actual native tiny-model CFG forward/backward/optimizer,
mixed-label routing, guidance formula and RTC VJP, strict checkpoint reload,
real LeRobot sidecar/transforms, configuration and launcher behavior, plus old
R1 Pro regressions. Any real-checkpoint GPU smoke remains offline, bounded, and
clearly distinguished from a full training run and from robot validation.

This adaptation does not claim trained policy quality, real-time performance,
or updated reward/advantage visualization. Those are separate measurements.
