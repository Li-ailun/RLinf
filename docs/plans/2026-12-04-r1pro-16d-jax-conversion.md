# R1 Pro 16D JAX-to-PyTorch conversion

## Scope

- Keep `/home/lixiang/PROJECT/openpi/checkpoints/pi05-fp32-7000` read-only.
- Backport the latest official RLinf JAX-to-OpenPI conversion behavior.
- Preserve converted floating-point weights as FP32.
- Register the original R1 Pro 16D preprocessing contract in RLinf:
  left arm 7, left gripper, right arm 7, right gripper; arm joints are delta
  actions and grippers remain absolute; action horizon is 50.
- Add an FP32 RLinf model configuration for later inference integration.
- Do not change the existing 20D RTC/CFG deployment path in this change.

## Output

The converted checkpoint will be written by the user to:

`/home/lixiang/PROJECT/RLinf/checkpoints/openpi/pi05-r1pro-16d-fp32-7000`

Its normalization asset remains namespaced by the original dataset id:

`lixiang/stack_plates_and_cups_16d/norm_stats.json`

## Verification

1. Unit-test recursive unwrapping of Flax NNX `{value: array}` leaves.
2. Unit-test the official `jax_to_openpi` CLI alias and FP32 defaults.
3. Unit-test the 16D data transform, mixed delta mask, action horizon, and
   dataset asset id.
4. Unit-test the FP32 model YAML contract.
5. After the user runs conversion, validate the safetensors dtypes, model
   configuration, normalization asset, and strict model state-dict loading.

