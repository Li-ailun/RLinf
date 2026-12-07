# R1 Pro VR layout fix implementation plan

> **For agentic workers:** Use superpowers:executing-plans; preserve the user's current uncommitted work.

**Goal:** Capture real VR arm/gripper targets for 16D models without requiring a torso target; retain strict 20D behavior.

**Architecture:** Propagate the existing policy layout into the VR bridge and assembler. Native capture is left-first 16D; only at the staging boundary map it into the existing right-first raw20 audit container using observed torso feedback, explicitly marked as audit-only. Native export remains 16D and cannot become 20D training data. Use best-effort volatile target subscriptions to accept both target publisher reliability modes while keeping ACK, generation, freshness and skew checks.

**Tech Stack:** Python, NumPy, ROS 2, pytest, existing LeRobot v2.1 export.

**Spec:** User request: “16d的模型就采取16d。20d就采取20d。” This is a VR target capture bugfix, not a raw staging schema migration.

## Global constraints

- Current RLinf directory only; no commits, no environment/dependency changes, no OpenPI writes.
- No real ROS launch, services, command publication, or existing dataset changes.
- Preserve S/F, reset, acceptance, RTC, smoothing, and intervention forced-positive semantics.
- Preserve existing raw20 feedback auditing: this fix removes torso **target** requirements, not the existing torso **feedback** readiness prerequisite.

## Review focus

- Native16 left/right reordering and 20D backward compatibility.
- A missing/stale torso target must not block 16D but must block 20D.
- A pre-ACK or previous-generation target must not enter a valid frame.
- Reliable and best-effort target publishers must be receivable without changing robot command publishers.
- Native audit waist must never enter a 20D training label; diagnostics must expose missing/stale components.

## Task 1: capture and bridge

- [x] Add failing pure assembler and fake-ROS bridge tests in `tests/unit_tests/test_r1pro_vr_layout.py`.
- [x] Make `R1ProActionAssembler(*, action_layout="20d")` select component order, dimensions and source; expose `action_layout`, `action_dim`, `component_order`, `source`.
- [x] Add `action_layout` to `R1ProVRRosConfig`, pass to assembler, conditionally subscribe torso, use explicit BEST_EFFORT/VOLATILE target QoS. Keep mode subscription unchanged.
- [x] Run isolated tests and verify ACK/generation/freshness behavior.

## Task 2: collector and export regression

- [x] Add failing tests in `test_r1pro_dual_interface_control.py`: real collector feeds bridge layout; native capture writes correctly ordered audit20 with explicit torso-audit metadata; rejection reasons are throttled; exported native correction contains only16 real targets.
- [x] Pass `self.policy_layout` into bridge, map valid capture to raw20 at recording boundary, annotate semantics and log failures without bypassing validation.
- [x] Run all safe R1 Pro unit tests plus layout tests. Do not launch unrelated hardware/distributed tests.
- [x] Fresh review; record verification and limitations in toolkit docs and this ledger.

## Ledger

- Baseline has existing native CFG and screwdriver launch changes, untouched by this fix.
- Ruling: keep raw20 audit storage to preserve existing data/export contracts; true VR target count is explicit in metadata. Cost: native16 still needs the existing feedback audit source, though no torso target is needed.
- Ruling: fix confirmed QoS mismatch in the same VR capture path; no robot publishers/services are changed.
- Task 1: RED 5 failures/1 pass (unsupported layout); GREEN 6/6.
- Task 2: RED 2 failures (collector drops layout; missing rejection logs); GREEN 30/30 combined control/capture tests. Added export audit RED 3 failures, then GREEN 53/53 targeted.
- Full safe R1 Pro CPU regression: 242 passed, 264 dependency/CPU-only warnings, 18.77s. No existing recordings converted.
- Finalizer adds physical-source layout audit markers without changing strict RECAP compatibility schema. This also validates same-frame native torso feedback equality; old unmarked20D VR records remain readable.
- Final review: startup import blocker fixed RED→GREEN with two isolated import tests plus the actual ROS Python import; preserve lightweight dependency boundary. Positional config compatibility also reproduced and fixed by appending the new field rather than prepending it.
- Final verification: 245/245 R1 Pro tests pass, 264 dependency/CPU-only warnings, 62.29s; seven changed Python files pass Ruff preview; diff whitespace check passes. Actual ROS QoS checker reports no incompatibility errors (system-default liveliness warning; explicit AUTOMATIC passes).
- Final minor (deferred): stale/skew diagnostics show durations but not individual offending component names. Missing-components diagnostics do name components. No data validity check is bypassed.
- Final rulings: existing callback-time ACK semantics and raw20 transition metrics are unchanged; this is not a sender-timestamp attestation change or a live DDS/hardware acceptance test. Raw20 feedback auditing stays explicit in documentation and the user handoff.
