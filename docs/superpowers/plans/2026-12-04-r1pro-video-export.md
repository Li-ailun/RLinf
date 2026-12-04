# R1 Pro AV1 export implementation plan

> Execution: inline, test-driven; user approved conversion-only scope and previously chose uncommitted edits in current checkout.

Goal/spec: mirror OpenPI LeRobot v2.1 compact video storage without changing RLinf rollout semantics or other production modules.

Decision: add `--image-storage video|image`, retain legacy image default. Video mode uses CHW feature metadata and the installed LeRobot AV1/yuv420p/CRF30 encoder; retain captured resolution,15Hz and all16/20D state/action/RECAP labels and sidecars. No dataset overwrite, no original staging cleanup, no codec/precision/environment migration. Only converter production code, associated tests and conversion docs may change this turn.

- [x] Write failing real video-export tests: both16/20D, metadata/codec/PTS/frame counts, source/order/colors, exact numeric+sidecar parity with image export, no embedded image bytes, raw staging unchanged, CLI option and invalid mode/encoder failure.
- [x] Add storage selection and fail-fast video prerequisites to finalizer, leave numeric/label/timeline code untouched; stop owned writer on completion/failure.
- [x] Verify actual AV1 LeRobot decoding, returns→ValueDataset and official native SFT loader using temporary data; keep all tests CPU/offline.
- [x] Run focused regression/lint/whitespace checks and independent review, document command and limitations. Keep changes uncommitted.

Review focus: camera width/height ordering; no source-boundary compression change; no label/action quantization; encoder failure must not silently fall back; image mode remains compatible. Plan is scoped to export, not video decoding changes elsewhere.

Final:9 video tests pass (real AV1, RGB order, PTS, bothlayouts, bit-identical numeric rows/sidecars, source hashes, video truncation and encoder failure, mid-episode resolution rejection, actualValue/SFT loaders). Relevant CPU regression131passed/1existingoptionalGemma3skip. Full unit collection succeeded; distributed/Ray/hardware suites not executed. Ruff and git diff --check pass. Independent reviewer found no blockers; three small suggestions resolved (RGB fixture, resolution-change test, remove redundant mkdir before cleanup registration). No real dataset or hardware conversion run, environment unchanged, no commit.
