# Plan B — bonsai Android app (new repo, 2026-07-03)

Decision record: separate repo (product deliverable consuming spike artifacts).
Approach: **Kotlin + official ExecuTorch Android AAR, no hand-written JNI, no
NDK.** Verified 2026-07-03 against the local v1.3.1 checkout:
- AAR release flavor `qnn` exists; built from the SAME v1.3.1 tree our runner
  came from; CI pins QNN 2.37.0.250724 (`backends/qualcomm/scripts/qnn_config.sh`),
  our artifacts are 2.37.1.250807 — one patch apart, resolvable (below).
- `Module` implements `Closeable` with explicit synchronous `destroy()`
  (Module.java:297) — supports the TE→DiT context swap; `LOAD_MODE_MMAP`
  available for the 1.4 GB singles pte.

Dependency contract with executorch-bonsai: the app consumes a versioned
artifact manifest (pte names, I/O shapes, sha256, QNN version). App repo never
contains weights. Prerequisite from Plan A Phase 1: VAE `.pte` and the
device-side tokenizer/embeds recipe (the app ports that logic to Kotlin; the
CLI binary remains the reference implementation every app build is diffed
against).

## Phase 0 — bootstrap (½–1 d)

- Repo `bonsai-android` (or similar): Kotlin, Gradle, arm64-v8a only, minSdk
  targeting the S23 first.
- Dependencies: `org.pytorch:executorch-android` v1.3.1 qnn flavor + Qualcomm
  `qnn-runtime` Maven artifact pinned to 2.37.1 (verify exact coordinates
  exist; if the 2.37.1 runtime artifact is unavailable, rebuild the AAR from
  the local checkout: `scripts/build_android_library.sh` with
  `QNN_SDK_ROOT=$TOOLS_DIR/qairt/2.37.1.250807`).
- Dev model delivery: `adb push` into app files dir (`run-as` or debuggable
  build). No `/data/local/tmp` — app sandbox can't read it.

## Phase 1 — two smoke tests (1–2 d; go/no-go for the no-JNI approach)

- **S1 version compat:** load one 2.37.1-compiled pte (smallest TE split) via
  the AAR, run a golden input, byte/cosine-compare vs the committed golden.
  PASS = stock AAR fine; FAIL = rebuild AAR at 2.37.1 and rerun.
- **S2 swap reclamation:** load TE split → `destroy()` → `dumpsys meminfo` /
  `/proc/pid/status` → load a DiT context. PASS = RSS/ION returns before the
  DiT load. FAIL = investigate driver-side buffer retention before writing any
  app code (this is the only finding that could force native code back in).

## Phase 2 — Kotlin pipeline port (~1 wk)

- `BonsaiPipeline` class: Module lifecycle (mmap load for big ptes), strict
  TE-free-before-DiT ordering, per-stage progress callbacks.
- Port the loop from `bonsai_pipeline_runner.cpp`: x_embedder pte → doubles →
  singles → norm+proj pte per step; mu-shifted Euler update in Kotlin
  (float math on [1,1024,128]); modulation from (timestep, guidance).
- TE path: tokenizer (JVM impl or HF tokenizers-jvm; diff vs golden token
  fixtures), 5-split sequential forward, 3-layer stack → embeds; embeds cache
  in `filesDir` (blob + json key, same format as CLI so caches are portable).
- VAE pte forward → Bitmap → PNG/MediaStore.
- ACCEPTANCE (the port gate): seed-42 serene-mountain image pulled from device,
  compared with `track1_compare_images.py` against the CLI binary's output —
  must match within the established precedent class (≥0.90 SSIM / ≥20 dB vs
  reference; ideally near-identical to CLI output since it's the same graphs).

## Phase 3 — app shell (~1 wk)

- Foreground service for generation (LMK protection while TE holds ~3.5 GB);
  cancellation; single-flight guard.
- UI: prompt, seed (+random), Generate vs Reroll (reroll = cached-embeds fast
  path, ~26–31 s), per-step progress, image view, save/share.
- Model delivery for non-dev installs: first-run download into `filesDir` with
  sha256 verification against the manifest (~6 GB total; APK stays tiny —
  4 GB zip-entry limit makes bundling a non-starter anyway).
- Measure in-app: cold new-prompt and reroll wall times from the app process;
  expectation ≈ CLI numbers (~39–41 s / ~26–31 s). Investigate any regression
  >10% (thermal or LMK interference) before accepting.

## Phase 4 — hardening / later

- Battery/thermal soak (3 generations back-to-back), OOM-kill recovery,
  Doze interactions.
- Drop-in artifact upgrades via manifest version bump (Track 5's faster DiT
  lands here with zero app-code change if shapes hold).
- Parked: Play Store packaging, on-NPU VAE, MediaTek — separate decisions.

## Timeline & risks

Phases 0–3 ≈ 2–2.5 weeks after (or overlapping the tail of) Plan A Phase 1.
Combined with Plan A: ~1 month from 2026-07-03 to a tappable APK at
~40 s cold / ~28 s reroll.

| Risk | Phase | Mitigation |
|---|---|---|
| qnn-runtime 2.37.1 Maven artifact missing | 0 | rebuild AAR from local checkout (all inputs on hand) |
| S1 fails on stock AAR | 1 | same rebuild path; S1 rerun is minutes |
| S2 shows buffers not reclaimed | 1 | driver-level issue → thin native helper as last resort; decide BEFORE Phase 2 |
| Kotlin port numerics drift | 2 | port gate vs CLI reference (same comparator as Track 1) |
| LMK kills app at TE peak | 3 | foreground service; if insufficient, stream TE splits (load/free per split — one HTP slot pattern already proven) |
| JNI marshalling overhead surprises | 2 | measured expectation ~tens of ms/step vs 5.75 s steps; profile only if step time regresses |
