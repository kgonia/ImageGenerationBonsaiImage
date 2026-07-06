# Phase 2 DiT loop — Mode A runs + provenance bisect (2026-07-06)

Device: Samsung SM-S918B, Android 16/API 36. App runtime: ExecuTorch AAR 1.3.1
qnn flavor + Maven `qnn-runtime` (reports `2.37.1.250807093845`). Producer
contract: executorch-bonsai commit `1d88461`.

All four DiT ptes were sha-verified on device against manifest v2 before the
runs (blocks5 `a69ad320…`, merged singles `d4620c45…`, x_embedder `67bf9412…`,
norm_proj `5a8e9de3…`): 4/4 match.

## Run 0 — stale-APK failure (root cause of the stall)

Log: `device_logs/phase2_dit_mode_a_1783343357191.json`. Status: FAIL,
`Fixture SHA-256 mismatch: …/noise_fp32.raw`. Cause: the installed APK was
built at 14:07, before the 14:15 source fix to the noise-fixture sha constant.
The fixture on device and the constant in current source both equal the
committed `f14d7fb5…` — only the installed binary was stale. Fix: rebuild
(`JAVA_HOME` = Android Studio JBR) + reinstall. Process rule going forward:
every gate run must be preceded by assembleDebug + install of the current tree.

## Run 1 — committed contract fixtures: FAIL

Log: `device_logs/phase2_dit_mode_a_1783343774229.json`.

- final latent sha `f2133e11…` vs expected `ff328b35…`
- cosine `0.8780447438`, max_abs `3.928`
- loop wall ~61 s (per-step Module load/destroy; blocks5 2.5–4.9 s,
  singles 8.3–11.8 s incl. context load)

## Bisect — fixture provenance, not app code

Host analysis of the committed goldens vs the legacy GPU-hook fixtures that
produced the accepted final latent
(`reference_output/reference/layers`, all 68 mod tensors verified row-constant):

- conditioning-pack mods, legacy vs committed: worst cosine `0.999999762`,
  max_abs `0.00218` — negligible.
- **txt, legacy `d00_txt_in` (host-embeds) vs committed
  `expected_txt_fp32.raw` (NPU-16a8w-embeds): cosine `0.9903`, max_abs
  `55.9`** — this is the known NPU-vs-host TE drift (producer's own
  `0.990223880356`), i.e. the committed txt golden and the committed
  final-latent golden come from DIFFERENT pipeline provenances and can never
  reproduce each other. Contract defect, reported to producer.

## Run 2 — legacy (accepted-run) inputs: loop numerically vindicated

Diagnostic build (TXT_SHA temporarily set to legacy upcast sha `0c3c6580…`,
reverted after the run; legacy fixtures staged at
`/data/local/tmp/bonsai_legacy_fix`, bit-identical to the proven C++ golden
run inputs since fp16→fp32 upcast is lossless and mods are row-constant).
Log: `device_logs/phase2_dit_mode_a_1783345731481.json`.

- final latent sha `87a9e4c0…`, cosine vs golden `0.9966900020`, max_abs `0.535`
- NOT bit-exact: divergence starts at step-0 noise_pred (app `87b8f094…` vs
  C++ runner `fea33e42…` from the producer's on-device golden-run outputs,
  which remain at `/data/local/tmp/bonsai/golden_pack_out_20260705/`).
  Same-version-string QNN libs differ in binary between Maven qnn-runtime and
  the SDK staged for the CLI runner (libQnnHtp.so `703f1ac0…` vs `87c5c1c1…`,
  V73 skel `89383862…` vs `3c0de799…`); AAR CPU kernel registry also differs
  from the CLI runner build. Cross-runtime bit-exactness is NOT achievable;
  per house rules the acceptance bar is the image gate, latent cosine is the
  tripwire.

## Image gate on Run 2 latent: PASS (comparator + eyeball)

Host decode through the accepted `bonsai_vae_decoder_fp16_xnnpack.pte`
(producer repo, `logs`-pattern full-tee copy at
`device_logs/host_vae_decode_dit_mode_a_20260706.log`). Output:
`images/dit_mode_a_legacy_inputs_host_vae_decode.png` (sha `2ab973fe…`).

- vs accepted-latent host decode `vae_gate_track2_latent.png`:
  PSNR `40.374 dB`, global SSIM `0.9992`
- vs seed-42 reference image: PSNR `22.653 dB`, global SSIM `0.9496`
  (accepted Track-2 precedent: `22.620 / 0.9500`)
- eyeball: identical subject/composition/lighting; no artifacts. PASS.

## Verdict

- The Kotlin DiT loop port is numerically correct: fed the accepted run's
  inputs it lands in the same acceptance class as the CLI reference
  (image-gate PASS, reference-class metrics).
- Mode A's bit-exact bar is retired; replacement gate: latent cosine >= 0.99
  tripwire + VAE image gate + eyeball.
- BLOCKED on producer for the txt-provenance fix before Mode A can run
  green against committed goldens: either commit the legacy host-embeds txt
  as the loop-gate input, or regenerate `final_latent_seed42` from the new
  NPU-embeds txt via the C++ reference runner and image-gate it.

Device state after this session: committed contract fixtures restored
(txt sha `47d18438…` verified on device), clean APK from current source
installed. Legacy diagnostic fixtures remain at
`/data/local/tmp/bonsai_legacy_fix/` for the rerun after the producer fix.
