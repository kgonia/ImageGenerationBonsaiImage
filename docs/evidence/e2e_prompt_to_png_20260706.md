# MILESTONE — first fully on-device prompt-to-PNG (native_app_runner_phase2), 2026-07-06

Device: Samsung SM-S918B. App: single service action (`smoke=e2e`), no host
involvement at any stage. Producer contract: executorch-bonsai `0600ab6`.

Log: `device_logs/phase2_e2e_prompt_png_1783372538216.json`. Status: **PASS**.

Chain, all in the app process: Kotlin Qwen2 tokenizer -> TE 5 splits
(NPU 16a8w, load/destroy each) -> fp16 embeds stack -> context_embedder ->
conditioning_pack -> 4x (x_embedder -> blocks5 -> singles0_19 -> norm_proj ->
Euler) on NPU -> VAE fp16 XNNPACK -> PNG.

## Determinism chain (the whole run is anchored end to end)

- live TE embeds sha `f3ec3ace…` — **bit-exact** vs the committed fixture
- txt cosine vs committed golden: `0.9999999999999653`
- all four per-step latent shas bit-identical to the Mode B run
  (`phase2_dit_mode_b_1783372159777.json`)
- final latent `9bf0e518…`, cosine `0.9967554880529225` vs `npu_txt_contract`
  golden (tripwire >= 0.99)
- PNG sha `fb3d691c…` — byte-identical to the Mode B PNG
- image gate vs producer decode: PSNR `41.733 dB`, global SSIM `0.99927`
  (tripwires >= 20 / >= 0.90); eyeball PASS (same scene, no artifacts)

## Timing baseline (cold, per-stage, ms)

| stage | ms |
|---|---:|
| TE a0/a1/a2/b/c | 2,608 / 1,058 / 1,045 / 2,723 / 2,653 |
| context_embedder | 600 |
| conditioning_pack (load + 4 fwd) | 7,855 |
| DiT step 0..3 (incl. context reloads) | ~13,500 / ~8,900 / ~9,000 / ~8,700 |
| VAE decode | 14,318 |
| **total prompt->PNG** | **76,781** |

Known headroom (Phase 3, not gated here): DiT contexts are reloaded every
step; the CLI reference runs 5.8 s/step with resident blocks5+singles
(~16 s saved), conditioning_pack could stay resident for reroll, and the VAE
is single large fp16 CPU graph (14.3 s) with no threading tuning attempted.

## Spike consequence

This run is the `native_app_runner_phase2` exit condition from the plan of
record (`docs/plan_android_app_20260703.md` Phase 2 acceptance,
executorch-bonsai): prompt to PNG on the phone with no host VAE and no CLI
runner, gated by comparator + eyeball against the producer's accepted
NPU-path decode. The bonsai NPU spike's closing exhibit exists.
