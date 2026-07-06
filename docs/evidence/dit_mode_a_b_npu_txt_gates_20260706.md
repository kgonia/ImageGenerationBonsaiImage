# Phase 2 DiT loop — Mode A green + Mode B live bridges + on-device VAE (2026-07-06)

Device: Samsung SM-S918B. Producer contract: executorch-bonsai `0600ab6`
(npu_txt_contract golden + re-scoped gate). Supersedes the gate criterion in
`dit_mode_a_provenance_bisect_20260706.md` per the updated
`pipeline_bindings_20260705.md`: latent cosine >= 0.99 tripwire + VAE image
gate + eyeball; bit-exactness diagnostic only.

Staging verified on device before the runs (sha256): manifest regen from
`0600ab6`; `context_embedder_portable.pte` `21ad624b…`;
`conditioning_pack_portable.pte` `52a9edf3…`; npu_txt golden `9668d0f0…`;
producer decode reference `expected_decode.png` `2faccaa8…`.

## Mode A (fixture-fed) vs npu_txt_contract golden: PASS

Log: `device_logs/phase2_dit_mode_a_1783371535954.json`.

- final latent cosine `0.996984687564417` (tripwire >= 0.99), max_abs `0.667`
- latent sha `f2133e11…` — bit-identical to the 2026-07-06 morning run
  (`phase2_dit_mode_a_1783343774229.json`): the app loop is deterministic
  across process restarts and reinstalls.
- bitExact vs golden: false, as expected (documented cross-runtime residual).

## Mode B (live bridges + on-device VAE decode): PASS

Log: `device_logs/phase2_dit_mode_b_1783372159777.json`. First fully
on-device embeds-to-PNG chain: committed fp16 prompt embeds (`f3ec3ace…`)
-> context_embedder -> conditioning_pack -> x_embedder -> blocks5 ->
singles0_19 -> norm_proj -> Euler x4 -> VAE fp16 XNNPACK -> PNG, all in the
app process.

Bridge fidelity (live vs committed fixtures):

- context_embedder txt cosine `0.9999999999999653` (portable CPU, 518 ms)
- conditioning_pack min cosine `0.9999999999995065` across 4 steps x 17
  tensors (682 MB pte, load + 4 forwards: 7,703 ms)

Loop + gates:

- final latent sha `9bf0e518…`, cosine vs golden `0.9967554880529225`
  (tripwire >= 0.99), max_abs `0.692`
- on-device VAE decode: 14,224 ms, output `[1,3,512,512]`
- image gate vs producer decode (`dit_npu_txt_contract_seed42_pte_vae.png`):
  PSNR `41.733 dB`, global SSIM `0.99927`, max pixel error `54`
  (tripwires >= 20 dB / >= 0.90)
- PNG: `images/dit_mode_b_device_decode.png`, sha `fb3d691c…`
- eyeball: identical scene/composition to the producer decode. PASS.

Per-step timings (ms, per-step Module load/destroy included):

| step | x_embedder | blocks5 | singles0_19 | norm_proj |
|---|---:|---:|---:|---:|
| 0 | 29 | 2,740 | 8,729 | 32 |
| 1 | 18 | 1,750 | 6,399 | 28 |
| 2 | 20 | 1,776 | 6,397 | 26 |
| 3 | 19 | 1,780 | 6,391 | 23 |

Whole Mode B wall (bridges + loop + VAE): ~66 s. Known headroom, not gated
here: contexts are reloaded every step (the CLI reference keeps blocks5 +
singles resident and runs 5.8 s/step); resident-module lifecycle is Phase 3
work.

## Known app bug (workaround in place)

`MainActivity` reads the `smoke` intent extra only in `onCreate`; launching a
gate while the activity is already foregrounded silently does nothing
(`am start` reports delivery to the top-most instance). Workaround:
`am force-stop` before every gate launch. Fix (onNewIntent) queued.

## Remaining to full prompt-to-PNG in-app

Single gap: chain the live TE stage (tokens -> 5 splits -> embeds, already
PASS bit-exact as its own gate) in front of Mode B instead of the embeds
fixture, in one service action. All stages are now individually green on
device.
