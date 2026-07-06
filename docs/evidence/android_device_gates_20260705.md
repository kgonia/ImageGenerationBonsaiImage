# Android device gates — 2026-07-05

Device: Samsung SM-S918B (`RFCW90BXF1B`), Android 16 / API 36.

Resolved runtime:

- `org.pytorch:executorch-android-qnn:1.3.1`
- `com.qualcomm.qti:qnn-runtime:2.37.1`
- QNN contract: `2.37.1.250807`
- load mode: `Module.LOAD_MODE_MMAP`
- HTP v73 skeleton SHA-256:
  `3c0de799379af2f4063724238d5f6ebfd709f811de03b99bc56196ee058ef2e8`

## Build

`gradlew testDebugUnitTest assembleDebug` exited `0`.

Status: **PASS**

## S1 — stock AAR numerical compatibility

Device log:
`/data/user/0/com.kgonia.imagegeneration/files/logs/s1_golden_1783277222178.json`

Host command exit code: `0`.

- accepted A1 PTE SHA-256: `c880a20ff3263f172c81ad918b222632bc0e81d2adb4d884f734a8b03d852ed0`
- cosine: `1.0` (minimum `0.999`)
- max absolute error: `0.0`
- RMSE: `0.0`
- inference: `53 ms`
- actual output SHA-256: `0760f124aa225ff42c53b09742e2a395fbea339a670ed784b474b86db8812bf7`

Status: **PASS**

Decision: keep the stock ExecuTorch QNN AAR. No local rebuild is justified.

## S2 — TE destroy / DiT load reclamation

Device log:
`/data/user/0/com.kgonia.imagegeneration/files/logs/s2_swap_1783277361961.json`

Host marker-aligned capture command exit code: `0`.

| Marker | Total PSS KB | VmRSS KB | RssAnon KB | VmHWM KB |
|---|---:|---:|---:|---:|
| baseline | 89,605 | 167,712 | 75,152 | 167,860 |
| TE loaded | 132,022 | 187,524 | 87,232 | 487,400 |
| TE destroyed, immediate | 131,771 | 187,580 | 86,940 | 487,400 |
| TE destroyed, settled / before DiT | 131,771 | 187,652 | 86,900 | 487,400 |
| DiT loaded | 268,962 | 321,640 | 223,224 | 969,628 |
| DiT destroyed, settled | 121,138 | 174,128 | 75,476 | 969,628 |

`Other dev` stayed between `22–29 KB`. `/system/bin/dmabuf_dump` exists but
reported `dmabuf info not found`.

Status: **PASS**

Before DiT load, RSS was `187,652 KB`, below the TE load high-water mark of
`487,400 KB`; DiT loaded successfully. After DiT destruction, external RSS
returned to `174,128 KB`. No native helper is required.

## Phase 2 — tokenizer

Device log:
`/data/user/0/com.kgonia.imagegeneration/files/logs/phase2_tokens_1783277802125.json`

Host command exit code: `0`.

The Kotlin Qwen2 byte-level BPE reproduced both committed fixtures
byte-for-byte:

- serene mountain: 29 tokens
- blue labrador: 30 tokens

Status: **PASS**

## Phase 2 — TE prompt embeddings

Device log:
`/data/user/0/com.kgonia.imagegeneration/files/logs/phase2_embeds_1783278070786.json`

Host command exit code: `0`.

| Stage | Time ms |
|---|---:|
| A0 | 3,966 |
| A1 | 1,025 |
| A2 | 1,023 |
| B | 3,581 |
| C | 2,795 |

Android output SHA-256:
`f3ec3ace4a72b4305d1d427451024c648a4437722df105911f1a117948bb995a`

Committed fixture SHA-256:
`d42645a57cc7ec739a5837b0b1f4aaedbcdfae0801b6cbf1e9c756e778dca1c6`

Cosine against committed fixture: `0.9922025317`.

Status: **CONTRACT FAIL**

The Android output exactly matches the producer's current July 5 16a8w
one-command run in `logs/one_command_prompt_png_20260705_174020.log`
(`f3ec3ace…`). The committed prompt-embedding fixture is from the older
unsuffixed run (`d42645a5…`). Producer must replace/version the fixture or
identify the intended different artifact set.

## Phase 2 — DiT contract blocker

Manifest v2 does not provide two bridges required by the reference runner:

1. `context_embedder`: `prompt_embeds_fp16[1,512,7680]` to
   `txt_fp32[1,512,3072]`.
2. Per-step modulation/norm generation: 12 double-stream tensors, 3
   single-stream tensors, and 2 norm tensors from timestep/guidance.

`runner/bonsai_pipeline_runner.cpp` remains fixture-fed for these values. The
app cannot honestly run prompt-embeds-to-final-latent until accepted portable
artifacts or a complete weight/algorithm contract is published.

## Phase 2 — VAE

The Android VAE/PNG gate compiles and the APK is assembled.

Staging command exit code: `1` (`adb.exe: no devices/emulators found`).
Subsequent `adb devices -l` checks returned an empty list.

Status: **PENDING DEVICE RECONNECT**

Resume: install the current debug APK, push the VAE PTE,
`final_latent_fp32.raw`, and `vae_pte_gate_track2_latent.png`, then launch with
intent extra `smoke=vae`.
