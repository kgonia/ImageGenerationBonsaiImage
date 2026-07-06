# Android device gates - 2026-07-06

Device: Samsung SM-S918B, Android 16/API 36. Runtime contract: ExecuTorch QNN
1.3.1 with Qualcomm QNN runtime 2.37.1 and producer QNN 2.37.1.250807.

## Contract re-sync

Producer commit `1d88461`. A fresh SHA-256 and byte-size audit covered all 12
accepted artifacts and 24 contract assets in manifest v2:
`verified=36 total=36 mismatches=0`, host exit code `0`.

## Corrected TE prompt embeddings

Device log: `device_logs/phase2_embeds_1783333642111.json`; device/local log
SHA-256 `c9d1e57cd3528653641b686c61690b58c63c67c3d1cc6246e61bb61690bc8e03`.
Host command exit code: `0`.

- expected and actual SHA-256: `f3ec3ace4a72b4305d1d427451024c648a4437722df105911f1a117948bb995a`
- cosine `1.0`; max absolute error `0.0`
- A0/A1/A2/B/C: `4961/1056/1039/2899/2798 ms`

Status: **PASS**. This supersedes the July 5 contract failure.

## VAE device gate

Device log: `device_logs/phase2_vae_1783334969378.json`; device/local log
SHA-256 `4da39b43a640286aea0835f2a5eb8664055ab7697c0bd08dc2368d1298afe8b2`.
Generated image: `images/vae_pte_gate_track2_latent_android.png`, SHA-256
`f180c57f139b7175d47adceb762fd244fea075363f2351075b4975ce6bfca26a`.
Staging, launch, result pull, and hash checks exited `0`.

- output `[1,3,512,512]`; graph inference `13,796 ms`
- PSNR `53.5386127852 dB`; global SSIM `0.9999523528`
- maximum pixel-channel error `12`
- tripwires: PSNR >= `20 dB`, SSIM >= `0.90`

Native-resolution side-by-side inspection found no visible structural, color,
or detail regression. Status: **PASS (comparator + eyeball)**.

## Full-scale S2

Pair: `text_encoder_split_b` (`85ea43e0...`) -> `Module.destroy()` ->
`dit_single_blocks_0_to_19_merged` (`d4620c45...`). Both hashes were
recomputed on-device. Device log: `device_logs/s2_swap_1783336942859.json`;
device/local SHA-256
`2109a07b305fb1994aba6e04bbc15a34ada4e6c813a26097fbdaa2960627077a`.
Gate exit code: `0`.

| Marker | PSS KB | VmRSS KB | RssAnon KB | VmHWM KB | VmSwap KB |
|---|---:|---:|---:|---:|---:|
| baseline | 88,538 | 171,220 | 87,124 | 171,220 | 9,624 |
| TE B loaded | 125,050 | 191,256 | 93,228 | 1,090,164 | 9,576 |
| TE destroyed immediate | 124,944 | 191,412 | 93,300 | 1,090,164 | 9,576 |
| TE destroyed settled | 111,560 | 178,564 | 79,756 | 1,090,164 | 9,328 |
| merged singles loaded | 204,494 | 239,976 | 144,540 | 1,644,060 | 36,828 |
| merged singles destroyed settled | 204,317 | 239,984 | 144,552 | 1,644,060 | 36,828 |

`dmabuf_dump` exited `0` but reported `dmabuf info not found`. An external
`dumpsys meminfo` attachment blocked against the full-scale process; the table
uses app `Debug.MemoryInfo` and direct `/proc/self/status` captures at the same
six markers. HTP context memory is not represented reliably by either signal.

Status: **PASS**. The 20-block DiT context loaded after full-scale TE B was
destroyed. No native/JNI memory helper is forced into the app plan.
