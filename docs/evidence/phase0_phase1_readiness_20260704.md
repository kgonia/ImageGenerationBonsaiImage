# Phase 0 / Phase 1 readiness evidence — 2026-07-04

## Producer artifact SHA-256 verification — PASS

Command: native WSL `sha256sum` over all nine accepted manifest-v1 paths. Exit code: `0`.

| Role | Recomputed SHA-256 | Manifest match |
|---|---|---|
| text_encoder_split_a0 | `8238523ad40ada4c94739fc9dbe42429edb72ffe1134410cef3d9018b543c07d` | PASS |
| text_encoder_split_a1 | `c880a20ff3263f172c81ad918b222632bc0e81d2adb4d884f734a8b03d852ed0` | PASS |
| text_encoder_split_a2 | `01046ecca86bc0e818fb935fd2227f1b7eee43576440bacc7b0dfcb9e6addbbe` | PASS |
| text_encoder_split_b | `85ea43e06223696c661b3764758fc9e88760d41c460509b276afc27f5a9c732e` | PASS |
| text_encoder_split_c | `efbf33fef45974f04269087775db6b84ac95b8285a48b3475aa6c4616251185d` | PASS |
| dit_double_blocks_0_to_4 | `a69ad32018dbf0cf8d7d175794d5e34247740a105cd189aa3b1e8addf0bbe2ea` | PASS |
| dit_single_blocks_0_to_19_merged | `d4620c455608d0d5d89e948bdb67559203549797f40062545cee47f1e0cc7eae` | PASS |
| latent_to_img_embedding_cpu_glue | `67bf94125403e716e6003752cdb2ec13b5afb94ba74d276891c68d9b332e443f` | PASS |
| norm_proj_to_noise_pred_cpu_glue | `5a8e9de35116497b11be50f603e3243e3e5808716fffb934af724f962d2dffc2` | PASS |

## Resolved Android runtime — PASS

Commands:

- `gradlew.bat :app:dependencyInsight --dependency executorch-android-qnn --configuration debugRuntimeClasspath --offline` — exit `0`.
- `gradlew.bat :app:dependencyInsight --dependency qnn-runtime --configuration debugRuntimeClasspath --offline` — exit `0`.

Resolved coordinates:

- `org.pytorch:executorch-android-qnn:1.3.1`
- `com.qualcomm.qti:qnn-runtime:2.37.1`

Gradle selection evidence: transitive `qnn-runtime:2.37.0 -> 2.37.1` by conflict resolution.
Stock AAR is retained for S1; rebuild decision is pending S1 numerical evidence.

## Android build verification — PASS

Command: `gradlew.bat lintDebug testDebugUnitTest assembleDebug --offline --no-parallel --max-workers=1`.
Exit code: `0`.

## Device smoke tests — NOT RUN

Command: `adb devices -l`. Exit code: `0`. Output contained no attached devices.

- S1 metadata precheck: NOT RUN on device.
- S1 numerical compatibility: BLOCKED on producer golden pack and device.
- S2 swap reclamation: NOT RUN; blocked on device.
- RSS/ION measurements: none; no PASS/FAIL classification made.
