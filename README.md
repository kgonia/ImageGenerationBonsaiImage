# Bonsai Android

Kotlin/ExecuTorch Android consumer for
`executorch-bonsai/docs/app_artifact_manifest_20260703.json`.

Implemented gates:

- numerical S1 using the accepted A1 golden pair;
- S2 TE destroy → DiT load memory reclamation;
- Kotlin Qwen2 byte-level BPE against two golden fixtures;
- sequential five-PTE TE execution and prompt-embedding comparison;
- XNNPACK VAE → Bitmap → PNG comparison.

Dependencies are pinned to:

- `org.pytorch:executorch-android-qnn:1.3.1`
- `com.qualcomm.qti:qnn-runtime:2.37.1`

Build with:

```text
gradlew.bat testDebugUnitTest assembleDebug
```

The debug activity accepts a `smoke` intent extra:

- `s1_golden`
- `s2`
- `tokens`
- `embeds`
- `vae`

Device evidence and current producer-contract blockers are recorded in
`docs/evidence/android_device_gates_20260705.md`.
