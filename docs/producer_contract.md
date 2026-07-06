# Producer contract adoption

The authoritative manifest is maintained by `executorch-bonsai`. This app accepts schema
`bonsai_app_artifact_manifest.v1`, including its artifact names, relative paths, roles, I/O
descriptions, precision, hashes, QNN build, and shipping configuration.

Manifest v1 contains no download URLs or execution wiring. That is intentional:

- development artifacts are streamed into the app sandbox with `adb exec-in run-as`;
- first-run network delivery belongs to Plan Phase 3;
- execution order and tensor wiring will come from producer-owned `pipeline_bindings` in v2.

Pending artifacts such as the VAE are not treated as corrupt accepted artifacts. Only entries in
`artifacts` are required by Phase 1 verification.
