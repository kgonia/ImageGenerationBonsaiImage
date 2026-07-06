package com.kgonia.imagegeneration.data

import kotlinx.serialization.json.Json
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class ArtifactManifestTest {
    @Test fun parsesProducerV1AndIgnoresEvidenceExtensions() {
        val value = """
            {
              "schema":"bonsai_app_artifact_manifest.v1",
              "generated_utc":"2026-07-03T20:45:35+00:00",
              "git_head_at_generation":"e55a12d",
              "qnn_version":"2.37.1.250807",
              "target_soc":"SM8550 / Hexagon v73",
              "artifacts":[{
                "name":"x_embedder_portable","path":"bucket1_x_embedder.pte","bytes":1574272,
                "sha256":"67bf94125403e716e6003752cdb2ec13b5afb94ba74d276891c68d9b332e443f",
                "role":"latent_to_img_embedding_cpu_glue","status":"accepted","precision":"fp32",
                "inputs":["latent_fp32[1,1024,128]"],"outputs":["img_fp32[1,1024,3072]"]
              }],
              "pending_artifacts":[],"shipping_config":{"vae":"pending"},
              "evidence":[{"future":"extension"}]
            }
        """.trimIndent()
        val manifest = Json { ignoreUnknownKeys = true }.decodeFromString<ArtifactManifest>(value)
        assertEquals("e55a12d", manifest.identity)
        assertEquals("x_embedder_portable", manifest.artifact("latent_to_img_embedding_cpu_glue").name)
        assertNull(manifest.pipelineBindings)
    }
}
