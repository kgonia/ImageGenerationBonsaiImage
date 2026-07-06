package com.kgonia.imagegeneration.data

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.JsonObject

/** Producer-owned contract from executorch-bonsai/docs/app_artifact_manifest_20260703.json. */
@Serializable
data class ArtifactManifest(
    val schema: String,
    @SerialName("generated_utc") val generatedUtc: String,
    @SerialName("git_head_at_generation") val gitHeadAtGeneration: String? = null,
    @SerialName("qnn_version") val qnnVersion: String,
    @SerialName("target_soc") val targetSoc: String,
    val artifacts: List<ModelArtifact>,
    @SerialName("pending_artifacts") val pendingArtifacts: List<PendingArtifact> = emptyList(),
    @SerialName("shipping_config") val shippingConfig: JsonObject = JsonObject(emptyMap()),
    @SerialName("pipeline_bindings") val pipelineBindings: JsonObject? = null,
)

@Serializable
data class ModelArtifact(
    val name: String,
    val path: String,
    val bytes: Long,
    val sha256: String,
    val role: String,
    val status: String,
    val precision: String? = null,
    val inputs: List<String> = emptyList(),
    val outputs: List<String> = emptyList(),
    /** Optional Phase 3 delivery metadata; absent from manifest v1. */
    val url: String? = null,
)

@Serializable
data class PendingArtifact(
    val name: String,
    val path: String,
    val role: String,
    val status: String,
    val producer: String? = null,
    val gate: String? = null,
    val inputs: List<String> = emptyList(),
    val outputs: List<String> = emptyList(),
)

val ArtifactManifest.identity: String
    get() = gitHeadAtGeneration ?: generatedUtc.replace(Regex("[^A-Za-z0-9._-]"), "_")

fun ArtifactManifest.artifact(nameOrRole: String): ModelArtifact =
    artifacts.singleOrNull { it.name == nameOrRole || it.role == nameOrRole }
        ?: error("Manifest must contain exactly one accepted artifact named/roled '$nameOrRole'")
