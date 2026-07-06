package com.kgonia.imagegeneration.smoke

import android.os.Debug
import android.util.Log
import com.kgonia.imagegeneration.data.ArtifactManifest
import com.kgonia.imagegeneration.data.ArtifactStore
import com.kgonia.imagegeneration.data.artifact
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import kotlin.math.sqrt
import kotlinx.coroutines.delay
import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import org.pytorch.executorch.EValue
import org.pytorch.executorch.Module
import org.pytorch.executorch.Tensor

@Serializable
data class MemorySnapshot(
    val marker: String,
    val elapsedRealtimeMs: Long,
    val totalPssKb: Int,
    val totalPrivateDirtyKb: Int,
    val vmRssKb: Long?,
    val vmHwmKb: Long?,
    val rssAnonKb: Long?,
    val rssFileKb: Long?,
    val rssShmemKb: Long?,
    val vmSwapKb: Long?,
)

@Serializable
data class MetadataResult(
    val test: String = "S1_PRECHECK_METADATA",
    val status: String,
    val artifactRole: String,
    val loadMode: String,
    val methods: List<String>,
    val methodBackends: Map<String, List<String>>,
    val qnnVersion: String,
    val error: String? = null,
)

@Serializable
data class GoldenResult(
    val test: String = "S1_AAR_QNN_GOLDEN",
    val status: String,
    val artifactRole: String,
    val artifactSha256: String,
    val loadMode: String,
    val inputShape: List<Long>,
    val maskShape: List<Long>,
    val outputShape: List<Long>,
    val expectedCosineMin: Double,
    val cosine: Double? = null,
    val maxAbsError: Double? = null,
    val rmse: Double? = null,
    val inferenceMs: Long? = null,
    val actualOutputPath: String? = null,
    val qnnVersion: String,
    val aarCoordinate: String = "org.pytorch:executorch-android-qnn:1.3.1",
    val qnnRuntimeCoordinate: String = "com.qualcomm.qti:qnn-runtime:2.37.1",
    val error: String? = null,
)

@Serializable
data class SwapResult(
    val test: String = "S2_SWAP_RECLAMATION",
    val status: String,
    val loadMode: String,
    val teRole: String,
    val ditRole: String,
    val snapshots: List<MemorySnapshot>,
    val note: String,
    val error: String? = null,
)

class SmokeTestRunner(
    private val store: ArtifactStore,
    private val manifest: ArtifactManifest,
    private val logsDir: File,
) {
    private val json = Json { prettyPrint = true }

    fun runMetadataPrecheck(): File {
        val role = "text_encoder_split_a1"
        val output = newLog("s1_metadata")
        val result = runCatching {
            val model = store.requireArtifact(manifest, role)
            val module = Module.load(model.absolutePath, Module.LOAD_MODE_MMAP)
            try {
                val methods = module.methods.toList()
                check(methods.isNotEmpty()) { "PTE exposes no methods" }
                methods.forEach(module::loadMethod)
                val backends = methods.associateWith { module.getMethodMetadata(it).backends.toList() }
                MetadataResult("S1_PRECHECK_METADATA", "PASS", role, "LOAD_MODE_MMAP", methods, backends, manifest.qnnVersion)
            } finally {
                module.destroy()
            }
        }.getOrElse {
            MetadataResult("S1_PRECHECK_METADATA", "FAIL", role, "LOAD_MODE_MMAP", emptyList(), emptyMap(), manifest.qnnVersion, it.stackTraceToString())
        }
        output.writeText(json.encodeToString(result) + "\n")
        Log.i(TAG, "S1_METADATA_${result.status} log=${output.absolutePath}")
        return output
    }

    fun runGoldenS1(): File {
        val role = "text_encoder_split_a1"
        val output = newLog("s1_golden")
        val inputShape = longArrayOf(1, 512, 2560)
        val maskShape = longArrayOf(1, 1, 512, 512)
        val fixtureDir = File(logsDir.parentFile, "fixtures/s1_golden/te_split_a1_16a8w_runtime_mask_finite")
        val inputFile = File(fixtureDir, "input_h3_fp32.raw")
        val expectedFile = File(fixtureDir, "expected_h6_fp32.raw")
        val maskFile = File(logsDir.parentFile, "fixtures/tokenizer/serene_mountain/additive_mask_fp32.raw")
        val expectedCosineMin = 0.999
        val result = runCatching {
            requireFixture(inputFile, 5_242_880, "909a49cb3c66015812dc4434a80c500fe18b6f678cd8592260c5ad31ab250fdd")
            requireFixture(expectedFile, 5_242_880, "0760f124aa225ff42c53b09742e2a395fbea339a670ed784b474b86db8812bf7")
            requireFixture(maskFile, 1_048_576, "e0f093310b4b0233c4d139212305e92c1866606760bb2b09ac72a6d3ad7eaa0c")
            val artifact = manifest.artifact(role)
            val model = store.requireArtifact(manifest, role)
            val input = readFloat32(inputFile)
            val mask = readFloat32(maskFile)
            val expected = readFloat32(expectedFile)
            check(input.size.toLong() == Tensor.numel(inputShape))
            check(mask.size.toLong() == Tensor.numel(maskShape))
            check(expected.size == input.size)
            val module = Module.load(model.absolutePath, Module.LOAD_MODE_MMAP)
            try {
                module.loadMethod("forward")
                val started = android.os.SystemClock.elapsedRealtime()
                val values = module.forward(
                    EValue.from(Tensor.fromBlob(input, inputShape)),
                    EValue.from(Tensor.fromBlob(mask, maskShape)),
                )
                val inferenceMs = android.os.SystemClock.elapsedRealtime() - started
                check(values.size == 1) { "Expected one output, got ${values.size}" }
                check(values[0].isTensor) { "Output 0 is not a tensor" }
                val tensor = values[0].toTensor()
                check(tensor.shape().contentEquals(inputShape)) {
                    "Unexpected output shape ${tensor.shape().contentToString()}"
                }
                val actual = tensor.getDataAsFloatArray()
                val metrics = compare(actual, expected)
                val actualFile = File(fixtureDir, "actual_h6_fp32.raw")
                writeFloat32(actualFile, actual)
                GoldenResult(
                    status = if (metrics.cosine >= expectedCosineMin) "PASS" else "FAIL",
                    artifactRole = role,
                    artifactSha256 = artifact.sha256,
                    loadMode = "LOAD_MODE_MMAP",
                    inputShape = inputShape.toList(),
                    maskShape = maskShape.toList(),
                    outputShape = tensor.shape().toList(),
                    expectedCosineMin = expectedCosineMin,
                    cosine = metrics.cosine,
                    maxAbsError = metrics.maxAbsError,
                    rmse = metrics.rmse,
                    inferenceMs = inferenceMs,
                    actualOutputPath = actualFile.absolutePath,
                    qnnVersion = manifest.qnnVersion,
                )
            } finally {
                module.destroy()
            }
        }.getOrElse {
            GoldenResult(
                status = "FAIL",
                artifactRole = role,
                artifactSha256 = manifest.artifact(role).sha256,
                loadMode = "LOAD_MODE_MMAP",
                inputShape = inputShape.toList(),
                maskShape = maskShape.toList(),
                outputShape = inputShape.toList(),
                expectedCosineMin = expectedCosineMin,
                qnnVersion = manifest.qnnVersion,
                error = it.stackTraceToString(),
            )
        }
        output.writeText(json.encodeToString(result) + "\n")
        Log.i(TAG, "S1_GOLDEN_${result.status} cosine=${result.cosine} log=${output.absolutePath}")
        return output
    }

    suspend fun runSwapReclamation(): File {
        val teRole = "text_encoder_split_b"
        val ditRole = "dit_single_blocks_0_to_19_merged"
        val output = newLog("s2_swap")
        val markerFile = File(logsDir, "s2_marker.txt")
        val snapshots = mutableListOf<MemorySnapshot>()
        fun capture(marker: String) {
            snapshots += memory(marker)
            markerFile.writeText("$marker ${android.os.Process.myPid()}\n")
            Log.i(TAG, "$marker pid=${android.os.Process.myPid()}")
        }
        val result = try {
            capture("S2_BASELINE")
            delay(2_000)
            val te = Module.load(store.requireArtifact(manifest, teRole).absolutePath, Module.LOAD_MODE_MMAP)
            try {
                te.loadMethod("forward")
                capture("S2_TE_LOADED")
                delay(5_000)
            } finally {
                te.destroy()
            }
            capture("S2_TE_DESTROYED_IMMEDIATE")
            delay(5_000)
            capture("S2_TE_DESTROYED_SETTLED")
            val dit = Module.load(store.requireArtifact(manifest, ditRole).absolutePath, Module.LOAD_MODE_MMAP)
            try {
                dit.loadMethod("forward")
                capture("S2_DIT_LOADED")
                delay(5_000)
            } finally {
                dit.destroy()
            }
            delay(2_000)
            capture("S2_DIT_DESTROYED_SETTLED")
            SwapResult(
                status = "PASS",
                loadMode = "LOAD_MODE_MMAP",
                teRole = teRole,
                ditRole = ditRole,
                snapshots = snapshots,
                note = "PASS criterion: the merged 20-block DiT context loaded after the full-scale TE split B module was destroyed. Process RSS is diagnostic only; dmabuf_dump is blind to HTP context memory on this device.",
            )
        } catch (error: Throwable) {
            SwapResult("S2_SWAP_RECLAMATION", "FAIL", "LOAD_MODE_MMAP", teRole, ditRole, snapshots, "Load/destroy cycle failed.", error.stackTraceToString())
        }
        output.writeText(json.encodeToString(result) + "\n")
        Log.i(TAG, "S2_${result.status} log=${output.absolutePath}")
        return output
    }

    private fun memory(marker: String): MemorySnapshot {
        val debug = Debug.MemoryInfo().also(Debug::getMemoryInfo)
        val status = File("/proc/self/status").takeIf(File::isFile)?.readLines().orEmpty()
        fun kb(name: String): Long? = status.firstOrNull { it.startsWith("$name:") }
            ?.substringAfter(':')?.trim()?.substringBefore(' ')?.toLongOrNull()
        return MemorySnapshot(
            marker = marker,
            elapsedRealtimeMs = android.os.SystemClock.elapsedRealtime(),
            totalPssKb = debug.totalPss,
            totalPrivateDirtyKb = debug.totalPrivateDirty,
            vmRssKb = kb("VmRSS"),
            vmHwmKb = kb("VmHWM"),
            rssAnonKb = kb("RssAnon"),
            rssFileKb = kb("RssFile"),
            rssShmemKb = kb("RssShmem"),
            vmSwapKb = kb("VmSwap"),
        )
    }

    private data class Metrics(val cosine: Double, val maxAbsError: Double, val rmse: Double)

    private fun compare(actual: FloatArray, expected: FloatArray): Metrics {
        check(actual.size == expected.size)
        var dot = 0.0
        var normActual = 0.0
        var normExpected = 0.0
        var squaredError = 0.0
        var maxAbsError = 0.0
        actual.indices.forEach { index ->
            val a = actual[index].toDouble()
            val e = expected[index].toDouble()
            check(a.isFinite()) { "Non-finite output at index $index: $a" }
            dot += a * e
            normActual += a * a
            normExpected += e * e
            val error = a - e
            squaredError += error * error
            maxAbsError = maxOf(maxAbsError, kotlin.math.abs(error))
        }
        check(normActual > 0.0 && normExpected > 0.0)
        return Metrics(
            cosine = dot / sqrt(normActual * normExpected),
            maxAbsError = maxAbsError,
            rmse = sqrt(squaredError / actual.size),
        )
    }

    private fun readFloat32(file: File): FloatArray {
        val bytes = file.readBytes()
        check(bytes.size % Float.SIZE_BYTES == 0)
        val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        return FloatArray(buffer.remaining()).also(buffer::get)
    }

    private fun writeFloat32(file: File, values: FloatArray) {
        file.parentFile?.mkdirs()
        val buffer = ByteBuffer.allocate(values.size * Float.SIZE_BYTES).order(ByteOrder.LITTLE_ENDIAN)
        buffer.asFloatBuffer().put(values)
        file.writeBytes(buffer.array())
    }

    private fun requireFixture(file: File, bytes: Long, expectedSha256: String) {
        check(file.isFile) { "Missing fixture ${file.absolutePath}" }
        check(file.length() == bytes) { "Fixture size mismatch for ${file.absolutePath}" }
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().buffered().use { input ->
            val block = ByteArray(DEFAULT_BUFFER_SIZE)
            while (true) {
                val count = input.read(block)
                if (count < 0) break
                digest.update(block, 0, count)
            }
        }
        val actual = digest.digest().joinToString("") { "%02x".format(it) }
        check(actual == expectedSha256) { "Fixture SHA-256 mismatch for ${file.absolutePath}: $actual" }
    }

    private fun newLog(prefix: String): File {
        logsDir.mkdirs()
        return File(logsDir, "${prefix}_${System.currentTimeMillis()}.json")
    }

    private companion object { const val TAG = "BonsaiSmoke" }
}
