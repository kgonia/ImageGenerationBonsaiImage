package com.kgonia.imagegeneration.pipeline

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Log
import android.util.Half
import com.kgonia.imagegeneration.data.ArtifactManifest
import com.kgonia.imagegeneration.data.ArtifactStore
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import kotlin.math.log10
import kotlin.math.round
import kotlin.math.sqrt
import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import org.pytorch.executorch.EValue
import org.pytorch.executorch.Module
import org.pytorch.executorch.Tensor

@Serializable
data class TokenFixtureResult(
    val name: String,
    val status: String,
    val tokenCount: Int? = null,
    val inputIdsSha256: String? = null,
    val attentionMaskSha256: String? = null,
    val additiveMaskSha256: String? = null,
    val error: String? = null,
)

@Serializable
data class TokenGateResult(
    val test: String = "PHASE2_TOKENIZER_GOLDEN",
    val status: String,
    val tokenizer: String = "Kotlin Qwen2 byte-level BPE",
    val fixtures: List<TokenFixtureResult>,
)

@Serializable
data class EmbeddingGateResult(
    val test: String = "PHASE2_TE_PROMPT_EMBEDS_GOLDEN",
    val status: String,
    val prompt: String,
    val loadMode: String = "LOAD_MODE_MMAP",
    val stageMs: Map<String, Long>,
    val expectedSha256: String,
    val actualSha256: String? = null,
    val cosine: Double? = null,
    val maxAbsError: Double? = null,
    val actualOutputPath: String? = null,
    val error: String? = null,
)

@Serializable
data class VaeGateResult(
    val test: String = "PHASE2_VAE_GOLDEN",
    val status: String,
    val artifactRole: String = "vae_decoder_cpu_xnnpack",
    val inputShape: List<Long> = listOf(1, 1024, 128),
    val outputShape: List<Long>? = null,
    val inferenceMs: Long? = null,
    val pixelMaxAbsError: Int? = null,
    val pixelPsnrDb: Double? = null,
    val pixelGlobalSsim: Double? = null,
    val outputPngPath: String? = null,
    val outputPngSha256: String? = null,
    val error: String? = null,
)

class Phase2GateRunner(private val filesDir: File) {
    private val json = Json { prettyPrint = true }

    fun runTokenizerGate(): File {
        val tokenizerDir = File(filesDir, "tokenizer")
        val tokenizer = Qwen2Tokenizer(File(tokenizerDir, "vocab.json"), File(tokenizerDir, "merges.txt"))
        val fixtures = listOf(
            "serene_mountain" to "a serene mountain lake at sunset, golden light reflecting on calm water, photorealistic",
            "blue_labrador" to "a blue labrador retriever sitting beside a lake at sunrise, cinematic, photorealistic",
        ).map { (name, prompt) ->
            runCatching {
                val expectedDir = File(filesDir, "fixtures/tokenizer/$name")
                val actual = tokenizer.encodePrompt(prompt)
                val ids = longsToBytes(actual.inputIds)
                val attention = longsToBytes(actual.attentionMask)
                val mask = floatsToBytes(actual.additiveMask)
                check(ids.contentEquals(File(expectedDir, "input_ids_i64.raw").readBytes())) { "input_ids mismatch" }
                check(attention.contentEquals(File(expectedDir, "attention_mask_i64.raw").readBytes())) { "attention_mask mismatch" }
                check(mask.contentEquals(File(expectedDir, "additive_mask_fp32.raw").readBytes())) { "additive_mask mismatch" }
                TokenFixtureResult(
                    name = name,
                    status = "PASS",
                    tokenCount = actual.tokenCount,
                    inputIdsSha256 = sha256(ids),
                    attentionMaskSha256 = sha256(attention),
                    additiveMaskSha256 = sha256(mask),
                )
            }.getOrElse {
                TokenFixtureResult(name, "FAIL", error = it.stackTraceToString())
            }
        }
        val result = TokenGateResult(status = if (fixtures.all { it.status == "PASS" }) "PASS" else "FAIL", fixtures = fixtures)
        val logsDir = File(filesDir, "logs").apply { mkdirs() }
        val output = File(logsDir, "phase2_tokens_${System.currentTimeMillis()}.json")
        output.writeText(json.encodeToString(result) + "\n")
        Log.i(TAG, "PHASE2_TOKENS_${result.status} log=${output.absolutePath}")
        return output
    }

    fun runEmbeddingGate(store: ArtifactStore, manifest: ArtifactManifest): File {
        val prompt = "a serene mountain lake at sunset, golden light reflecting on calm water, photorealistic"
        val expectedSha = "f3ec3ace4a72b4305d1d427451024c648a4437722df105911f1a117948bb995a"
        val stageMs = linkedMapOf<String, Long>()
        val output = newLog("phase2_embeds")
        val result = runCatching {
            val tokens = Qwen2Tokenizer(
                File(filesDir, "tokenizer/vocab.json"),
                File(filesDir, "tokenizer/merges.txt"),
            ).encodePrompt(prompt)
            System.gc()
            val maskTensor = EValue.from(Tensor.fromBlob(tokens.additiveMask, MASK_SHAPE))
            var hidden = runStage(
                store,
                manifest,
                "text_encoder_split_a0",
                arrayOf(EValue.from(Tensor.fromBlob(tokens.inputIds, IDS_SHAPE)), maskTensor),
                stageMs,
            )
            hidden = runStage(
                store,
                manifest,
                "text_encoder_split_a1",
                arrayOf(EValue.from(Tensor.fromBlob(hidden, HIDDEN_SHAPE)), maskTensor),
                stageMs,
            )
            val h9 = runStage(
                store,
                manifest,
                "text_encoder_split_a2",
                arrayOf(EValue.from(Tensor.fromBlob(hidden, HIDDEN_SHAPE)), maskTensor),
                stageMs,
            )
            val h18 = runStage(
                store,
                manifest,
                "text_encoder_split_b",
                arrayOf(EValue.from(Tensor.fromBlob(h9, HIDDEN_SHAPE)), maskTensor),
                stageMs,
            )
            val h27 = runStage(
                store,
                manifest,
                "text_encoder_split_c",
                arrayOf(EValue.from(Tensor.fromBlob(h18, HIDDEN_SHAPE)), maskTensor),
                stageMs,
            )
            val actual = stackFp16(h9, h18, h27)
            val expectedFile = File(filesDir, "fixtures/prompt_embeds/serene_mountain/prompt_embeds_fp16.raw")
            val expected = expectedFile.readBytes()
            check(expected.size == actual.size) { "Embedding byte size ${actual.size} != ${expected.size}" }
            val metrics = compareHalf(actual, expected)
            val actualFile = File(filesDir, "fixtures/prompt_embeds/serene_mountain/actual_prompt_embeds_fp16.raw")
            actualFile.parentFile?.mkdirs()
            actualFile.writeBytes(actual)
            val actualSha = sha256(actual)
            EmbeddingGateResult(
                status = if (actualSha == expectedSha) "PASS" else "FAIL",
                prompt = prompt,
                stageMs = stageMs,
                expectedSha256 = expectedSha,
                actualSha256 = actualSha,
                cosine = metrics.first,
                maxAbsError = metrics.second,
                actualOutputPath = actualFile.absolutePath,
            )
        }.getOrElse {
            EmbeddingGateResult(
                status = "FAIL",
                prompt = prompt,
                stageMs = stageMs,
                expectedSha256 = expectedSha,
                error = it.stackTraceToString(),
            )
        }
        output.writeText(json.encodeToString(result) + "\n")
        Log.i(TAG, "PHASE2_EMBEDS_${result.status} sha=${result.actualSha256} cosine=${result.cosine} log=${output.absolutePath}")
        return output
    }

    fun runVaeGate(store: ArtifactStore, manifest: ArtifactManifest): File {
        val output = newLog("phase2_vae")
        val result = runCatching {
            val latentBytes = File(filesDir, "fixtures/dit/final_latent_seed42/final_latent_fp32.raw").readBytes()
            check(latentBytes.size == 524_288)
            val floats = ByteBuffer.wrap(latentBytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
            val half = ShortArray(floats.remaining())
            for (index in half.indices) half[index] = Half.toHalf(floats.get())
            val module = Module.load(
                store.requireArtifact(manifest, "vae_decoder_cpu_xnnpack").absolutePath,
                Module.LOAD_MODE_MMAP,
            )
            var outputShape: List<Long> = emptyList()
            val imageHalf: ShortArray
            val inferenceMs: Long
            try {
                module.loadMethod("forward")
                val started = android.os.SystemClock.elapsedRealtime()
                val values = module.forward(EValue.from(Tensor.fromBlob(half, LATENT_SHAPE)))
                inferenceMs = android.os.SystemClock.elapsedRealtime() - started
                check(values.size == 1 && values[0].isTensor)
                val tensor = values[0].toTensor()
                check(tensor.shape().contentEquals(IMAGE_SHAPE)) {
                    "VAE output shape ${tensor.shape().contentToString()}"
                }
                outputShape = tensor.shape().toList()
                imageHalf = tensor.getDataAsShortArray()
            } finally {
                module.destroy()
            }
            val pixels = imageToArgb(imageHalf)
            val bitmap = Bitmap.createBitmap(pixels, 512, 512, Bitmap.Config.ARGB_8888)
            val png = File(filesDir, "outputs/vae_pte_gate_track2_latent_android.png")
            png.parentFile?.mkdirs()
            png.outputStream().use { stream -> check(bitmap.compress(Bitmap.CompressFormat.PNG, 100, stream)) }
            val reference = BitmapFactory.decodeFile(
                File(filesDir, "fixtures/dit/final_latent_seed42/vae_pte_gate_track2_latent.png").absolutePath
            ) ?: error("Could not decode VAE reference PNG")
            val expectedPixels = IntArray(512 * 512)
            reference.getPixels(expectedPixels, 0, 512, 0, 0, 512, 512)
            val metrics = pixelMetrics(pixels, expectedPixels)
            bitmap.recycle()
            reference.recycle()
            VaeGateResult(
                status = if (metrics.psnrDb >= 20.0 && metrics.globalSsim >= 0.90) "PASS" else "FAIL",
                outputShape = outputShape,
                inferenceMs = inferenceMs,
                pixelMaxAbsError = metrics.maxAbsError,
                pixelPsnrDb = metrics.psnrDb,
                pixelGlobalSsim = metrics.globalSsim,
                outputPngPath = png.absolutePath,
                outputPngSha256 = sha256(png.readBytes()),
            )
        }.getOrElse {
            VaeGateResult(status = "FAIL", error = it.stackTraceToString())
        }
        output.writeText(json.encodeToString(result) + "\n")
        Log.i(TAG, "PHASE2_VAE_${result.status} psnr=${result.pixelPsnrDb} log=${output.absolutePath}")
        return output
    }

    private fun runStage(
        store: ArtifactStore,
        manifest: ArtifactManifest,
        role: String,
        inputs: Array<EValue>,
        stageMs: MutableMap<String, Long>,
    ): FloatArray {
        Log.i(TAG, "TE_STAGE_START role=$role")
        val started = android.os.SystemClock.elapsedRealtime()
        val module = Module.load(store.requireArtifact(manifest, role).absolutePath, Module.LOAD_MODE_MMAP)
        return try {
            module.loadMethod("forward")
            val values = module.forward(*inputs)
            check(values.size == 1 && values[0].isTensor) { "$role did not return one tensor" }
            val tensor = values[0].toTensor()
            check(tensor.shape().contentEquals(HIDDEN_SHAPE)) {
                "$role output shape ${tensor.shape().contentToString()} != ${HIDDEN_SHAPE.contentToString()}"
            }
            tensor.getDataAsFloatArray()
        } finally {
            module.destroy()
            stageMs[role] = android.os.SystemClock.elapsedRealtime() - started
            Log.i(TAG, "TE_STAGE_END role=$role elapsedMs=${stageMs[role]}")
        }
    }

    private fun stackFp16(h9: FloatArray, h18: FloatArray, h27: FloatArray): ByteArray {
        val hidden = HIDDEN_SHAPE.last().toInt()
        check(h9.size == 512 * hidden && h18.size == h9.size && h27.size == h9.size)
        val shorts = ShortArray(512 * hidden * 3)
        var destination = 0
        for (token in 0 until 512) {
            val source = token * hidden
            for (layer in arrayOf(h9, h18, h27)) {
                for (index in 0 until hidden) shorts[destination++] = Half.toHalf(layer[source + index])
            }
        }
        return ByteBuffer.allocate(shorts.size * Short.SIZE_BYTES).order(ByteOrder.LITTLE_ENDIAN)
            .also { it.asShortBuffer().put(shorts) }.array()
    }

    private fun compareHalf(actual: ByteArray, expected: ByteArray): Pair<Double, Double> {
        val a = ByteBuffer.wrap(actual).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
        val e = ByteBuffer.wrap(expected).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
        var dot = 0.0
        var normA = 0.0
        var normE = 0.0
        var maxAbs = 0.0
        while (a.hasRemaining()) {
            val av = Half.toFloat(a.get()).toDouble()
            val ev = Half.toFloat(e.get()).toDouble()
            dot += av * ev
            normA += av * av
            normE += ev * ev
            maxAbs = maxOf(maxAbs, kotlin.math.abs(av - ev))
        }
        return dot / sqrt(normA * normE) to maxAbs
    }

    private fun imageToArgb(chw: ShortArray): IntArray {
        val plane = 512 * 512
        check(chw.size == plane * 3)
        fun channel(index: Int): Int {
            val value = Half.toFloat(chw[index]).coerceIn(-1f, 1f)
            return round((value + 1f) * 127.5f).toInt().coerceIn(0, 255)
        }
        return IntArray(plane) { index ->
            val red = channel(index)
            val green = channel(plane + index)
            val blue = channel(2 * plane + index)
            (0xff shl 24) or (red shl 16) or (green shl 8) or blue
        }
    }

    private data class ImageMetrics(val maxAbsError: Int, val psnrDb: Double, val globalSsim: Double)

    private fun pixelMetrics(actual: IntArray, expected: IntArray): ImageMetrics {
        check(actual.size == expected.size)
        var maxAbs = 0
        var squared = 0.0
        var sumA = 0.0
        var sumE = 0.0
        var sumAA = 0.0
        var sumEE = 0.0
        var sumAE = 0.0
        for (index in actual.indices) {
            for (shift in intArrayOf(16, 8, 0)) {
                val av = ((actual[index] shr shift) and 0xff).toDouble()
                val ev = ((expected[index] shr shift) and 0xff).toDouble()
                val error = av - ev
                maxAbs = maxOf(maxAbs, kotlin.math.abs(error).toInt())
                squared += error * error
                sumA += av
                sumE += ev
                sumAA += av * av
                sumEE += ev * ev
                sumAE += av * ev
            }
        }
        val count = (actual.size * 3).toDouble()
        val meanA = sumA / count
        val meanE = sumE / count
        val varianceA = sumAA / count - meanA * meanA
        val varianceE = sumEE / count - meanE * meanE
        val covariance = sumAE / count - meanA * meanE
        val c1 = (0.01 * 255.0) * (0.01 * 255.0)
        val c2 = (0.03 * 255.0) * (0.03 * 255.0)
        val ssim = ((2.0 * meanA * meanE + c1) * (2.0 * covariance + c2)) /
            ((meanA * meanA + meanE * meanE + c1) * (varianceA + varianceE + c2))
        val psnr = if (squared == 0.0) 999.0 else 10.0 * log10(255.0 * 255.0 / (squared / count))
        return ImageMetrics(maxAbs, psnr, ssim)
    }

    private fun longsToBytes(values: LongArray): ByteArray =
        ByteBuffer.allocate(values.size * Long.SIZE_BYTES).order(ByteOrder.LITTLE_ENDIAN)
            .also { it.asLongBuffer().put(values) }.array()

    private fun floatsToBytes(values: FloatArray): ByteArray =
        ByteBuffer.allocate(values.size * Float.SIZE_BYTES).order(ByteOrder.LITTLE_ENDIAN)
            .also { it.asFloatBuffer().put(values) }.array()

    private fun newLog(prefix: String): File {
        val logsDir = File(filesDir, "logs").apply { mkdirs() }
        return File(logsDir, "${prefix}_${System.currentTimeMillis()}.json")
    }

    private fun sha256(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }

    private companion object {
        const val TAG = "BonsaiPhase2"
        val IDS_SHAPE = longArrayOf(1, 512)
        val MASK_SHAPE = longArrayOf(1, 1, 512, 512)
        val HIDDEN_SHAPE = longArrayOf(1, 512, 2560)
        val LATENT_SHAPE = longArrayOf(1, 1024, 128)
        val IMAGE_SHAPE = longArrayOf(1, 3, 512, 512)
    }
}
