package com.kgonia.imagegeneration.pipeline

import android.os.SystemClock
import android.util.Log
import com.kgonia.imagegeneration.data.ArtifactManifest
import com.kgonia.imagegeneration.data.ArtifactStore
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import kotlin.math.abs
import kotlin.math.sqrt
import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import org.pytorch.executorch.EValue
import org.pytorch.executorch.Module
import org.pytorch.executorch.Tensor

@Serializable
data class DitStepResult(
    val step: Int,
    val stageMs: Map<String, Long>,
    val noisePredSha256: String,
    val latentAfterSha256: String,
)

@Serializable
data class DitModeAResult(
    val test: String = "PHASE2_DIT_MODE_A_FIXTURE_FED",
    val status: String,
    val expectedFinalLatentSha256: String = FINAL_LATENT_SHA,
    val actualFinalLatentSha256: String? = null,
    val finalLatentCosine: Double? = null,
    val finalLatentMaxAbsError: Double? = null,
    val steps: List<DitStepResult> = emptyList(),
    val outputPath: String? = null,
    val error: String? = null,
)

class DitGateRunner(private val filesDir: File) {
    private val json = Json { prettyPrint = true }

    fun runModeA(store: ArtifactStore, manifest: ArtifactManifest): File {
        val log = newLog("phase2_dit_mode_a")
        val steps = mutableListOf<DitStepResult>()
        val result = runCatching {
            val txtFile = File(filesDir, "fixtures/dit_bridge/context_embedder/expected_txt_fp32.raw")
            val initialFile = File(filesDir, "fixtures/dit/initial_noise_seed42/noise_fp32.raw")
            val expectedFile = File(filesDir, "fixtures/dit/final_latent_seed42/final_latent_fp32.raw")
            requireSha(txtFile, TXT_SHA)
            requireSha(initialFile, INITIAL_LATENT_SHA)
            requireSha(expectedFile, FINAL_LATENT_SHA)
            val txt = readFloat32(txtFile, TXT_NUMEL)
            val latent = readFloat32(initialFile, LATENT_NUMEL)

            for (step in DT.indices) {
                val stageMs = linkedMapOf<String, Long>()
                Log.i(TAG, "DIT_MODE_A_STEP_START step=$step")
                val img = runSingleOutput(
                    store, manifest, "latent_to_img_embedding_cpu_glue",
                    arrayOf(floatValue(latent, LATENT_SHAPE)), IMG_SHAPE, stageMs, "x_embedder",
                )
                val (qImg, qTxt) = runBlocks(store, manifest, img, txt, step, stageMs)
                val hidden = FloatArray(HIDDEN_NUMEL)
                System.arraycopy(qTxt, 0, hidden, 0, TXT_NUMEL)
                System.arraycopy(qImg, 0, hidden, TXT_NUMEL, IMG_NUMEL)
                val hiddenOut = runSingles(store, manifest, hidden, step, stageMs)
                val imgHidden = hiddenOut.copyOfRange(TXT_NUMEL, HIDDEN_NUMEL)
                val noise = runNorm(store, manifest, imgHidden, step, stageMs)
                for (index in latent.indices) latent[index] = latent[index] + DT[step] * noise[index]
                val noiseBytes = floatBytes(noise)
                val latentBytes = floatBytes(latent)
                steps += DitStepResult(step, stageMs, sha256(noiseBytes), sha256(latentBytes))
                Log.i(TAG, "DIT_MODE_A_STEP_END step=$step latentSha=${steps.last().latentAfterSha256}")
                System.gc()
            }

            val actualBytes = floatBytes(latent)
            val actualSha = sha256(actualBytes)
            val metrics = compare(latent, readFloat32(expectedFile, LATENT_NUMEL))
            val output = File(filesDir, "outputs/dit_mode_a_final_latent_fp32.raw")
            output.parentFile?.mkdirs()
            output.writeBytes(actualBytes)
            DitModeAResult(
                status = if (actualSha == FINAL_LATENT_SHA) "PASS" else "FAIL",
                actualFinalLatentSha256 = actualSha,
                finalLatentCosine = metrics.first,
                finalLatentMaxAbsError = metrics.second,
                steps = steps,
                outputPath = output.absolutePath,
            )
        }.getOrElse {
            DitModeAResult(status = "FAIL", steps = steps, error = it.stackTraceToString())
        }
        log.writeText(json.encodeToString(result) + "\n")
        Log.i(TAG, "DIT_MODE_A_${result.status} sha=${result.actualFinalLatentSha256} log=${log.absolutePath}")
        return log
    }

    private fun runBlocks(
        store: ArtifactStore,
        manifest: ArtifactManifest,
        img: FloatArray,
        txt: FloatArray,
        step: Int,
        stageMs: MutableMap<String, Long>,
    ): Pair<FloatArray, FloatArray> {
        val compact = loadCompactStep(step)
        val inputs = ArrayList<EValue>(14)
        inputs += floatValue(img, IMG_SHAPE)
        inputs += floatValue(txt, TXT_SHAPE)
        for (index in 0 until 6) inputs += floatValue(broadcast(compact[index], IMG_TOKENS), IMG_SHAPE)
        for (index in 6 until 12) inputs += floatValue(broadcast(compact[index], TXT_TOKENS), TXT_SHAPE)
        val started = SystemClock.elapsedRealtime()
        val module = Module.load(
            store.requireArtifact(manifest, "dit_double_blocks_0_to_4").absolutePath,
            Module.LOAD_MODE_MMAP,
        )
        return try {
            module.loadMethod("forward")
            val values = module.forward(*inputs.toTypedArray())
            check(values.size == 2 && values.all(EValue::isTensor))
            val imgTensor = values[0].toTensor()
            val txtTensor = values[1].toTensor()
            check(imgTensor.shape().contentEquals(IMG_SHAPE))
            check(txtTensor.shape().contentEquals(TXT_SHAPE))
            imgTensor.getDataAsFloatArray() to txtTensor.getDataAsFloatArray()
        } finally {
            module.destroy()
            stageMs["blocks5"] = SystemClock.elapsedRealtime() - started
        }
    }

    private fun runSingles(
        store: ArtifactStore,
        manifest: ArtifactManifest,
        hidden: FloatArray,
        step: Int,
        stageMs: MutableMap<String, Long>,
    ): FloatArray {
        val compact = loadCompactStep(step)
        return runSingleOutput(
            store, manifest, "dit_single_blocks_0_to_19_merged",
            arrayOf(
                floatValue(hidden, HIDDEN_SHAPE),
                floatValue(broadcast(compact[12], HIDDEN_TOKENS), HIDDEN_SHAPE),
                floatValue(broadcast(compact[13], HIDDEN_TOKENS), HIDDEN_SHAPE),
                floatValue(broadcast(compact[14], HIDDEN_TOKENS), HIDDEN_SHAPE),
            ),
            HIDDEN_SHAPE, stageMs, "singles0_19",
        )
    }

    private fun runNorm(
        store: ArtifactStore,
        manifest: ArtifactManifest,
        imgHidden: FloatArray,
        step: Int,
        stageMs: MutableMap<String, Long>,
    ): FloatArray {
        val compact = loadCompactStep(step)
        return runSingleOutput(
            store, manifest, "norm_proj_to_noise_pred_cpu_glue",
            arrayOf(
                floatValue(imgHidden, IMG_SHAPE),
                floatValue(broadcast(compact[15], IMG_TOKENS), IMG_SHAPE),
                floatValue(broadcast(compact[16], IMG_TOKENS), IMG_SHAPE),
            ),
            LATENT_SHAPE, stageMs, "norm_proj",
        )
    }

    private fun runSingleOutput(
        store: ArtifactStore,
        manifest: ArtifactManifest,
        role: String,
        inputs: Array<EValue>,
        expectedShape: LongArray,
        stageMs: MutableMap<String, Long>,
        timingName: String,
    ): FloatArray {
        val started = SystemClock.elapsedRealtime()
        val module = Module.load(store.requireArtifact(manifest, role).absolutePath, Module.LOAD_MODE_MMAP)
        return try {
            module.loadMethod("forward")
            val values = module.forward(*inputs)
            check(values.size == 1 && values[0].isTensor)
            val tensor = values[0].toTensor()
            check(tensor.shape().contentEquals(expectedShape)) {
                "$role output ${tensor.shape().contentToString()} != ${expectedShape.contentToString()}"
            }
            tensor.getDataAsFloatArray()
        } finally {
            module.destroy()
            stageMs[timingName] = SystemClock.elapsedRealtime() - started
        }
    }

    private fun loadCompactStep(step: Int): List<FloatArray> {
        val dir = File(filesDir, "fixtures/dit_bridge/conditioning_pack/step$step")
        return MOD_NAMES.mapIndexed { index, name ->
            readFloat32(File(dir, "%02d_%s_fp32.raw".format(index, name)), INNER_DIM)
        }
    }

    private fun broadcast(compact: FloatArray, rows: Int): FloatArray {
        check(compact.size == INNER_DIM)
        val result = FloatArray(rows * INNER_DIM)
        for (row in 0 until rows) System.arraycopy(compact, 0, result, row * INNER_DIM, INNER_DIM)
        return result
    }

    private fun floatValue(values: FloatArray, shape: LongArray): EValue =
        EValue.from(Tensor.fromBlob(values, shape))

    private fun readFloat32(file: File, count: Int): FloatArray {
        val bytes = file.readBytes()
        check(bytes.size == count * Float.SIZE_BYTES) { "Unexpected fixture size: ${file.absolutePath}" }
        val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        return FloatArray(count).also(buffer::get)
    }

    private fun floatBytes(values: FloatArray): ByteArray =
        ByteBuffer.allocate(values.size * Float.SIZE_BYTES).order(ByteOrder.LITTLE_ENDIAN)
            .also { it.asFloatBuffer().put(values) }.array()

    private fun compare(actual: FloatArray, expected: FloatArray): Pair<Double, Double> {
        var dot = 0.0
        var aa = 0.0
        var ee = 0.0
        var maxAbs = 0.0
        for (index in actual.indices) {
            val a = actual[index].toDouble()
            val e = expected[index].toDouble()
            dot += a * e
            aa += a * a
            ee += e * e
            maxAbs = maxOf(maxAbs, abs(a - e))
        }
        return dot / sqrt(aa * ee) to maxAbs
    }

    private fun requireSha(file: File, expected: String) {
        check(file.isFile && sha256(file.readBytes()) == expected) { "Fixture SHA-256 mismatch: ${file.absolutePath}" }
    }

    private fun sha256(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }

    private fun newLog(prefix: String): File {
        val dir = File(filesDir, "logs").apply { mkdirs() }
        return File(dir, "${prefix}_${System.currentTimeMillis()}.json")
    }

    private companion object {
        const val TAG = "BonsaiDit"
        const val IMG_TOKENS = 1024
        const val TXT_TOKENS = 512
        const val HIDDEN_TOKENS = 1536
        const val INNER_DIM = 3072
        const val LATENT_CHANNELS = 128
        const val IMG_NUMEL = IMG_TOKENS * INNER_DIM
        const val TXT_NUMEL = TXT_TOKENS * INNER_DIM
        const val HIDDEN_NUMEL = HIDDEN_TOKENS * INNER_DIM
        const val LATENT_NUMEL = IMG_TOKENS * LATENT_CHANNELS
        val IMG_SHAPE = longArrayOf(1, IMG_TOKENS.toLong(), INNER_DIM.toLong())
        val TXT_SHAPE = longArrayOf(1, TXT_TOKENS.toLong(), INNER_DIM.toLong())
        val HIDDEN_SHAPE = longArrayOf(1, HIDDEN_TOKENS.toLong(), INNER_DIM.toLong())
        val LATENT_SHAPE = longArrayOf(1, IMG_TOKENS.toLong(), LATENT_CHANNELS.toLong())
        val DT = floatArrayOf(-0.04191462837381876f, -0.07410353992954444f, -0.16648527300641258f, -0.7174965586902242f)
        val MOD_NAMES = listOf(
            "mod_img_shift_msa", "mod_img_scale_msa", "mod_img_gate_msa",
            "mod_img_shift_mlp", "mod_img_scale_mlp", "mod_img_gate_mlp",
            "mod_txt_shift_msa", "mod_txt_scale_msa", "mod_txt_gate_msa",
            "mod_txt_shift_mlp", "mod_txt_scale_mlp", "mod_txt_gate_mlp",
            "mod_single_shift", "mod_single_scale", "mod_single_gate",
            "norm_out_scale", "norm_out_shift",
        )
        const val TXT_SHA = "47d1843891efdc4a72f6430e7c38fdc57cbf7297ced2b2eeb8691948f0316250"
        const val INITIAL_LATENT_SHA = "f14d7fb59e06bc76b7488c9c5dd52fbec6688f586b6ceb3eebcfcb2d128291a3"
    }
}

private const val FINAL_LATENT_SHA = "ff328b35266aae40c5f5fc1e6b50f5c6e0209ffa6ba1e4f2f521101d296dd796"
