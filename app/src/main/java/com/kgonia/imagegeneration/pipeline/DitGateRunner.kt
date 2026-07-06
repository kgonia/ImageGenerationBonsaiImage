package com.kgonia.imagegeneration.pipeline

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.SystemClock
import android.util.Half
import android.util.Log
import com.kgonia.imagegeneration.data.ArtifactManifest
import com.kgonia.imagegeneration.data.ArtifactStore
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import kotlin.math.abs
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
    val gate: String = "latent cosine >= $COSINE_TRIPWIRE vs npu_txt_contract golden; bit-exactness diagnostic only",
    val expectedFinalLatentSha256: String = FINAL_LATENT_SHA,
    val actualFinalLatentSha256: String? = null,
    val bitExact: Boolean? = null,
    val finalLatentCosine: Double? = null,
    val finalLatentMaxAbsError: Double? = null,
    val steps: List<DitStepResult> = emptyList(),
    val outputPath: String? = null,
    val error: String? = null,
)

@Serializable
data class DitModeBResult(
    val test: String = "PHASE2_DIT_MODE_B_LIVE_BRIDGES",
    val status: String,
    val gate: String = "latent cosine >= $COSINE_TRIPWIRE vs npu_txt_contract golden + VAE decode PSNR >= 20 dB / global SSIM >= 0.90 vs producer decode",
    val txtCosineVsFixture: Double? = null,
    val modsMinCosineVsFixture: Double? = null,
    val expectedFinalLatentSha256: String = FINAL_LATENT_SHA,
    val actualFinalLatentSha256: String? = null,
    val finalLatentCosine: Double? = null,
    val finalLatentMaxAbsError: Double? = null,
    val bridgeMs: Map<String, Long> = emptyMap(),
    val steps: List<DitStepResult> = emptyList(),
    val vaeInferenceMs: Long? = null,
    val pixelPsnrDb: Double? = null,
    val pixelGlobalSsim: Double? = null,
    val pixelMaxAbsError: Int? = null,
    val outputLatentPath: String? = null,
    val outputPngPath: String? = null,
    val outputPngSha256: String? = null,
    val error: String? = null,
)

@Serializable
data class E2EResult(
    val test: String = "PHASE2_E2E_PROMPT_TO_PNG",
    val status: String,
    val gate: String = "latent cosine >= $COSINE_TRIPWIRE vs npu_txt_contract golden + VAE decode PSNR >= 20 dB / global SSIM >= 0.90 vs producer decode",
    val prompt: String? = null,
    val embedsSha256: String? = null,
    val embedsMatchFixture: Boolean? = null,
    val teMs: Map<String, Long> = emptyMap(),
    val bridgeMs: Map<String, Long> = emptyMap(),
    val txtCosineVsFixture: Double? = null,
    val actualFinalLatentSha256: String? = null,
    val finalLatentCosine: Double? = null,
    val finalLatentMaxAbsError: Double? = null,
    val steps: List<DitStepResult> = emptyList(),
    val vaeInferenceMs: Long? = null,
    val pixelPsnrDb: Double? = null,
    val pixelGlobalSsim: Double? = null,
    val outputPngPath: String? = null,
    val outputPngSha256: String? = null,
    val totalMs: Long? = null,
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
            requireSha(txtFile, TXT_SHA)
            requireSha(initialFile, INITIAL_LATENT_SHA)
            val txt = readFloat32(txtFile, TXT_NUMEL)
            val latent = readFloat32(initialFile, LATENT_NUMEL)
            val fixtureMods = (0 until DT.size).map { loadCompactStep(it) }

            runDiffusionLoop(store, manifest, txt, latent, fixtureMods, steps)

            val actualBytes = floatBytes(latent)
            val actualSha = sha256(actualBytes)
            val metrics = compare(latent, expectedFinalLatent())
            val output = File(filesDir, "outputs/dit_mode_a_final_latent_fp32.raw")
            output.parentFile?.mkdirs()
            output.writeBytes(actualBytes)
            DitModeAResult(
                status = if (metrics.first >= COSINE_TRIPWIRE) "PASS" else "FAIL",
                actualFinalLatentSha256 = actualSha,
                bitExact = actualSha == FINAL_LATENT_SHA,
                finalLatentCosine = metrics.first,
                finalLatentMaxAbsError = metrics.second,
                steps = steps,
                outputPath = output.absolutePath,
            )
        }.getOrElse {
            DitModeAResult(status = "FAIL", steps = steps, error = it.stackTraceToString())
        }
        log.writeText(json.encodeToString(result) + "\n")
        Log.i(TAG, "DIT_MODE_A_${result.status} cosine=${result.finalLatentCosine} sha=${result.actualFinalLatentSha256} log=${log.absolutePath}")
        return log
    }

    fun runModeB(store: ArtifactStore, manifest: ArtifactManifest): File {
        val log = newLog("phase2_dit_mode_b")
        val steps = mutableListOf<DitStepResult>()
        val bridgeMs = linkedMapOf<String, Long>()
        val result = runCatching {
            val embedsFile = File(filesDir, "fixtures/prompt_embeds/serene_mountain/prompt_embeds_fp16.raw")
            val initialFile = File(filesDir, "fixtures/dit/initial_noise_seed42/noise_fp32.raw")
            requireSha(embedsFile, EMBEDS_SHA)
            requireSha(initialFile, INITIAL_LATENT_SHA)
            val embeds = readFloat16AsFloat32(embedsFile, EMBEDS_NUMEL)
            val latent = readFloat32(initialFile, LATENT_NUMEL)

            Log.i(TAG, "DIT_MODE_B_BRIDGE_START context_embedder")
            val txt = runSingleOutput(
                store, manifest, "prompt_embeds_to_txt_cpu_glue",
                arrayOf(floatValue(embeds, EMBEDS_SHAPE)), TXT_SHAPE, bridgeMs, "context_embedder",
            )
            val txtCos = compare(txt, readFloat32(File(filesDir, "fixtures/dit_bridge/context_embedder/expected_txt_fp32.raw"), TXT_NUMEL)).first
            Log.i(TAG, "DIT_MODE_B_BRIDGE_END context_embedder cosVsFixture=$txtCos")
            System.gc()

            Log.i(TAG, "DIT_MODE_B_BRIDGE_START conditioning_pack")
            val liveMods = runConditioningPack(store, manifest, bridgeMs)
            var modsMinCos = 1.0
            for (step in DT.indices) {
                val fixture = loadCompactStep(step)
                for (index in MOD_NAMES.indices) {
                    modsMinCos = minOf(modsMinCos, compare(liveMods[step][index], fixture[index]).first)
                }
            }
            Log.i(TAG, "DIT_MODE_B_BRIDGE_END conditioning_pack minCosVsFixture=$modsMinCos")
            System.gc()

            runDiffusionLoop(store, manifest, txt, latent, liveMods, steps)

            val actualBytes = floatBytes(latent)
            val actualSha = sha256(actualBytes)
            val metrics = compare(latent, expectedFinalLatent())
            val latentOut = File(filesDir, "outputs/dit_mode_b_final_latent_fp32.raw")
            latentOut.parentFile?.mkdirs()
            latentOut.writeBytes(actualBytes)

            Log.i(TAG, "DIT_MODE_B_VAE_START")
            val decode = decodeLatent(store, manifest, latent)
            val expectedPng = BitmapFactory.decodeFile(
                File(filesDir, "fixtures/dit/final_latent_seed42_npu_txt/expected_decode.png").absolutePath
            ) ?: error("Could not decode expected_decode.png reference")
            val expectedPixels = IntArray(512 * 512)
            expectedPng.getPixels(expectedPixels, 0, 512, 0, 0, 512, 512)
            expectedPng.recycle()
            val pixel = pixelMetrics(decode.pixels, expectedPixels)
            val png = File(filesDir, "outputs/dit_mode_b_device_decode.png")
            png.parentFile?.mkdirs()
            val bitmap = Bitmap.createBitmap(decode.pixels, 512, 512, Bitmap.Config.ARGB_8888)
            png.outputStream().use { stream -> check(bitmap.compress(Bitmap.CompressFormat.PNG, 100, stream)) }
            bitmap.recycle()

            val latentPass = metrics.first >= COSINE_TRIPWIRE
            val imagePass = pixel.psnrDb >= 20.0 && pixel.globalSsim >= 0.90
            DitModeBResult(
                status = if (latentPass && imagePass) "PASS" else "FAIL",
                txtCosineVsFixture = txtCos,
                modsMinCosineVsFixture = modsMinCos,
                actualFinalLatentSha256 = actualSha,
                finalLatentCosine = metrics.first,
                finalLatentMaxAbsError = metrics.second,
                bridgeMs = bridgeMs,
                steps = steps,
                vaeInferenceMs = decode.inferenceMs,
                pixelPsnrDb = pixel.psnrDb,
                pixelGlobalSsim = pixel.globalSsim,
                pixelMaxAbsError = pixel.maxAbsError,
                outputLatentPath = latentOut.absolutePath,
                outputPngPath = png.absolutePath,
                outputPngSha256 = sha256(png.readBytes()),
            )
        }.getOrElse {
            DitModeBResult(status = "FAIL", bridgeMs = bridgeMs, steps = steps, error = it.stackTraceToString())
        }
        log.writeText(json.encodeToString(result) + "\n")
        Log.i(TAG, "DIT_MODE_B_${result.status} cosine=${result.finalLatentCosine} psnr=${result.pixelPsnrDb} log=${log.absolutePath}")
        return log
    }

    fun runE2E(store: ArtifactStore, manifest: ArtifactManifest): File {
        val log = newLog("phase2_e2e_prompt_png")
        val steps = mutableListOf<DitStepResult>()
        val teMs = linkedMapOf<String, Long>()
        val bridgeMs = linkedMapOf<String, Long>()
        val startedTotal = SystemClock.elapsedRealtime()
        val result = runCatching {
            val tokens = Qwen2Tokenizer(
                File(filesDir, "tokenizer/vocab.json"),
                File(filesDir, "tokenizer/merges.txt"),
            ).encodePrompt(PROMPT)
            val maskValue = EValue.from(Tensor.fromBlob(tokens.additiveMask, MASK_SHAPE))
            val idsValue = EValue.from(Tensor.fromBlob(tokens.inputIds, IDS_SHAPE))
            System.gc()
            var hidden = runSingleOutput(store, manifest, "text_encoder_split_a0", arrayOf(idsValue, maskValue), TE_HIDDEN_SHAPE, teMs, "te_a0")
            hidden = runSingleOutput(store, manifest, "text_encoder_split_a1", arrayOf(floatValue(hidden, TE_HIDDEN_SHAPE), maskValue), TE_HIDDEN_SHAPE, teMs, "te_a1")
            val h9 = runSingleOutput(store, manifest, "text_encoder_split_a2", arrayOf(floatValue(hidden, TE_HIDDEN_SHAPE), maskValue), TE_HIDDEN_SHAPE, teMs, "te_a2")
            val h18 = runSingleOutput(store, manifest, "text_encoder_split_b", arrayOf(floatValue(h9, TE_HIDDEN_SHAPE), maskValue), TE_HIDDEN_SHAPE, teMs, "te_b")
            val h27 = runSingleOutput(store, manifest, "text_encoder_split_c", arrayOf(floatValue(h18, TE_HIDDEN_SHAPE), maskValue), TE_HIDDEN_SHAPE, teMs, "te_c")
            val embedsFp16 = stackFp16(h9, h18, h27)
            val embedsSha = sha256(embedsFp16)
            Log.i(TAG, "E2E_TE_DONE embedsSha=$embedsSha")
            System.gc()

            val embeds = fp16BytesToFloat32(embedsFp16, EMBEDS_NUMEL)
            val initialFile = File(filesDir, "fixtures/dit/initial_noise_seed42/noise_fp32.raw")
            requireSha(initialFile, INITIAL_LATENT_SHA)
            val latent = readFloat32(initialFile, LATENT_NUMEL)

            val txt = runSingleOutput(
                store, manifest, "prompt_embeds_to_txt_cpu_glue",
                arrayOf(floatValue(embeds, EMBEDS_SHAPE)), TXT_SHAPE, bridgeMs, "context_embedder",
            )
            val txtCos = compare(txt, readFloat32(File(filesDir, "fixtures/dit_bridge/context_embedder/expected_txt_fp32.raw"), TXT_NUMEL)).first
            System.gc()
            val liveMods = runConditioningPack(store, manifest, bridgeMs)
            System.gc()

            runDiffusionLoop(store, manifest, txt, latent, liveMods, steps)

            val actualSha = sha256(floatBytes(latent))
            val metrics = compare(latent, expectedFinalLatent())
            Log.i(TAG, "E2E_VAE_START")
            val decode = decodeLatent(store, manifest, latent)
            val expectedPng = BitmapFactory.decodeFile(
                File(filesDir, "fixtures/dit/final_latent_seed42_npu_txt/expected_decode.png").absolutePath
            ) ?: error("Could not decode expected_decode.png reference")
            val expectedPixels = IntArray(512 * 512)
            expectedPng.getPixels(expectedPixels, 0, 512, 0, 0, 512, 512)
            expectedPng.recycle()
            val pixel = pixelMetrics(decode.pixels, expectedPixels)
            val png = File(filesDir, "outputs/e2e_prompt_to_png_device.png")
            png.parentFile?.mkdirs()
            val bitmap = Bitmap.createBitmap(decode.pixels, 512, 512, Bitmap.Config.ARGB_8888)
            png.outputStream().use { stream -> check(bitmap.compress(Bitmap.CompressFormat.PNG, 100, stream)) }
            bitmap.recycle()

            val latentPass = metrics.first >= COSINE_TRIPWIRE
            val imagePass = pixel.psnrDb >= 20.0 && pixel.globalSsim >= 0.90
            E2EResult(
                status = if (latentPass && imagePass) "PASS" else "FAIL",
                prompt = PROMPT,
                embedsSha256 = embedsSha,
                embedsMatchFixture = embedsSha == EMBEDS_SHA,
                teMs = teMs,
                bridgeMs = bridgeMs,
                txtCosineVsFixture = txtCos,
                actualFinalLatentSha256 = actualSha,
                finalLatentCosine = metrics.first,
                finalLatentMaxAbsError = metrics.second,
                steps = steps,
                vaeInferenceMs = decode.inferenceMs,
                pixelPsnrDb = pixel.psnrDb,
                pixelGlobalSsim = pixel.globalSsim,
                outputPngPath = png.absolutePath,
                outputPngSha256 = sha256(png.readBytes()),
                totalMs = SystemClock.elapsedRealtime() - startedTotal,
            )
        }.getOrElse {
            E2EResult(status = "FAIL", teMs = teMs, bridgeMs = bridgeMs, steps = steps, error = it.stackTraceToString())
        }
        log.writeText(json.encodeToString(result) + "\n")
        Log.i(TAG, "E2E_${result.status} cosine=${result.finalLatentCosine} psnr=${result.pixelPsnrDb} totalMs=${result.totalMs} log=${log.absolutePath}")
        return log
    }

    /** Runs the 4-step Euler loop in place: `latent` holds the final latent on return. */
    private fun runDiffusionLoop(
        store: ArtifactStore,
        manifest: ArtifactManifest,
        txt: FloatArray,
        latent: FloatArray,
        mods: List<List<FloatArray>>,
        steps: MutableList<DitStepResult>,
    ) {
        for (step in DT.indices) {
            val stageMs = linkedMapOf<String, Long>()
            Log.i(TAG, "DIT_STEP_START step=$step")
            val compact = mods[step]
            val img = runSingleOutput(
                store, manifest, "latent_to_img_embedding_cpu_glue",
                arrayOf(floatValue(latent, LATENT_SHAPE)), IMG_SHAPE, stageMs, "x_embedder",
            )
            val (qImg, qTxt) = runBlocks(store, manifest, img, txt, compact, stageMs)
            val hidden = FloatArray(HIDDEN_NUMEL)
            System.arraycopy(qTxt, 0, hidden, 0, TXT_NUMEL)
            System.arraycopy(qImg, 0, hidden, TXT_NUMEL, IMG_NUMEL)
            val hiddenOut = runSingles(store, manifest, hidden, compact, stageMs)
            val imgHidden = hiddenOut.copyOfRange(TXT_NUMEL, HIDDEN_NUMEL)
            val noise = runNorm(store, manifest, imgHidden, compact, stageMs)
            for (index in latent.indices) latent[index] = latent[index] + DT[step] * noise[index]
            steps += DitStepResult(step, stageMs, sha256(floatBytes(noise)), sha256(floatBytes(latent)))
            Log.i(TAG, "DIT_STEP_END step=$step latentSha=${steps.last().latentAfterSha256}")
            System.gc()
        }
    }

    /** Runs the conditioning pack once for all 4 steps; returns 4 x 17 compact [3072] tensors. */
    private fun runConditioningPack(
        store: ArtifactStore,
        manifest: ArtifactManifest,
        bridgeMs: MutableMap<String, Long>,
    ): List<List<FloatArray>> {
        val started = SystemClock.elapsedRealtime()
        val module = Module.load(
            store.requireArtifact(manifest, "timestep_guidance_to_dit_modulation_norm_glue").absolutePath,
            Module.LOAD_MODE_MMAP,
        )
        return try {
            module.loadMethod("forward")
            SIGMA_BOUNDARIES.map { sigma ->
                val values = module.forward(
                    floatValue(floatArrayOf(sigma), SCALAR_SHAPE),
                    floatValue(floatArrayOf(GUIDANCE), SCALAR_SHAPE),
                )
                check(values.size == MOD_NAMES.size && values.all(EValue::isTensor)) {
                    "conditioning pack returned ${values.size} values"
                }
                values.map { value ->
                    val tensor = value.toTensor()
                    check(tensor.shape().contentEquals(COMPACT_SHAPE)) {
                        "conditioning pack output shape ${tensor.shape().contentToString()}"
                    }
                    tensor.getDataAsFloatArray()
                }
            }
        } finally {
            module.destroy()
            bridgeMs["conditioning_pack"] = SystemClock.elapsedRealtime() - started
        }
    }

    private fun decodeLatent(store: ArtifactStore, manifest: ArtifactManifest, latent: FloatArray): VaeDecode {
        val half = ShortArray(latent.size)
        for (index in latent.indices) half[index] = Half.toHalf(latent[index])
        val module = Module.load(
            store.requireArtifact(manifest, "vae_decoder_cpu_xnnpack").absolutePath,
            Module.LOAD_MODE_MMAP,
        )
        val imageHalf: ShortArray
        val inferenceMs: Long
        try {
            module.loadMethod("forward")
            val started = SystemClock.elapsedRealtime()
            val values = module.forward(EValue.from(Tensor.fromBlob(half, LATENT_SHAPE)))
            inferenceMs = SystemClock.elapsedRealtime() - started
            check(values.size == 1 && values[0].isTensor)
            val tensor = values[0].toTensor()
            check(tensor.shape().contentEquals(IMAGE_SHAPE)) {
                "VAE output shape ${tensor.shape().contentToString()}"
            }
            imageHalf = tensor.getDataAsShortArray()
        } finally {
            module.destroy()
        }
        val plane = 512 * 512
        check(imageHalf.size == plane * 3)
        fun channel(index: Int): Int {
            val value = Half.toFloat(imageHalf[index]).coerceIn(-1f, 1f)
            return round((value + 1f) * 127.5f).toInt().coerceIn(0, 255)
        }
        val pixels = IntArray(plane) { index ->
            val red = channel(index)
            val green = channel(plane + index)
            val blue = channel(2 * plane + index)
            (0xff shl 24) or (red shl 16) or (green shl 8) or blue
        }
        return VaeDecode(pixels, inferenceMs)
    }

    private data class VaeDecode(val pixels: IntArray, val inferenceMs: Long)

    private data class PixelMetrics(val maxAbsError: Int, val psnrDb: Double, val globalSsim: Double)

    private fun pixelMetrics(actual: IntArray, expected: IntArray): PixelMetrics {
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
                maxAbs = maxOf(maxAbs, abs(error).toInt())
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
        return PixelMetrics(maxAbs, psnr, ssim)
    }

    private fun expectedFinalLatent(): FloatArray {
        val expectedFile = File(filesDir, "fixtures/dit/final_latent_seed42_npu_txt/final_latent_fp32.raw")
        requireSha(expectedFile, FINAL_LATENT_SHA)
        return readFloat32(expectedFile, LATENT_NUMEL)
    }

    private fun runBlocks(
        store: ArtifactStore,
        manifest: ArtifactManifest,
        img: FloatArray,
        txt: FloatArray,
        compact: List<FloatArray>,
        stageMs: MutableMap<String, Long>,
    ): Pair<FloatArray, FloatArray> {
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
        compact: List<FloatArray>,
        stageMs: MutableMap<String, Long>,
    ): FloatArray {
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
        compact: List<FloatArray>,
        stageMs: MutableMap<String, Long>,
    ): FloatArray {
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

    /** TE hidden-layer stack -> prompt_embeds fp16 LE bytes, same layout as the CLI cache. */
    private fun stackFp16(h9: FloatArray, h18: FloatArray, h27: FloatArray): ByteArray {
        check(h9.size == TXT_TOKENS * TE_HIDDEN_DIM && h18.size == h9.size && h27.size == h9.size)
        val shorts = ShortArray(TXT_TOKENS * TE_HIDDEN_DIM * 3)
        var destination = 0
        for (token in 0 until TXT_TOKENS) {
            val source = token * TE_HIDDEN_DIM
            for (layer in arrayOf(h9, h18, h27)) {
                for (index in 0 until TE_HIDDEN_DIM) shorts[destination++] = Half.toHalf(layer[source + index])
            }
        }
        return ByteBuffer.allocate(shorts.size * Short.SIZE_BYTES).order(ByteOrder.LITTLE_ENDIAN)
            .also { it.asShortBuffer().put(shorts) }.array()
    }

    private fun fp16BytesToFloat32(bytes: ByteArray, count: Int): FloatArray {
        check(bytes.size == count * Short.SIZE_BYTES)
        val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
        return FloatArray(count) { Half.toFloat(buffer.get(it)) }
    }

    private fun readFloat16AsFloat32(file: File, count: Int): FloatArray {
        val bytes = file.readBytes()
        check(bytes.size == count * Short.SIZE_BYTES) { "Unexpected fixture size: ${file.absolutePath}" }
        val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
        return FloatArray(count) { Half.toFloat(buffer.get(it)) }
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
        const val EMBED_DIM = 7680
        const val TE_HIDDEN_DIM = 2560
        const val PROMPT = "a serene mountain lake at sunset, golden light reflecting on calm water, photorealistic"
        const val IMG_NUMEL = IMG_TOKENS * INNER_DIM
        const val TXT_NUMEL = TXT_TOKENS * INNER_DIM
        const val HIDDEN_NUMEL = HIDDEN_TOKENS * INNER_DIM
        const val LATENT_NUMEL = IMG_TOKENS * LATENT_CHANNELS
        const val EMBEDS_NUMEL = TXT_TOKENS * EMBED_DIM
        const val GUIDANCE = 1.0f
        val IMG_SHAPE = longArrayOf(1, IMG_TOKENS.toLong(), INNER_DIM.toLong())
        val TXT_SHAPE = longArrayOf(1, TXT_TOKENS.toLong(), INNER_DIM.toLong())
        val HIDDEN_SHAPE = longArrayOf(1, HIDDEN_TOKENS.toLong(), INNER_DIM.toLong())
        val LATENT_SHAPE = longArrayOf(1, IMG_TOKENS.toLong(), LATENT_CHANNELS.toLong())
        val EMBEDS_SHAPE = longArrayOf(1, TXT_TOKENS.toLong(), EMBED_DIM.toLong())
        val IMAGE_SHAPE = longArrayOf(1, 3, 512, 512)
        val SCALAR_SHAPE = longArrayOf(1)
        val IDS_SHAPE = longArrayOf(1, TXT_TOKENS.toLong())
        val MASK_SHAPE = longArrayOf(1, 1, TXT_TOKENS.toLong(), TXT_TOKENS.toLong())
        val TE_HIDDEN_SHAPE = longArrayOf(1, TXT_TOKENS.toLong(), TE_HIDDEN_DIM.toLong())
        val COMPACT_SHAPE = longArrayOf(1, INNER_DIM.toLong())
        val SIGMA_BOUNDARIES = floatArrayOf(1.0f, 0.9580853716261812f, 0.8839818316966368f, 0.7174965586902242f)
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
        const val EMBEDS_SHA = "f3ec3ace4a72b4305d1d427451024c648a4437722df105911f1a117948bb995a"
    }
}

const val COSINE_TRIPWIRE = 0.99
private const val FINAL_LATENT_SHA = "9668d0f0b5848f6e93f3bb36912e35e4831384203ac348c10c8f07965b4ca7f5"
