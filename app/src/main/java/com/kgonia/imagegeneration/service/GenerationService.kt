package com.kgonia.imagegeneration.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.IBinder
import android.system.Os
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import com.kgonia.imagegeneration.MainActivity
import com.kgonia.imagegeneration.R
import com.kgonia.imagegeneration.data.ArtifactStore
import com.kgonia.imagegeneration.pipeline.DitGateRunner
import com.kgonia.imagegeneration.pipeline.Phase2GateRunner
import com.kgonia.imagegeneration.smoke.SmokeTestRunner
import java.io.File
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

class GenerationService : Service() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private var work: Job? = null
    private lateinit var store: ArtifactStore

    override fun onCreate() {
        super.onCreate()
        val dspDir = File(filesDir, "dsp").apply { mkdirs() }
        val skeleton = File(dspDir, "libQnnHtpV73Skel.so")
        if (!skeleton.isFile) {
            File(applicationInfo.nativeLibraryDir, "libQnnHtpV73Skel.so").copyTo(skeleton)
        }
        skeleton.setExecutable(true, false)
        Os.setenv("ADSP_LIBRARY_PATH", dspDir.absolutePath, true)
        store = ArtifactStore(this)
        createChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_VERIFY -> verifyArtifacts()
            ACTION_S1_METADATA -> runSmoke("S1 metadata precheck") { it.runMetadataPrecheck() }
            ACTION_S1_GOLDEN -> runSmoke("S1 numerical golden") { it.runGoldenS1() }
            ACTION_S2_SWAP -> runSmoke("S2 swap reclamation") { it.runSwapReclamation() }
            ACTION_PHASE2_TOKENS -> launchSingle("Phase 2 tokenizer golden") {
                val log = Phase2GateRunner(filesDir).runTokenizerGate()
                update(GenerationState(GenerationState.Phase.COMPLETE, "Phase 2 tokenizer golden captured", log.absolutePath))
            }
            ACTION_PHASE2_EMBEDS -> launchSingle("Phase 2 embedding golden") {
                val log = Phase2GateRunner(filesDir).runEmbeddingGate(store, store.loadManifest())
                update(GenerationState(GenerationState.Phase.COMPLETE, "Phase 2 embedding golden captured", log.absolutePath))
            }
            ACTION_PHASE2_VAE -> launchSingle("Phase 2 VAE golden") {
                val log = Phase2GateRunner(filesDir).runVaeGate(store, store.loadManifest())
                update(GenerationState(GenerationState.Phase.COMPLETE, "Phase 2 VAE golden captured", log.absolutePath))
            }
            ACTION_PHASE2_DIT_MODE_A -> launchSingle("Phase 2 DiT Mode A") {
                val log = DitGateRunner(filesDir).runModeA(store, store.loadManifest())
                update(GenerationState(GenerationState.Phase.COMPLETE, "Phase 2 DiT Mode A captured", log.absolutePath))
            }
            ACTION_PHASE2_DIT_MODE_B -> launchSingle("Phase 2 DiT Mode B") {
                val log = DitGateRunner(filesDir).runModeB(store, store.loadManifest())
                update(GenerationState(GenerationState.Phase.COMPLETE, "Phase 2 DiT Mode B captured", log.absolutePath))
            }
            ACTION_E2E -> launchSingle("Prompt to PNG on device") {
                val log = DitGateRunner(filesDir).runE2E(store, store.loadManifest())
                update(GenerationState(GenerationState.Phase.COMPLETE, "Prompt-to-PNG captured", log.absolutePath))
            }
            ACTION_CANCEL -> cancelWork()
        }
        return START_NOT_STICKY
    }

    override fun onBind(intent: Intent?): IBinder? = null
    override fun onDestroy() { scope.cancel(); super.onDestroy() }

    private fun verifyArtifacts() = launchSingle("Verifying artifact SHA-256") {
        update(GenerationState(GenerationState.Phase.CHECKING_ARTIFACTS, "Hashing all accepted artifacts"))
        val manifest = store.loadManifest()
        val invalid = store.verifyAll(manifest)
        check(invalid.isEmpty()) { "Missing/corrupt artifacts: ${invalid.joinToString()}" }
        update(
            GenerationState(
                GenerationState.Phase.READY,
                "PASS: ${manifest.artifacts.size} artifacts verified; QNN ${manifest.qnnVersion}",
            )
        )
    }

    private fun runSmoke(title: String, block: suspend (SmokeTestRunner) -> File) = launchSingle(title) {
        val manifest = store.loadManifest()
        val runner = SmokeTestRunner(store, manifest, File(filesDir, "logs"))
        val log = block(runner)
        update(GenerationState(GenerationState.Phase.COMPLETE, "$title captured", log.absolutePath))
    }

    private fun launchSingle(title: String, block: suspend () -> Unit) {
        if (work?.isActive == true) return
        val type = if (android.os.Build.VERSION.SDK_INT >= 34) ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE else 0
        ServiceCompat.startForeground(this, NOTIFICATION_ID, notification(title), type)
        work = scope.launch {
            try {
                update(GenerationState(GenerationState.Phase.RUNNING, title))
                block()
            } catch (_: CancellationException) {
                update(GenerationState(GenerationState.Phase.READY, "Cancelled"))
            } catch (error: Throwable) {
                update(GenerationState(GenerationState.Phase.ERROR, error.message ?: error.javaClass.simpleName))
            } finally {
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf()
            }
        }
    }

    private fun cancelWork() { work?.cancel(); if (work?.isActive != true) stopSelf() }
    private fun update(value: GenerationState) { _state.value = value }

    private fun notification(title: String): Notification {
        val open = PendingIntent.getActivity(this, 0, Intent(this, MainActivity::class.java), PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE)
        val cancel = PendingIntent.getService(this, 1, Intent(this, GenerationService::class.java).setAction(ACTION_CANCEL), PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE)
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_launcher_foreground)
            .setContentTitle(getString(R.string.app_name)).setContentText(title)
            .setContentIntent(open).setOngoing(true).setProgress(0, 0, true)
            .addAction(0, "Cancel", cancel).build()
    }

    private fun createChannel() {
        getSystemService(NotificationManager::class.java).createNotificationChannel(
            NotificationChannel(CHANNEL_ID, getString(R.string.generation_channel_name), NotificationManager.IMPORTANCE_LOW)
                .apply { description = getString(R.string.generation_channel_description) }
        )
    }

    companion object {
        private const val CHANNEL_ID = "bonsai-smoke"
        private const val NOTIFICATION_ID = 41
        private const val ACTION_VERIFY = "bonsai.VERIFY"
        private const val ACTION_S1_METADATA = "bonsai.S1_METADATA"
        private const val ACTION_S1_GOLDEN = "bonsai.S1_GOLDEN"
        private const val ACTION_S2_SWAP = "bonsai.S2_SWAP"
        private const val ACTION_PHASE2_TOKENS = "bonsai.PHASE2_TOKENS"
        private const val ACTION_PHASE2_EMBEDS = "bonsai.PHASE2_EMBEDS"
        private const val ACTION_PHASE2_VAE = "bonsai.PHASE2_VAE"
        private const val ACTION_PHASE2_DIT_MODE_A = "bonsai.PHASE2_DIT_MODE_A"
        private const val ACTION_PHASE2_DIT_MODE_B = "bonsai.PHASE2_DIT_MODE_B"
        private const val ACTION_E2E = "bonsai.E2E_PROMPT_PNG"
        private const val ACTION_CANCEL = "bonsai.CANCEL"
        private val _state = MutableStateFlow(GenerationState())
        val state = _state.asStateFlow()

        fun verify(context: Context) = start(context, ACTION_VERIFY)
        fun runS1Metadata(context: Context) = start(context, ACTION_S1_METADATA)
        fun runS1Golden(context: Context) = start(context, ACTION_S1_GOLDEN)
        fun runS2(context: Context) = start(context, ACTION_S2_SWAP)
        fun runPhase2Tokens(context: Context) = start(context, ACTION_PHASE2_TOKENS)
        fun runPhase2Embeds(context: Context) = start(context, ACTION_PHASE2_EMBEDS)
        fun runPhase2Vae(context: Context) = start(context, ACTION_PHASE2_VAE)
        fun runPhase2DitModeA(context: Context) = start(context, ACTION_PHASE2_DIT_MODE_A)
        fun runPhase2DitModeB(context: Context) = start(context, ACTION_PHASE2_DIT_MODE_B)
        fun runE2E(context: Context) = start(context, ACTION_E2E)
        fun cancel(context: Context) = context.startService(Intent(context, GenerationService::class.java).setAction(ACTION_CANCEL))
        private fun start(context: Context, action: String) =
            context.startForegroundService(Intent(context, GenerationService::class.java).setAction(action))
    }
}
