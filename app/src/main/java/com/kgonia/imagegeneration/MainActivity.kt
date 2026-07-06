package com.kgonia.imagegeneration

import android.Manifest
import android.content.Intent
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import com.kgonia.imagegeneration.service.GenerationService
import com.kgonia.imagegeneration.service.GenerationState
import com.kgonia.imagegeneration.ui.theme.ImageGenerationTheme

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        dispatchSmoke(intent)
        setContent { ImageGenerationTheme { Scaffold(Modifier.fillMaxSize()) { SmokeScreen(Modifier.padding(it)) } } }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        dispatchSmoke(intent)
    }

    private fun dispatchSmoke(intent: Intent?) {
        val requestedSmoke = intent?.getStringExtra(EXTRA_SMOKE) ?: return
        intent.removeExtra(EXTRA_SMOKE)
        when (requestedSmoke) {
            "s1" -> GenerationService.runS1Metadata(this)
            "s1_golden" -> GenerationService.runS1Golden(this)
            "s2" -> GenerationService.runS2(this)
            "tokens" -> GenerationService.runPhase2Tokens(this)
            "embeds" -> GenerationService.runPhase2Embeds(this)
            "vae" -> GenerationService.runPhase2Vae(this)
            "dit_a" -> GenerationService.runPhase2DitModeA(this)
            "dit_b" -> GenerationService.runPhase2DitModeB(this)
            "e2e" -> GenerationService.runE2E(this)
        }
    }
}

@Composable
private fun SmokeScreen(modifier: Modifier = Modifier) {
    val context = LocalContext.current
    val state by GenerationService.state.collectAsState()
    val permission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {}
    Column(modifier.fillMaxSize().padding(20.dp), verticalArrangement = Arrangement.spacedBy(14.dp)) {
        Text("Bonsai Phase 1", style = MaterialTheme.typography.headlineLarge)
        Text("ExecuTorch/QNN compatibility and reclamation diagnostics")
        Text(state.message, style = MaterialTheme.typography.bodyLarge)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(
                onClick = {
                    if (Build.VERSION.SDK_INT >= 33) permission.launch(Manifest.permission.POST_NOTIFICATIONS)
                    GenerationService.verify(context)
                },
                enabled = !state.busy,
            ) { Text("Verify SHA-256") }
            OutlinedButton(onClick = { GenerationService.cancel(context) }, enabled = state.busy) { Text("Cancel") }
        }
        Button(
            onClick = { GenerationService.runS1Metadata(context) },
            enabled = state.phase in setOf(GenerationState.Phase.READY, GenerationState.Phase.COMPLETE),
            modifier = Modifier.fillMaxWidth(),
        ) { Text("Run S1 metadata precheck") }
        Button(
            onClick = { GenerationService.runS1Golden(context) },
            enabled = state.phase in setOf(GenerationState.Phase.READY, GenerationState.Phase.COMPLETE),
            modifier = Modifier.fillMaxWidth(),
        ) { Text("Run S1 numerical golden") }
        Button(
            onClick = { GenerationService.runPhase2Tokens(context) },
            enabled = state.phase in setOf(GenerationState.Phase.READY, GenerationState.Phase.COMPLETE),
            modifier = Modifier.fillMaxWidth(),
        ) { Text("Run Phase 2 token gate") }
        Button(
            onClick = { GenerationService.runPhase2Embeds(context) },
            enabled = state.phase in setOf(GenerationState.Phase.READY, GenerationState.Phase.COMPLETE),
            modifier = Modifier.fillMaxWidth(),
        ) { Text("Run Phase 2 embedding gate") }
        Button(
            onClick = { GenerationService.runPhase2Vae(context) },
            enabled = state.phase in setOf(GenerationState.Phase.READY, GenerationState.Phase.COMPLETE),
            modifier = Modifier.fillMaxWidth(),
        ) { Text("Run Phase 2 VAE gate") }
        Button(
            onClick = { GenerationService.runPhase2DitModeA(context) },
            enabled = state.phase in setOf(GenerationState.Phase.READY, GenerationState.Phase.COMPLETE),
            modifier = Modifier.fillMaxWidth(),
        ) { Text("Run Phase 2 DiT Mode A") }
        Button(
            onClick = { GenerationService.runPhase2DitModeB(context) },
            enabled = state.phase in setOf(GenerationState.Phase.READY, GenerationState.Phase.COMPLETE),
            modifier = Modifier.fillMaxWidth(),
        ) { Text("Run Phase 2 DiT Mode B") }
        Button(
            onClick = { GenerationService.runE2E(context) },
            enabled = state.phase in setOf(GenerationState.Phase.READY, GenerationState.Phase.COMPLETE),
            modifier = Modifier.fillMaxWidth(),
        ) { Text("Generate (prompt to PNG on device)") }
        Button(
            onClick = { GenerationService.runS2(context) },
            enabled = state.phase in setOf(GenerationState.Phase.READY, GenerationState.Phase.COMPLETE),
            modifier = Modifier.fillMaxWidth(),
        ) { Text("Run S2 load/destroy cycle") }
        state.logPath?.let { Text("Log: $it", style = MaterialTheme.typography.bodySmall) }
        Text(
            "S1 is judged by fp64 cosine >= 0.999. S2 remains unclassified until app snapshots are correlated with adb dumpsys/ION evidence.",
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

private const val EXTRA_SMOKE = "smoke"
