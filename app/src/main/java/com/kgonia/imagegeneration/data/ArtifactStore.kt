package com.kgonia.imagegeneration.data

import android.content.Context
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.util.concurrent.ConcurrentHashMap
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json

class ArtifactStore(context: Context) {
    private val root = File(context.filesDir, "models")
    private val manifestFile = File(root, "manifest.json")
    private val json = Json { ignoreUnknownKeys = true }
    private val verified = ConcurrentHashMap<String, Pair<Long, Long>>()

    suspend fun installManifest(url: String): ArtifactManifest = withContext(Dispatchers.IO) {
        require(url.startsWith("https://")) { "The release manifest URL must use HTTPS" }
        root.mkdirs()
        download(URL(url), File(root, "manifest.json.part"))
        val staged = File(root, "manifest.json.part")
        val parsed = parse(staged.readText())
        validate(parsed)
        manifestFile.delete()
        staged.renameTo(manifestFile).also { check(it) { "Could not commit manifest" } }
        parsed
    }

    fun loadManifest(): ArtifactManifest {
        check(manifestFile.isFile) { "Model manifest is not installed" }
        return parse(manifestFile.readText()).also(::validate)
    }

    suspend fun ensureArtifacts(
        manifest: ArtifactManifest,
        progress: (completed: Long, total: Long, name: String) -> Unit,
    ) = withContext(Dispatchers.IO) {
        val downloadable = manifest.artifacts.filter { it.url != null }
        check(downloadable.size == manifest.artifacts.size) {
            "Manifest ${manifest.schema} has no Phase 3 download URLs; install artifacts with adb/run-as"
        }
        val total = downloadable.sumOf { it.bytes }
        var completed = manifest.artifacts.filter { verifiedFile(it) != null }.sumOf { it.bytes }
        downloadable.forEach { artifact ->
            if (verifiedFile(artifact) != null) return@forEach
            val destination = safeFile(artifact.path)
            destination.parentFile?.mkdirs()
            val staged = File(destination.path + ".part")
            download(URL(checkNotNull(artifact.url)), staged) { current ->
                progress(completed + current, total, artifact.name)
            }
            check(staged.length() == artifact.bytes) { "Size mismatch for ${artifact.name}" }
            check(sha256(staged).equals(artifact.sha256, ignoreCase = true)) {
                "SHA-256 mismatch for ${artifact.name}"
            }
            if (destination.exists()) destination.delete()
            check(staged.renameTo(destination)) { "Could not commit ${artifact.name}" }
            completed += artifact.bytes
            progress(completed, total, artifact.name)
        }
    }

    fun requireArtifact(manifest: ArtifactManifest, nameOrRole: String): File {
        val artifact = manifest.artifact(nameOrRole)
        return verifiedFile(artifact) ?: error("Artifact '$nameOrRole' is missing or has the wrong size/SHA-256")
    }

    fun verifyAll(manifest: ArtifactManifest): List<String> = manifest.artifacts.mapNotNull {
        if (verifiedFile(it) == null) it.role else null
    }

    private fun verifiedFile(artifact: ModelArtifact): File? {
        val file = safeFile(artifact.path)
        if (!file.isFile || file.length() != artifact.bytes) return null
        val stamp = file.length() to file.lastModified()
        if (verified[artifact.name] == stamp) return file
        if (!sha256(file).equals(artifact.sha256, true)) return null
        verified[artifact.name] = stamp
        return file
    }

    private fun safeFile(relative: String): File {
        require(relative.isNotBlank() && !File(relative).isAbsolute) { "Artifact path must be relative" }
        val file = File(root, relative).canonicalFile
        require(file.toPath().startsWith(root.canonicalFile.toPath())) { "Artifact escapes model directory" }
        return file
    }

    private fun parse(value: String) = json.decodeFromString<ArtifactManifest>(value)

    private fun validate(manifest: ArtifactManifest) {
        require(manifest.schema in setOf("bonsai_app_artifact_manifest.v1", "bonsai_app_artifact_manifest.v2")) {
            "Unsupported producer manifest schema ${manifest.schema}"
        }
        require(manifest.qnnVersion == "2.37.1.250807") { "Unexpected QNN version ${manifest.qnnVersion}" }
        require(manifest.artifacts.map { it.name }.distinct().size == manifest.artifacts.size)
        require(manifest.artifacts.map { it.role }.distinct().size == manifest.artifacts.size)
        manifest.artifacts.forEach {
            require(it.bytes > 0)
            require(it.sha256.matches(Regex("[0-9a-fA-F]{64}")))
            require(it.status == "accepted") { "Artifact ${it.name} is not accepted" }
            it.url?.let { url -> require(url.startsWith("https://")) }
            safeFile(it.path)
        }
    }

    private suspend fun download(url: URL, destination: File, progress: (Long) -> Unit = {}) {
        val connection = (url.openConnection() as HttpURLConnection).apply {
            connectTimeout = 20_000
            readTimeout = 60_000
            instanceFollowRedirects = true
        }
        try {
            check(connection.responseCode in 200..299) { "HTTP ${connection.responseCode} for $url" }
            check(connection.url.protocol == "https") { "Refusing insecure redirect to ${connection.url}" }
            destination.outputStream().buffered().use { output ->
                connection.inputStream.buffered().use { input ->
                    val buffer = ByteArray(DEFAULT_BUFFER_SIZE)
                    var count = 0L
                    while (true) {
                        currentCoroutineContext().ensureActive()
                        val read = input.read(buffer)
                        if (read < 0) break
                        output.write(buffer, 0, read)
                        count += read
                        progress(count)
                    }
                }
            }
        } finally {
            connection.disconnect()
        }
    }

    private fun sha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().buffered().use { input ->
            val buffer = ByteArray(DEFAULT_BUFFER_SIZE)
            while (true) {
                val read = input.read(buffer)
                if (read < 0) break
                digest.update(buffer, 0, read)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }
}
