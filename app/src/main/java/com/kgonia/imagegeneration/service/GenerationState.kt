package com.kgonia.imagegeneration.service

data class GenerationState(
    val phase: Phase = Phase.CHECKING_ARTIFACTS,
    val message: String = "Waiting to verify producer artifacts",
    val logPath: String? = null,
) {
    enum class Phase { CHECKING_ARTIFACTS, ARTIFACTS_MISSING, READY, RUNNING, COMPLETE, ERROR }
    val busy get() = phase == Phase.CHECKING_ARTIFACTS || phase == Phase.RUNNING
}
