package com.example.engine

import kotlin.math.PI
import kotlin.math.cos

/**
 * How chat turns are formatted before being fed to the Transformer.
 */
enum class PromptFormatMode(val label: String) {
    CHAT_QA("Chat Q&A"),
    RAW_COMPLETION("Raw Text")
}

/**
 * Learning rate schedule applied across training steps.
 */
enum class LrScheduleMode(val label: String) {
    CONSTANT("Constant"),
    COSINE("Cosine Decay")
}

/**
 * Computes learning rate with optional linear warmup + cosine annealing decay.
 */
fun computeScheduledLr(
    step: Int,
    totalSteps: Int,
    peakLr: Float,
    mode: LrScheduleMode,
    minLrFactor: Float = 0.1f,
    warmupFraction: Float = 0.08f
): Float {
    if (mode == LrScheduleMode.CONSTANT || totalSteps <= 1) return peakLr
    val s = step.coerceIn(0, totalSteps).toFloat()
    val total = totalSteps.toFloat()
    val warmupSteps = (total * warmupFraction).coerceAtLeast(1f)
    val minLr = peakLr * minLrFactor
    return if (s < warmupSteps) {
        minLr + (peakLr - minLr) * (s / warmupSteps)
    } else {
        val progress = ((s - warmupSteps) / (total - warmupSteps).coerceAtLeast(1f)).coerceIn(0f, 1f)
        minLr + 0.5f * (peakLr - minLr) * (1f + cos(PI * progress).toFloat())
    }
}

/**
 * Candidate next token probability entry for the Top-5 inspector.
 */
data class TokenProbability(
    val id: Int,
    val display: String,
    val probability: Float
)

/**
 * Nearest neighbor token ranked by cosine similarity inside tokEmb.
 */
data class SimilarToken(
    val id: Int,
    val display: String,
    val similarity: Float
)

/**
 * Complete forward interpretability snapshot for an inspection prompt.
 */
data class AttentionInspection(
    val tokens: List<TokenSpan>,
    val numLayers: Int,
    val numHeads: Int,
    /**
     * Indexed as [layer][head][queryPos * seqLen + keyPos].
     */
    val attentionMatrices: List<List<FloatArray>>,
    val topNextTokens: List<TokenProbability>,
    val entropy: Float
)

/**
 * Incremental Key-Value cache enabling O(T) per-token autoregressive decoding.
 */
class TransformerKvCache(
    val numLayers: Int,
    val maxSeqLen: Int,
    val embedDim: Int
) {
    val keys: Array<FloatArray> = Array(numLayers) { FloatArray(maxSeqLen * embedDim) }
    val values: Array<FloatArray> = Array(numLayers) { FloatArray(maxSeqLen * embedDim) }
    var length: Int = 0

    fun reset() {
        length = 0
    }
}
