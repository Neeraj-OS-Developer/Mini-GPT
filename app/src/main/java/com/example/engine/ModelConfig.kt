package com.example.engine

/**
 * Mobile-friendly Decoder-Only Transformer size presets.
 */
enum class ModelPreset(
    val displayName: String,
    val embedDim: Int,
    val numHeads: Int,
    val numLayers: Int,
    val seqLen: Int,
    val hiddenDim: Int
) {
    TINY("Tiny", embedDim = 32, numHeads = 2, numLayers = 2, seqLen = 48, hiddenDim = 64),
    SMALL("Small", embedDim = 48, numHeads = 4, numLayers = 2, seqLen = 64, hiddenDim = 96),
    MEDIUM("Medium", embedDim = 64, numHeads = 4, numLayers = 3, seqLen = 80, hiddenDim = 128);

    fun toConfig(vocabSize: Int, tokenMode: TokenMode, name: String = "PureAI-$displayName"): ModelConfig {
        return ModelConfig(
            name = name,
            embedDim = embedDim,
            numHeads = numHeads,
            numLayers = numLayers,
            seqLen = seqLen,
            hiddenDim = hiddenDim,
            vocabSize = vocabSize,
            tokenMode = tokenMode
        )
    }

    companion object {
        fun fromConfig(config: ModelConfig): ModelPreset {
            return entries.firstOrNull {
                it.embedDim == config.embedDim &&
                    it.numLayers == config.numLayers &&
                    it.numHeads == config.numHeads
            } ?: TINY
        }
    }
}

/**
 * Immutable hyperparameter specification for a PureAI Transformer model.
 */
data class ModelConfig(
    val name: String = "PureAI-Tiny",
    val embedDim: Int = 32,
    val numHeads: Int = 2,
    val numLayers: Int = 2,
    val seqLen: Int = 48,
    val hiddenDim: Int = 64,
    val vocabSize: Int = 80,
    val tokenMode: TokenMode = TokenMode.CHAR
) {
    init {
        require(embedDim % numHeads == 0) { "embedDim ($embedDim) must be divisible by numHeads ($numHeads)" }
        require(numLayers >= 1) { "numLayers must be >= 1" }
        require(seqLen >= 4) { "seqLen must be >= 4" }
        require(vocabSize >= 4) { "vocabSize must be >= 4" }
    }

    val headDim: Int get() = embedDim / numHeads

    /**
     * Exact count of learnable float parameters across embeddings, layers, norms, and lmHead.
     */
    val parameterCount: Int
        get() {
            val tokEmb = vocabSize * embedDim
            val posEmb = seqLen * embedDim
            val perLayer = embedDim + // rms1
                4 * (embedDim * embedDim) + // wq, wk, wv, wo
                embedDim + // rms2
                (embedDim * hiddenDim) + hiddenDim + // w1, b1
                (hiddenDim * embedDim) + embedDim // w2, b2
            val finalRms = embedDim
            val lmHead = embedDim * vocabSize
            return tokEmb + posEmb + (numLayers * perLayer) + finalRms + lmHead
        }

    /**
     * Estimated RAM for weights + grads + AdamW m/v moments (4 float arrays * 4 bytes/float).
     */
    val estimatedRamMb: Float
        get() = (parameterCount.toFloat() * 16f) / (1024f * 1024f)

    /**
     * Compact serialized float weight size in KB (weights only).
     */
    val weightsSizeKb: Float
        get() = (parameterCount.toFloat() * 4f) / 1024f
}
