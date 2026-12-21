package com.example.engine

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * Summary statistics and histogram bins for weight matrix visualization.
 */
data class WeightStats(
    val tensorName: String,
    val count: Int,
    val rows: Int,
    val cols: Int,
    val minVal: Float,
    val maxVal: Float,
    val mean: Float,
    val stdDev: Float,
    val bins: List<Int>
)

/**
 * Single learnable parameter matrix/vector holding raw weights, gradients,
 * and AdamW first/second moment estimates.
 */
class ParameterTensor(
    val name: String,
    val rows: Int,
    val cols: Int,
    val data: FloatArray = FloatArray(rows * cols),
    val grad: FloatArray = FloatArray(rows * cols),
    val m: FloatArray = FloatArray(rows * cols),
    val v: FloatArray = FloatArray(rows * cols)
) {
    val size: Int get() = data.size

    fun zeroGrad() {
        grad.fill(0f)
    }

    fun resetMoments() {
        m.fill(0f)
        v.fill(0f)
    }

    fun computeStats(numBins: Int = 16): WeightStats {
        if (data.isEmpty()) {
            return WeightStats(name, 0, rows, cols, 0f, 0f, 0f, 0f, List(numBins) { 0 })
        }
        var minV = Float.POSITIVE_INFINITY
        var maxV = Float.NEGATIVE_INFINITY
        var sum = 0.0
        for (x in data) {
            if (x < minV) minV = x
            if (x > maxV) maxV = x
            sum += x
        }
        val mean = (sum / data.size).toFloat()
        var varSum = 0.0
        for (x in data) {
            val d = x - mean
            varSum += d * d
        }
        val std = sqrt(varSum / data.size).toFloat()
        val bins = IntArray(numBins)
        val range = max(maxV - minV, 1e-6f)
        for (x in data) {
            val norm = ((x - minV) / range).coerceIn(0f, 0.9999f)
            val idx = (norm * numBins).toInt()
            bins[idx]++
        }
        return WeightStats(
            tensorName = name,
            count = data.size,
            rows = rows,
            cols = cols,
            minVal = minV,
            maxVal = maxV,
            mean = mean,
            stdDev = std,
            bins = bins.toList()
        )
    }
}

/**
 * Learnable parameters for a single Pre-Norm Decoder-Only Transformer block.
 */
class LayerWeights(
    val layerIndex: Int,
    embedDim: Int,
    hiddenDim: Int
) {
    val rms1 = ParameterTensor("L$layerIndex.rms1", 1, embedDim)
    val wq = ParameterTensor("L$layerIndex.Wq", embedDim, embedDim)
    val wk = ParameterTensor("L$layerIndex.Wk", embedDim, embedDim)
    val wv = ParameterTensor("L$layerIndex.Wv", embedDim, embedDim)
    val wo = ParameterTensor("L$layerIndex.Wo", embedDim, embedDim)

    val rms2 = ParameterTensor("L$layerIndex.rms2", 1, embedDim)
    val w1 = ParameterTensor("L$layerIndex.W1", embedDim, hiddenDim)
    val b1 = ParameterTensor("L$layerIndex.b1", 1, hiddenDim)
    val w2 = ParameterTensor("L$layerIndex.W2", hiddenDim, embedDim)
    val b2 = ParameterTensor("L$layerIndex.b2", 1, embedDim)

    val allTensors: List<ParameterTensor> = listOf(
        rms1, wq, wk, wv, wo, rms2, w1, b1, w2, b2
    )
}

/**
 * Complete parameter container for PureAI with Xavier/Normal initialization,
 * vocabulary expansion (preserving learned rows), gradient clipping, and AdamW.
 */
class TransformerWeights(
    var config: ModelConfig
) {
    var tokEmb = ParameterTensor("tokEmb", config.vocabSize, config.embedDim)
    var posEmb = ParameterTensor("posEmb", config.seqLen, config.embedDim)
    var layers: List<LayerWeights> = List(config.numLayers) {
        LayerWeights(it, config.embedDim, config.hiddenDim)
    }
    var finalRms = ParameterTensor("finalRms", 1, config.embedDim)
    var lmHead = ParameterTensor("lmHead", config.embedDim, config.vocabSize)

    var adamStep: Int = 0

    fun allTensors(): List<ParameterTensor> {
        val list = ArrayList<ParameterTensor>(3 + layers.size * 10)
        list.add(tokEmb)
        list.add(posEmb)
        for (layer in layers) {
            list.addAll(layer.allTensors)
        }
        list.add(finalRms)
        list.add(lmHead)
        return list
    }

    fun initializeRandom(seed: Long = System.nanoTime()) {
        val rng = Random(seed)
        adamStep = 0

        fun fillNormal(tensor: ParameterTensor, std: Float) {
            for (i in tensor.data.indices) {
                // Box-Muller transform for Gaussian init
                val u1 = max(rng.nextDouble(), 1e-7)
                val u2 = rng.nextDouble()
                val z = sqrt(-2.0 * kotlin.math.ln(u1)) * kotlin.math.cos(2.0 * Math.PI * u2)
                tensor.data[i] = (z * std).toFloat()
            }
            tensor.zeroGrad()
            tensor.resetMoments()
        }

        val embStd = 0.04f
        fillNormal(tokEmb, embStd)
        fillNormal(posEmb, embStd)

        val residualScale = 1f / sqrt(2f * config.numLayers)
        for (layer in layers) {
            layer.rms1.data.fill(1f)
            layer.rms1.zeroGrad(); layer.rms1.resetMoments()

            val qkvStd = sqrt(1f / config.embedDim)
            fillNormal(layer.wq, qkvStd)
            fillNormal(layer.wk, qkvStd)
            fillNormal(layer.wv, qkvStd)
            fillNormal(layer.wo, qkvStd * residualScale)

            layer.rms2.data.fill(1f)
            layer.rms2.zeroGrad(); layer.rms2.resetMoments()

            val w1Std = sqrt(2f / (config.embedDim + config.hiddenDim))
            val w2Std = sqrt(2f / (config.hiddenDim + config.embedDim)) * residualScale
            fillNormal(layer.w1, w1Std)
            layer.b1.data.fill(0f); layer.b1.zeroGrad(); layer.b1.resetMoments()
            fillNormal(layer.w2, w2Std)
            layer.b2.data.fill(0f); layer.b2.zeroGrad(); layer.b2.resetMoments()
        }

        finalRms.data.fill(1f)
        finalRms.zeroGrad(); finalRms.resetMoments()
        fillNormal(lmHead, sqrt(1f / config.embedDim))
    }

    /**
     * Expands tokEmb and lmHead smoothly when new tokens are added to the vocabulary
     * while preserving all previously learned weights and AdamW moments.
     */
    fun resizeVocab(newVocabSize: Int, seed: Long = System.nanoTime()) {
        if (newVocabSize == config.vocabSize) return
        val oldV = config.vocabSize
        val d = config.embedDim
        val rng = Random(seed)

        fun randVal(std: Float): Float {
            val u1 = max(rng.nextDouble(), 1e-7)
            val u2 = rng.nextDouble()
            return (sqrt(-2.0 * kotlin.math.ln(u1)) * kotlin.math.cos(2.0 * Math.PI * u2) * std).toFloat()
        }

        val newTok = ParameterTensor("tokEmb", newVocabSize, d)
        val copyRows = min(oldV, newVocabSize)
        System.arraycopy(tokEmb.data, 0, newTok.data, 0, copyRows * d)
        System.arraycopy(tokEmb.m, 0, newTok.m, 0, copyRows * d)
        System.arraycopy(tokEmb.v, 0, newTok.v, 0, copyRows * d)
        for (r in copyRows until newVocabSize) {
            val off = r * d
            for (c in 0 until d) newTok.data[off + c] = randVal(0.04f)
        }
        tokEmb = newTok

        val newHead = ParameterTensor("lmHead", d, newVocabSize)
        val copyCols = min(oldV, newVocabSize)
        val headStd = sqrt(1f / d)
        for (r in 0 until d) {
            val oldOff = r * oldV
            val newOff = r * newVocabSize
            System.arraycopy(lmHead.data, oldOff, newHead.data, newOff, copyCols)
            System.arraycopy(lmHead.m, oldOff, newHead.m, newOff, copyCols)
            System.arraycopy(lmHead.v, oldOff, newHead.v, newOff, copyCols)
            for (c in copyCols until newVocabSize) {
                newHead.data[newOff + c] = randVal(headStd)
            }
        }
        lmHead = newHead

        config = config.copy(vocabSize = newVocabSize)
    }

    fun zeroGrads() {
        for (t in allTensors()) t.zeroGrad()
    }

    /**
     * Global L2 gradient clipping for training stability.
     */
    fun clipGradients(maxNorm: Float = 1.0f): Float {
        var sqSum = 0.0
        val tensors = allTensors()
        for (t in tensors) {
            val g = t.grad
            for (i in g.indices) {
                val v = g[i]
                if (!v.isFinite()) {
                    g[i] = 0f
                } else {
                    sqSum += (v * v).toDouble()
                }
            }
        }
        val norm = sqrt(sqSum).toFloat()
        if (norm > maxNorm && norm > 1e-8f) {
            val scale = maxNorm / norm
            for (t in tensors) {
                val g = t.grad
                for (i in g.indices) g[i] *= scale
            }
        }
        return norm
    }

    /**
     * AdamW optimizer update across all parameter tensors.
     */
    fun stepAdamW(
        learningRate: Float,
        beta1: Float = 0.9f,
        beta2: Float = 0.999f,
        eps: Float = 1e-8f,
        weightDecay: Float = 0.01f
    ) {
        adamStep++
        val bc1 = 1.0f - beta1.pow(adamStep)
        val bc2 = 1.0f - beta2.pow(adamStep)
        val oneMinusB1 = 1f - beta1
        val oneMinusB2 = 1f - beta2
        val tensors = allTensors()

        for (t in tensors) {
            val applyDecay = t.rows > 1 && !t.name.startsWith("rms") && t.name != "finalRms"
            val wdFactor = if (applyDecay) (1f - learningRate * weightDecay) else 1f
            val data = t.data
            val grad = t.grad
            val m = t.m
            val v = t.v
            for (i in data.indices) {
                val g = grad[i]
                val mi = beta1 * m[i] + oneMinusB1 * g
                val vi = beta2 * v[i] + oneMinusB2 * g * g
                m[i] = mi
                v[i] = vi
                val mHat = mi / bc1
                val vHat = vi / bc2
                val updated = data[i] * wdFactor - learningRate * mHat / (sqrt(vHat) + eps)
                if (updated.isFinite()) {
                    data[i] = updated
                }
            }
        }
    }

    fun getTensorByName(name: String): ParameterTensor? =
        allTensors().firstOrNull { it.name == name }

    fun getGlobalNormSummary(): Float {
        var sumAbs = 0.0
        var count = 0
        for (t in allTensors()) {
            for (x in t.data) {
                sumAbs += abs(x)
            }
            count += t.size
        }
        return if (count > 0) (sumAbs / count).toFloat() else 0f
    }
}
