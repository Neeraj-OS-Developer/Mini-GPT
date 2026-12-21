package com.example.engine

import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * Decoding hyperparameters used during inference.
 */
data class SamplingParams(
    val temperature: Float = 0.8f,
    val topK: Int = 20,
    val topP: Float = 0.92f,
    val maxNewTokens: Int = 80,
    val repetitionPenalty: Float = 1.15f
)

private class LayerCache(
    val tLen: Int,
    val d: Int,
    val h: Int,
    val nHeads: Int,
    val input: FloatArray,
    val norm1: FloatArray,
    val invRms1: FloatArray,
    val q: FloatArray,
    val k: FloatArray,
    val v: FloatArray,
    val attnProbs: FloatArray,
    val attnOut: FloatArray,
    val midResidual: FloatArray,
    val norm2: FloatArray,
    val invRms2: FloatArray,
    val ffnPreAct: FloatArray,
    val ffnAct: FloatArray,
    val ffnDropMask: FloatArray?
)

private class ForwardCache(
    val tokens: IntArray,
    val tLen: Int,
    val layerCaches: List<LayerCache>,
    val preFinalNorm: FloatArray,
    val finalNorm: FloatArray,
    val finalInvRms: FloatArray,
    val logits: FloatArray
)

/**
 * Self-contained Decoder-Only Transformer (Mini-GPT) written from scratch in pure Kotlin.
 * Supports RMSNorm, Multi-Head Causal Self-Attention, SiLU MLP, Residual connections,
 * optional inverted Dropout, exact Backpropagation, AdamW updates, incremental KV-Cache
 * decoding, Repetition Penalty, Validation Loss evaluation, and Interpretability snapshots.
 */
class TransformerEngine(
    var weights: TransformerWeights,
    var tokenizer: PureTokenizer
) {
    private val rmsEps = 1e-5f

    val config: ModelConfig
        get() = weights.config

    private fun silu(x: Float): Float {
        val sig = 1f / (1f + exp(-x.coerceIn(-20f, 20f)))
        return x * sig
    }

    private fun siluBackward(x: Float, dOut: Float): Float {
        val sig = 1f / (1f + exp(-x.coerceIn(-20f, 20f)))
        val grad = sig * (1f + x * (1f - sig))
        return dOut * grad
    }

    private fun rmsNormForward(
        x: FloatArray,
        gamma: FloatArray,
        tLen: Int,
        d: Int,
        out: FloatArray,
        invRmsOut: FloatArray
    ) {
        for (t in 0 until tLen) {
            val off = t * d
            var sq = 0f
            for (i in 0 until d) {
                val v = x[off + i]
                sq += v * v
            }
            val inv = 1f / sqrt(sq / d + rmsEps)
            invRmsOut[t] = inv
            for (i in 0 until d) {
                out[off + i] = x[off + i] * inv * gamma[i]
            }
        }
    }

    private fun rmsNormSingle(x: FloatArray, gamma: FloatArray, d: Int, out: FloatArray) {
        var sq = 0f
        for (i in 0 until d) sq += x[i] * x[i]
        val inv = 1f / sqrt(sq / d + rmsEps)
        for (i in 0 until d) out[i] = x[i] * inv * gamma[i]
    }

    private fun rmsNormBackward(
        dOut: FloatArray,
        x: FloatArray,
        gamma: FloatArray,
        dGamma: FloatArray,
        invRms: FloatArray,
        tLen: Int,
        d: Int,
        dXOut: FloatArray
    ) {
        for (t in 0 until tLen) {
            val off = t * d
            val inv = invRms[t]
            var dot = 0f
            for (i in 0 until d) {
                val g = dOut[off + i]
                val xi = x[off + i]
                dGamma[i] += g * xi * inv
                dot += g * gamma[i] * xi
            }
            val coeff = dot * inv * inv / d
            for (i in 0 until d) {
                dXOut[off + i] += inv * (dOut[off + i] * gamma[i] - x[off + i] * coeff)
            }
        }
    }

    private fun matmulForward(
        x: FloatArray,
        w: FloatArray,
        b: FloatArray?,
        tLen: Int,
        inD: Int,
        outD: Int,
        out: FloatArray
    ) {
        for (t in 0 until tLen) {
            val xOff = t * inD
            val yOff = t * outD
            if (b != null) {
                System.arraycopy(b, 0, out, yOff, outD)
            } else {
                out.fill(0f, yOff, yOff + outD)
            }
            for (i in 0 until inD) {
                val xi = x[xOff + i]
                if (xi == 0f) continue
                val wOff = i * outD
                for (j in 0 until outD) {
                    out[yOff + j] += xi * w[wOff + j]
                }
            }
        }
    }

    private fun vecMatMul(
        x: FloatArray,
        w: FloatArray,
        b: FloatArray?,
        inD: Int,
        outD: Int,
        out: FloatArray
    ) {
        if (b != null) {
            System.arraycopy(b, 0, out, 0, outD)
        } else {
            out.fill(0f, 0, outD)
        }
        for (i in 0 until inD) {
            val xi = x[i]
            if (xi == 0f) continue
            val wOff = i * outD
            for (j in 0 until outD) {
                out[j] += xi * w[wOff + j]
            }
        }
    }

    private fun matmulBackward(
        dY: FloatArray,
        x: FloatArray,
        w: FloatArray,
        dX: FloatArray,
        dW: FloatArray,
        dB: FloatArray?,
        tLen: Int,
        inD: Int,
        outD: Int
    ) {
        for (t in 0 until tLen) {
            val xOff = t * inD
            val yOff = t * outD
            if (dB != null) {
                for (j in 0 until outD) dB[j] += dY[yOff + j]
            }
            for (i in 0 until inD) {
                val xi = x[xOff + i]
                val wOff = i * outD
                var dxAcc = 0f
                for (j in 0 until outD) {
                    val dy = dY[yOff + j]
                    dxAcc += dy * w[wOff + j]
                    dW[wOff + j] += xi * dy
                }
                dX[xOff + i] += dxAcc
            }
        }
    }

    private fun forwardInternal(
        tokens: IntArray,
        retainCache: Boolean,
        dropoutRate: Float = 0f,
        rng: Random? = null
    ): ForwardCache {
        val cfg = weights.config
        val tLen = min(tokens.size, cfg.seqLen)
        val d = cfg.embedDim
        val h = cfg.hiddenDim
        val nHeads = cfg.numHeads
        val headDim = cfg.headDim
        val scale = 1f / sqrt(headDim.toFloat())
        val vSize = cfg.vocabSize
        val useDropout = retainCache && dropoutRate > 0.001f && rng != null
        val keepProb = (1f - dropoutRate).coerceIn(0.1f, 1f)
        val invKeep = 1f / keepProb

        var x = FloatArray(tLen * d)
        for (t in 0 until tLen) {
            val tokId = tokens[t].coerceIn(0, vSize - 1)
            val tokOff = tokId * d
            val posOff = t * d
            val outOff = t * d
            for (i in 0 until d) {
                x[outOff + i] = weights.tokEmb.data[tokOff + i] + weights.posEmb.data[posOff + i]
            }
        }

        val layerCaches = ArrayList<LayerCache>(cfg.numLayers)

        for (layer in weights.layers) {
            val inputCopy = if (retainCache) x.copyOf() else FloatArray(0)
            val norm1 = FloatArray(tLen * d)
            val invRms1 = FloatArray(tLen)
            rmsNormForward(x, layer.rms1.data, tLen, d, norm1, invRms1)

            val q = FloatArray(tLen * d)
            val k = FloatArray(tLen * d)
            val v = FloatArray(tLen * d)
            matmulForward(norm1, layer.wq.data, null, tLen, d, d, q)
            matmulForward(norm1, layer.wk.data, null, tLen, d, d, k)
            matmulForward(norm1, layer.wv.data, null, tLen, d, d, v)

            val attnProbs = FloatArray(nHeads * tLen * tLen)
            val attnOut = FloatArray(tLen * d)
            val scores = FloatArray(tLen)

            for (head in 0 until nHeads) {
                val hOff = head * headDim
                val pBase = head * tLen * tLen
                for (t in 0 until tLen) {
                    val qOff = t * d + hOff
                    var maxScore = Float.NEGATIVE_INFINITY
                    for (s in 0..t) {
                        val kOff = s * d + hOff
                        var dot = 0f
                        for (i in 0 until headDim) {
                            dot += q[qOff + i] * k[kOff + i]
                        }
                        val sc = dot * scale
                        scores[s] = sc
                        if (sc > maxScore) maxScore = sc
                    }
                    var sumExp = 0f
                    val pRow = pBase + t * tLen
                    for (s in 0..t) {
                        val e = exp(scores[s] - maxScore)
                        attnProbs[pRow + s] = e
                        sumExp += e
                    }
                    val invSum = if (sumExp > 0f) 1f / sumExp else 0f
                    for (s in 0..t) {
                        attnProbs[pRow + s] *= invSum
                    }
                    val outOff = t * d + hOff
                    for (s in 0..t) {
                        val p = attnProbs[pRow + s]
                        val vOff = s * d + hOff
                        for (i in 0 until headDim) {
                            attnOut[outOff + i] += p * v[vOff + i]
                        }
                    }
                }
            }

            val projOut = FloatArray(tLen * d)
            matmulForward(attnOut, layer.wo.data, null, tLen, d, d, projOut)

            val midRes = FloatArray(tLen * d)
            for (i in midRes.indices) midRes[i] = x[i] + projOut[i]

            val norm2 = FloatArray(tLen * d)
            val invRms2 = FloatArray(tLen)
            rmsNormForward(midRes, layer.rms2.data, tLen, d, norm2, invRms2)

            val ffnPre = FloatArray(tLen * h)
            matmulForward(norm2, layer.w1.data, layer.b1.data, tLen, d, h, ffnPre)
            val ffnAct = FloatArray(tLen * h)
            val dropMask = if (useDropout) FloatArray(tLen * h) else null
            for (i in ffnPre.indices) {
                val act = silu(ffnPre[i])
                if (dropMask != null) {
                    val m = if (rng!!.nextFloat() < keepProb) invKeep else 0f
                    dropMask[i] = m
                    ffnAct[i] = act * m
                } else {
                    ffnAct[i] = act
                }
            }

            val ffnOut = FloatArray(tLen * d)
            matmulForward(ffnAct, layer.w2.data, layer.b2.data, tLen, h, d, ffnOut)

            val nextX = FloatArray(tLen * d)
            for (i in nextX.indices) nextX[i] = midRes[i] + ffnOut[i]

            if (retainCache) {
                layerCaches.add(
                    LayerCache(
                        tLen = tLen,
                        d = d,
                        h = h,
                        nHeads = nHeads,
                        input = inputCopy,
                        norm1 = norm1,
                        invRms1 = invRms1,
                        q = q,
                        k = k,
                        v = v,
                        attnProbs = attnProbs,
                        attnOut = attnOut,
                        midResidual = midRes,
                        norm2 = norm2,
                        invRms2 = invRms2,
                        ffnPreAct = ffnPre,
                        ffnAct = ffnAct,
                        ffnDropMask = dropMask
                    )
                )
            }
            x = nextX
        }

        val finalNorm = FloatArray(tLen * d)
        val finalInvRms = FloatArray(tLen)
        rmsNormForward(x, weights.finalRms.data, tLen, d, finalNorm, finalInvRms)

        val logits = FloatArray(tLen * vSize)
        matmulForward(finalNorm, weights.lmHead.data, null, tLen, d, vSize, logits)

        return ForwardCache(
            tokens = tokens.copyOf(tLen),
            tLen = tLen,
            layerCaches = layerCaches,
            preFinalNorm = x,
            finalNorm = finalNorm,
            finalInvRms = finalInvRms,
            logits = logits
        )
    }

    // -------------------------------------------------------------------------
    // Incremental KV-Cache Inference (O(T) per generated token!)
    // -------------------------------------------------------------------------

    fun createKvCache(): TransformerKvCache {
        val cfg = weights.config
        return TransformerKvCache(
            numLayers = cfg.numLayers,
            maxSeqLen = cfg.seqLen,
            embedDim = cfg.embedDim
        )
    }

    /**
     * Runs a single token forward at absolute position [cache.length], appending its
     * K and V projections into [cache] and returning the next-token logits [vocabSize].
     */
    fun decodeTokenCached(tokenId: Int, cache: TransformerKvCache): FloatArray {
        val cfg = weights.config
        val pos = cache.length
        require(pos < cfg.seqLen) { "KV-cache full at pos=$pos (seqLen=${cfg.seqLen})" }

        val d = cfg.embedDim
        val h = cfg.hiddenDim
        val nHeads = cfg.numHeads
        val headDim = cfg.headDim
        val scale = 1f / sqrt(headDim.toFloat())
        val vSize = cfg.vocabSize
        val safeTok = tokenId.coerceIn(0, vSize - 1)

        val x = FloatArray(d)
        val tokOff = safeTok * d
        val posOff = pos * d
        for (i in 0 until d) {
            x[i] = weights.tokEmb.data[tokOff + i] + weights.posEmb.data[posOff + i]
        }

        val normBuf = FloatArray(d)
        val qVec = FloatArray(d)
        val kVec = FloatArray(d)
        val vVec = FloatArray(d)
        val attnOut = FloatArray(d)
        val projOut = FloatArray(d)
        val ffnPre = FloatArray(h)
        val ffnAct = FloatArray(h)
        val ffnOut = FloatArray(d)
        val scores = FloatArray(pos + 1)
        val probs = FloatArray(pos + 1)

        for (li in weights.layers.indices) {
            val layer = weights.layers[li]
            rmsNormSingle(x, layer.rms1.data, d, normBuf)

            vecMatMul(normBuf, layer.wq.data, null, d, d, qVec)
            vecMatMul(normBuf, layer.wk.data, null, d, d, kVec)
            vecMatMul(normBuf, layer.wv.data, null, d, d, vVec)

            val layerK = cache.keys[li]
            val layerV = cache.values[li]
            System.arraycopy(kVec, 0, layerK, pos * d, d)
            System.arraycopy(vVec, 0, layerV, pos * d, d)

            attnOut.fill(0f)
            for (head in 0 until nHeads) {
                val hOff = head * headDim
                var maxScore = Float.NEGATIVE_INFINITY
                for (s in 0..pos) {
                    val kOff = s * d + hOff
                    var dot = 0f
                    for (i in 0 until headDim) {
                        dot += qVec[hOff + i] * layerK[kOff + i]
                    }
                    val sc = dot * scale
                    scores[s] = sc
                    if (sc > maxScore) maxScore = sc
                }
                var sumExp = 0f
                for (s in 0..pos) {
                    val e = exp(scores[s] - maxScore)
                    probs[s] = e
                    sumExp += e
                }
                val invSum = if (sumExp > 0f) 1f / sumExp else 0f
                for (s in 0..pos) {
                    val p = probs[s] * invSum
                    val vOff = s * d + hOff
                    for (i in 0 until headDim) {
                        attnOut[hOff + i] += p * layerV[vOff + i]
                    }
                }
            }

            vecMatMul(attnOut, layer.wo.data, null, d, d, projOut)
            for (i in 0 until d) x[i] += projOut[i]

            rmsNormSingle(x, layer.rms2.data, d, normBuf)
            vecMatMul(normBuf, layer.w1.data, layer.b1.data, d, h, ffnPre)
            for (i in 0 until h) ffnAct[i] = silu(ffnPre[i])
            vecMatMul(ffnAct, layer.w2.data, layer.b2.data, h, d, ffnOut)
            for (i in 0 until d) x[i] += ffnOut[i]
        }

        cache.length = pos + 1
        rmsNormSingle(x, weights.finalRms.data, d, normBuf)
        val logits = FloatArray(vSize)
        vecMatMul(normBuf, weights.lmHead.data, null, d, vSize, logits)
        return logits
    }

    /**
     * Prefills [cache] from [promptTokens] (keeping at most the last [seqLen - 1] tokens)
     * and returns logits for predicting the next token.
     */
    fun prefillKvCache(promptTokens: IntArray, cache: TransformerKvCache): FloatArray {
        cache.reset()
        val maxPrefill = max(1, weights.config.seqLen - 1)
        val trimmed = if (promptTokens.isEmpty()) {
            intArrayOf(PureTokenizer.BOS_ID)
        } else if (promptTokens.size > maxPrefill) {
            promptTokens.copyOfRange(promptTokens.size - maxPrefill, promptTokens.size)
        } else {
            promptTokens
        }
        var logits = FloatArray(weights.config.vocabSize)
        for (tok in trimmed) {
            logits = decodeTokenCached(tok, cache)
        }
        return logits
    }

    // -------------------------------------------------------------------------
    // Training, Backpropagation & Validation Loss
    // -------------------------------------------------------------------------

    fun forwardAndBackward(
        inputTokens: IntArray,
        targetTokens: IntArray,
        dropoutRate: Float = 0f,
        rng: Random = Random.Default
    ): Float {
        val tLen = minOf(inputTokens.size, targetTokens.size, weights.config.seqLen)
        if (tLen <= 0) return 0f

        val cache = forwardInternal(
            tokens = inputTokens.copyOf(tLen),
            retainCache = true,
            dropoutRate = dropoutRate,
            rng = rng
        )
        val vSize = weights.config.vocabSize
        val d = weights.config.embedDim
        val h = weights.config.hiddenDim
        val nHeads = weights.config.numHeads
        val headDim = weights.config.headDim
        val scale = 1f / sqrt(headDim.toFloat())

        val dLogits = FloatArray(tLen * vSize)
        var totalLoss = 0f
        val invT = 1f / tLen
        for (t in 0 until tLen) {
            val lOff = t * vSize
            var maxL = Float.NEGATIVE_INFINITY
            for (j in 0 until vSize) {
                val lv = cache.logits[lOff + j]
                if (lv > maxL) maxL = lv
            }
            var sumE = 0f
            for (j in 0 until vSize) {
                val e = exp(cache.logits[lOff + j] - maxL)
                dLogits[lOff + j] = e
                sumE += e
            }
            val invSum = if (sumE > 0f) 1f / sumE else 0f
            val tgt = targetTokens[t].coerceIn(0, vSize - 1)
            for (j in 0 until vSize) {
                val prob = dLogits[lOff + j] * invSum
                if (j == tgt) {
                    totalLoss += -ln(max(prob, 1e-7f))
                    dLogits[lOff + j] = (prob - 1f) * invT
                } else {
                    dLogits[lOff + j] = prob * invT
                }
            }
        }

        val dFinalNorm = FloatArray(tLen * d)
        matmulBackward(dLogits, cache.finalNorm, weights.lmHead.data, dFinalNorm, weights.lmHead.grad, null, tLen, d, vSize)

        var dX = FloatArray(tLen * d)
        rmsNormBackward(dFinalNorm, cache.preFinalNorm, weights.finalRms.data, weights.finalRms.grad, cache.finalInvRms, tLen, d, dX)

        for (li in weights.layers.indices.reversed()) {
            val layer = weights.layers[li]
            val lc = cache.layerCaches[li]

            val dMidRes = dX.copyOf()
            val dFfnAct = FloatArray(tLen * h)
            matmulBackward(dX, lc.ffnAct, layer.w2.data, dFfnAct, layer.w2.grad, layer.b2.grad, tLen, h, d)

            val dFfnPre = FloatArray(tLen * h)
            val dropMask = lc.ffnDropMask
            for (i in dFfnPre.indices) {
                val incoming = if (dropMask != null) dFfnAct[i] * dropMask[i] else dFfnAct[i]
                dFfnPre[i] = siluBackward(lc.ffnPreAct[i], incoming)
            }

            val dNorm2 = FloatArray(tLen * d)
            matmulBackward(dFfnPre, lc.norm2, layer.w1.data, dNorm2, layer.w1.grad, layer.b1.grad, tLen, d, h)
            rmsNormBackward(dNorm2, lc.midResidual, layer.rms2.data, layer.rms2.grad, lc.invRms2, tLen, d, dMidRes)

            val dBlockIn = dMidRes.copyOf()
            val dAttnOut = FloatArray(tLen * d)
            matmulBackward(dMidRes, lc.attnOut, layer.wo.data, dAttnOut, layer.wo.grad, null, tLen, d, d)

            val dQ = FloatArray(tLen * d)
            val dK = FloatArray(tLen * d)
            val dV = FloatArray(tLen * d)
            val dProbs = FloatArray(tLen)
            val dScores = FloatArray(tLen)

            for (head in 0 until nHeads) {
                val hOff = head * headDim
                val pBase = head * tLen * tLen
                for (t in 0 until tLen) {
                    val outOff = t * d + hOff
                    val pRow = pBase + t * tLen
                    var dotPDp = 0f
                    for (s in 0..t) {
                        val p = lc.attnProbs[pRow + s]
                        val vOff = s * d + hOff
                        var dp = 0f
                        for (i in 0 until headDim) {
                            val dao = dAttnOut[outOff + i]
                            dp += dao * lc.v[vOff + i]
                            dV[vOff + i] += p * dao
                        }
                        dProbs[s] = dp
                        dotPDp += p * dp
                    }
                    for (s in 0..t) {
                        val p = lc.attnProbs[pRow + s]
                        dScores[s] = p * (dProbs[s] - dotPDp) * scale
                    }
                    val qOff = t * d + hOff
                    for (s in 0..t) {
                        val ds = dScores[s]
                        val kOff = s * d + hOff
                        for (i in 0 until headDim) {
                            dQ[qOff + i] += ds * lc.k[kOff + i]
                            dK[kOff + i] += ds * lc.q[qOff + i]
                        }
                    }
                }
            }

            val dNorm1 = FloatArray(tLen * d)
            matmulBackward(dQ, lc.norm1, layer.wq.data, dNorm1, layer.wq.grad, null, tLen, d, d)
            matmulBackward(dK, lc.norm1, layer.wk.data, dNorm1, layer.wk.grad, null, tLen, d, d)
            matmulBackward(dV, lc.norm1, layer.wv.data, dNorm1, layer.wv.grad, null, tLen, d, d)
            rmsNormBackward(dNorm1, lc.input, layer.rms1.data, layer.rms1.grad, lc.invRms1, tLen, d, dBlockIn)

            dX = dBlockIn
        }

        for (t in 0 until tLen) {
            val tokId = cache.tokens[t].coerceIn(0, vSize - 1)
            val tokOff = tokId * d
            val posOff = t * d
            val dxOff = t * d
            for (i in 0 until d) {
                val g = dX[dxOff + i]
                weights.tokEmb.grad[tokOff + i] += g
                weights.posEmb.grad[posOff + i] += g
            }
        }

        return totalLoss * invT
    }

    fun trainStepBatch(
        batches: List<Pair<IntArray, IntArray>>,
        learningRate: Float,
        dropoutRate: Float = 0f,
        maxGradNorm: Float = 1.0f,
        rng: Random = Random.Default
    ): Float {
        if (batches.isEmpty()) return 0f
        weights.zeroGrads()
        var lossSum = 0f
        for ((inp, tgt) in batches) {
            lossSum += forwardAndBackward(inp, tgt, dropoutRate = dropoutRate, rng = rng)
        }
        val invB = 1f / batches.size
        for (t in weights.allTensors()) {
            val g = t.grad
            for (i in g.indices) g[i] *= invB
        }
        weights.clipGradients(maxGradNorm)
        weights.stepAdamW(learningRate)
        return lossSum * invB
    }

    /**
     * Evaluates mean Cross-Entropy loss on validation sequences without computing gradients.
     */
    fun computeLossOnly(pairs: List<Pair<IntArray, IntArray>>): Float {
        if (pairs.isEmpty()) return 0f
        val vSize = weights.config.vocabSize
        var sumLoss = 0f
        var count = 0
        for ((inp, tgt) in pairs) {
            val tLen = minOf(inp.size, tgt.size, weights.config.seqLen)
            if (tLen <= 0) continue
            val cache = forwardInternal(inp.copyOf(tLen), retainCache = false)
            var seqLoss = 0f
            for (t in 0 until tLen) {
                val lOff = t * vSize
                var maxL = Float.NEGATIVE_INFINITY
                for (j in 0 until vSize) {
                    val lv = cache.logits[lOff + j]
                    if (lv > maxL) maxL = lv
                }
                var sumE = 0f
                for (j in 0 until vSize) sumE += exp(cache.logits[lOff + j] - maxL)
                val targetId = tgt[t].coerceIn(0, vSize - 1)
                val logProb = (cache.logits[lOff + targetId] - maxL) - ln(max(sumE, 1e-7f))
                seqLoss += -logProb
            }
            sumLoss += seqLoss / tLen
            count++
        }
        return if (count > 0) sumLoss / count else 0f
    }

    fun predictNextLogits(promptTokens: IntArray): FloatArray {
        val cfg = weights.config
        val ctx = if (promptTokens.isEmpty()) {
            intArrayOf(PureTokenizer.BOS_ID)
        } else if (promptTokens.size > cfg.seqLen) {
            promptTokens.copyOfRange(promptTokens.size - cfg.seqLen, promptTokens.size)
        } else {
            promptTokens
        }
        val cache = forwardInternal(ctx, retainCache = false)
        val vSize = cfg.vocabSize
        val lastOff = (cache.tLen - 1) * vSize
        return cache.logits.copyOfRange(lastOff, lastOff + vSize)
    }

    /**
     * Applies Repetition Penalty, Temperature, Top-K, and Top-P sampling.
     */
    fun sampleNextToken(
        logits: FloatArray,
        params: SamplingParams,
        rng: Random = Random.Default,
        recentTokenIds: List<Int> = emptyList()
    ): Int {
        val vSize = logits.size
        if (vSize == 0) return PureTokenizer.EOS_ID
        val temp = params.temperature.coerceIn(0.05f, 2.5f)
        val adjusted = logits.copyOf()

        // Apply Repetition Penalty over recent generated tokens
        val repPenalty = params.repetitionPenalty.coerceIn(1.0f, 2.0f)
        if (repPenalty > 1.001f && recentTokenIds.isNotEmpty()) {
            val seen = HashSet<Int>(recentTokenIds.size)
            for (id in recentTokenIds) {
                if (id in 0 until vSize && seen.add(id)) {
                    val v = adjusted[id]
                    adjusted[id] = if (v > 0f) v / repPenalty else v * repPenalty
                }
            }
        }

        if (vSize > 3) {
            adjusted[PureTokenizer.PAD_ID] = -1e9f
            adjusted[PureTokenizer.BOS_ID] = -1e9f
            adjusted[PureTokenizer.UNK_ID] = -1e9f
        }

        if (temp <= 0.08f) {
            var bestIdx = 0
            var bestVal = adjusted[0]
            for (i in 1 until vSize) {
                if (adjusted[i] > bestVal) {
                    bestVal = adjusted[i]
                    bestIdx = i
                }
            }
            return bestIdx
        }

        val scaled = FloatArray(vSize)
        var maxL = Float.NEGATIVE_INFINITY
        for (i in 0 until vSize) {
            val s = adjusted[i] / temp
            scaled[i] = s
            if (s > maxL) maxL = s
        }
        val probs = FloatArray(vSize)
        var sum = 0f
        for (i in 0 until vSize) {
            val e = exp(scaled[i] - maxL)
            probs[i] = e
            sum += e
        }
        if (sum <= 0f || !sum.isFinite()) return PureTokenizer.EOS_ID
        val invSum = 1f / sum
        for (i in 0 until vSize) probs[i] *= invSum

        val order = (0 until vSize).sortedByDescending { probs[it] }
        val kLimit = params.topK.coerceIn(1, vSize)
        val topP = params.topP.coerceIn(0.1f, 1.0f)

        val keptIds = ArrayList<Int>(kLimit)
        val keptProbs = ArrayList<Float>(kLimit)
        var cumulative = 0f
        for (i in 0 until kLimit) {
            val id = order[i]
            val p = probs[id]
            keptIds.add(id)
            keptProbs.add(p)
            cumulative += p
            if (cumulative >= topP && keptIds.size >= 1) break
        }

        var r = rng.nextFloat() * cumulative
        for (i in keptIds.indices) {
            r -= keptProbs[i]
            if (r <= 0f) return keptIds[i]
        }
        return keptIds.last()
    }

    /**
     * Generates a sample response using incremental KV-Cache decoding.
     */
    fun generateSample(
        prompt: String,
        params: SamplingParams = SamplingParams(temperature = 0.7f, topK = 16, topP = 0.9f, maxNewTokens = 64),
        stopStrings: List<String> = emptyList()
    ): String {
        val sb = StringBuilder()
        val encoded = tokenizer.encode(prompt, addBos = true, addEos = false).toMutableList()
        val cache = createKvCache()
        var logits = prefillKvCache(encoded.toIntArray(), cache)
        val rng = Random(System.nanoTime())
        val generatedIds = ArrayList<Int>()

        for (step in 0 until params.maxNewTokens) {
            val nextId = sampleNextToken(logits, params, rng, generatedIds.takeLast(24))
            if (nextId == PureTokenizer.EOS_ID) break
            generatedIds.add(nextId)
            encoded.add(nextId)
            sb.append(tokenizer.decodeToken(nextId))
            val current = sb.toString()
            if (stopStrings.any { current.contains(it) }) {
                var clean = current
                for (stop in stopStrings) {
                    val idx = clean.indexOf(stop)
                    if (idx >= 0) clean = clean.substring(0, idx)
                }
                return clean.trim()
            }
            if (cache.length < weights.config.seqLen) {
                logits = decodeTokenCached(nextId, cache)
            } else {
                logits = prefillKvCache(encoded.toIntArray(), cache)
            }
        }
        return sb.toString().trim()
    }

    // -------------------------------------------------------------------------
    // Live Interpretability & Embedding Similarity
    // -------------------------------------------------------------------------

    /**
     * Runs an instrumented forward pass capturing every layer/head causal attention
     * matrix plus Top-K next-token probabilities and Shannon entropy.
     */
    fun inspectForward(text: String, topK: Int = 5): AttentionInspection {
        val maxInspect = min(weights.config.seqLen, 20)
        val spans = tokenizer.inspect(text).takeLast(maxInspect)
        val tokenIds = if (spans.isEmpty()) {
            intArrayOf(PureTokenizer.BOS_ID)
        } else {
            spans.map { it.id }.toIntArray()
        }
        val cache = forwardInternal(tokenIds, retainCache = true)
        val tLen = cache.tLen
        val nHeads = weights.config.numHeads

        val matrices = cache.layerCaches.map { lc ->
            List(nHeads) { head ->
                val base = head * tLen * tLen
                lc.attnProbs.copyOfRange(base, base + tLen * tLen)
            }
        }

        val vSize = weights.config.vocabSize
        val lastOff = (tLen - 1) * vSize
        var maxL = Float.NEGATIVE_INFINITY
        for (j in 0 until vSize) {
            val lv = cache.logits[lastOff + j]
            if (lv > maxL) maxL = lv
        }
        val probs = FloatArray(vSize)
        var sum = 0f
        for (j in 0 until vSize) {
            val e = exp(cache.logits[lastOff + j] - maxL)
            probs[j] = e
            sum += e
        }
        val invSum = if (sum > 0f) 1f / sum else 0f
        var entropy = 0f
        for (j in 0 until vSize) {
            val p = probs[j] * invSum
            probs[j] = p
            if (p > 1e-7f) entropy -= p * ln(p)
        }

        val topEntries = (0 until vSize)
            .sortedByDescending { probs[it] }
            .take(topK)
            .map { id ->
                TokenProbability(
                    id = id,
                    display = tokenizer.formatTokenDisplay(tokenizer.getToken(id)),
                    probability = probs[id]
                )
            }

        return AttentionInspection(
            tokens = spans.ifEmpty { listOf(TokenSpan(PureTokenizer.BOS_ID, "<BOS>", true)) },
            numLayers = weights.config.numLayers,
            numHeads = nHeads,
            attentionMatrices = matrices,
            topNextTokens = topEntries,
            entropy = entropy
        )
    }

    /**
     * Ranks vocabulary tokens nearest to [tokenId] by cosine similarity in `tokEmb`.
     */
    fun findNearestTokens(tokenId: Int, topK: Int = 6): List<SimilarToken> {
        val vSize = weights.config.vocabSize
        val d = weights.config.embedDim
        if (tokenId !in 0 until vSize) return emptyList()
        val emb = weights.tokEmb.data
        val qOff = tokenId * d
        var qNormSq = 0f
        for (i in 0 until d) qNormSq += emb[qOff + i] * emb[qOff + i]
        val qNorm = sqrt(qNormSq).coerceAtLeast(1e-7f)

        val candidates = ArrayList<SimilarToken>(vSize)
        for (other in 0 until vSize) {
            if (other == tokenId) continue
            val oOff = other * d
            var dot = 0f
            var oNormSq = 0f
            for (i in 0 until d) {
                val qv = emb[qOff + i]
                val ov = emb[oOff + i]
                dot += qv * ov
                oNormSq += ov * ov
            }
            val oNorm = sqrt(oNormSq).coerceAtLeast(1e-7f)
            val sim = (dot / (qNorm * oNorm)).coerceIn(-1f, 1f)
            candidates.add(
                SimilarToken(
                    id = other,
                    display = tokenizer.formatTokenDisplay(tokenizer.getToken(other)),
                    similarity = sim
                )
            )
        }
        return candidates.sortedByDescending { it.similarity }.take(topK)
    }

    fun buildTrainingPairs(corpus: String, stride: Int = -1): List<Pair<IntArray, IntArray>> {
        val encoded = tokenizer.encode(corpus, addBos = true, addEos = true)
        if (encoded.size < 2) return emptyList()
        val seqLen = weights.config.seqLen
        val step = if (stride > 0) stride else max(4, seqLen / 2)
        val pairs = ArrayList<Pair<IntArray, IntArray>>()
        if (encoded.size - 1 <= seqLen) {
            val len = encoded.size - 1
            pairs.add(encoded.copyOfRange(0, len) to encoded.copyOfRange(1, len + 1))
            return pairs
        }
        var start = 0
        while (start + seqLen < encoded.size) {
            val inp = encoded.copyOfRange(start, start + seqLen)
            val tgt = encoded.copyOfRange(start + 1, start + seqLen + 1)
            pairs.add(inp to tgt)
            start += step
        }
        val tailStart = encoded.size - 1 - seqLen
        if (tailStart > start - step && tailStart >= 0) {
            val inp = encoded.copyOfRange(tailStart, tailStart + seqLen)
            val tgt = encoded.copyOfRange(tailStart + 1, tailStart + seqLen + 1)
            pairs.add(inp to tgt)
        }
        return pairs
    }

    fun snapshotInfo(): ModelConfig = weights.config
}
