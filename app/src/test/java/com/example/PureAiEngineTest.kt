package com.example

import com.example.engine.LrScheduleMode
import com.example.engine.ModelConfig
import com.example.engine.PureTokenizer
import com.example.engine.SamplingParams
import com.example.engine.TokenMode
import com.example.engine.TransformerEngine
import com.example.engine.TransformerWeights
import com.example.engine.computeScheduledLr
import com.example.storage.AiFileFormat
import com.example.storage.AiFilePayload
import com.example.storage.BrainSnapshotMeta
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import kotlin.math.abs
import kotlin.random.Random

class PureAiEngineTest {

    @Test
    fun tokenizer_charWordAndBpe_roundTrip() {
        val sample = "hello hello transformer transformer! hello pureai pureai."
        val charTok = PureTokenizer(TokenMode.CHAR).apply { buildFromText(sample, TokenMode.CHAR) }
        val charIds = charTok.encode(sample, addBos = true, addEos = true)
        assertEquals(PureTokenizer.BOS_ID, charIds.first())
        assertEquals(PureTokenizer.EOS_ID, charIds.last())
        assertEquals(sample, charTok.decode(charIds, skipSpecial = true))

        val wordTok = PureTokenizer(TokenMode.WORD).apply { buildFromText(sample, TokenMode.WORD) }
        val wordIds = wordTok.encode(sample, addBos = false, addEos = false)
        assertEquals(sample, wordTok.decode(wordIds, skipSpecial = true))

        val bpeTok = PureTokenizer(TokenMode.BPE).apply {
            buildFromText(sample, TokenMode.BPE, bpeMaxMerges = 64)
        }
        assertTrue("BPE should learn merges on repeated text", bpeTok.bpeMergeCount > 0)
        assertTrue("BPE should respect bpeMaxMerges cap", bpeTok.bpeMergeCount <= 64)
        val bpeIds = bpeTok.encode(sample, addBos = false, addEos = false)
        assertEquals(sample, bpeTok.decode(bpeIds, skipSpecial = true))
        assertTrue("BPE should compress repeated tokens shorter than char length", bpeIds.size < sample.length)

        // Determinism check
        val bpeTok2 = PureTokenizer(TokenMode.BPE).apply {
            buildFromText(sample, TokenMode.BPE, bpeMaxMerges = 64)
        }
        assertEquals(bpeTok.exportBpeMerges(), bpeTok2.exportBpeMerges())

        // Incremental BPE extension must preserve existing token IDs
        val oldVocab = bpeTok.exportVocab()
        val extraText = "neural neural neural neuralization neuralization"
        val added = bpeTok.extendFromText(extraText, maxNewBpeMerges = 16)
        assertTrue("Expected incremental BPE to learn new tokens/merges", added > 0)
        oldVocab.forEachIndexed { idx, tok ->
            assertEquals("Existing token ID $idx changed", tok, bpeTok.getToken(idx))
        }
        assertEquals(extraText, bpeTok.decode(bpeTok.encode(extraText), skipSpecial = true))
    }

    @Test
    fun kvCache_matchesFullForwardLogits() {
        val corpus = "hello pureai transformer"
        val tokenizer = PureTokenizer(TokenMode.CHAR).apply { buildFromText(corpus, TokenMode.CHAR) }
        val cfg = ModelConfig(
            name = "KvTest",
            embedDim = 16,
            numHeads = 2,
            numLayers = 2,
            seqLen = 24,
            hiddenDim = 32,
            vocabSize = tokenizer.vocabSize,
            tokenMode = TokenMode.CHAR
        )
        val weights = TransformerWeights(cfg).apply { initializeRandom(77L) }
        val engine = TransformerEngine(weights, tokenizer)

        val prompt = tokenizer.encode("hello ", addBos = true, addEos = false)
        val fullLogits = engine.predictNextLogits(prompt)

        val kv = engine.createKvCache()
        val cachedLogits = engine.prefillKvCache(prompt, kv)
        assertEquals(prompt.size, kv.length)
        for (i in fullLogits.indices) {
            assertTrue(
                "KV-cache prefill logit mismatch at $i: full=${fullLogits[i]} cached=${cachedLogits[i]}",
                abs(fullLogits[i] - cachedLogits[i]) < 1e-4f
            )
        }

        // Incremental single-token step must also match full forward pass
        val nextTok = tokenizer.encode("p").first()
        val extended = prompt + nextTok
        val fullExtLogits = engine.predictNextLogits(extended)
        val cachedExtLogits = engine.decodeTokenCached(nextTok, kv)
        for (i in fullExtLogits.indices) {
            assertTrue(
                "KV-cache decode logit mismatch at $i: full=${fullExtLogits[i]} cached=${cachedExtLogits[i]}",
                abs(fullExtLogits[i] - cachedExtLogits[i]) < 1e-4f
            )
        }
    }

    @Test
    fun repetitionPenalty_and_cosineLrSchedule() {
        val corpus = "abcde"
        val tok = PureTokenizer(TokenMode.CHAR).apply { buildFromText(corpus, TokenMode.CHAR) }
        val cfg = ModelConfig("RepTest", 16, 2, 1, 16, 32, tok.vocabSize, TokenMode.CHAR)
        val engine = TransformerEngine(TransformerWeights(cfg).apply { initializeRandom(5L) }, tok)

        val logits = FloatArray(tok.vocabSize) { 0f }
        logits[4] = 1.6f
        logits[5] = 1.4f
        val withoutPenalty = engine.sampleNextToken(
            logits,
            SamplingParams(temperature = 0.05f, repetitionPenalty = 1.0f),
            recentTokenIds = listOf(4)
        )
        val withPenalty = engine.sampleNextToken(
            logits,
            SamplingParams(temperature = 0.05f, repetitionPenalty = 1.5f),
            recentTokenIds = listOf(4)
        )
        assertEquals(4, withoutPenalty)
        assertEquals(5, withPenalty)

        val peak = 0.01f
        val lrWarm = computeScheduledLr(0, 100, peak, LrScheduleMode.COSINE)
        val lrPeak = computeScheduledLr(8, 100, peak, LrScheduleMode.COSINE)
        val lrEnd = computeScheduledLr(100, 100, peak, LrScheduleMode.COSINE)
        assertTrue(lrPeak > lrWarm && lrPeak > lrEnd)
        assertEquals(peak * 0.1f, lrEnd, 1e-5f)
    }

    @Test
    fun transformer_backpropDropoutValLoss_and_interpretability() {
        val corpus = "hello pureai hello pureai hello pureai"
        val tokenizer = PureTokenizer(TokenMode.CHAR).apply { buildFromText(corpus, TokenMode.CHAR) }
        val cfg = ModelConfig(
            name = "TestMini",
            embedDim = 16,
            numHeads = 2,
            numLayers = 2,
            seqLen = 16,
            hiddenDim = 32,
            vocabSize = tokenizer.vocabSize,
            tokenMode = TokenMode.CHAR
        )
        val weights = TransformerWeights(cfg).apply { initializeRandom(123L) }
        val engine = TransformerEngine(weights, tokenizer)
        val pairs = engine.buildTrainingPairs(corpus, stride = 4)
        assertTrue(pairs.isNotEmpty())

        val initialLoss = engine.computeLossOnly(pairs)
        val rng = Random(42L)
        repeat(24) {
            engine.trainStepBatch(pairs, learningRate = 0.02f, dropoutRate = 0.1f, rng = rng)
        }
        val finalLoss = engine.computeLossOnly(pairs)
        assertTrue("Expected loss to decrease: initial=$initialLoss, final=$finalLoss", finalLoss < initialLoss * 0.5f)
        assertTrue("Val loss must be finite", finalLoss.isFinite())

        val inspection = engine.inspectForward("hello ", topK = 5)
        assertEquals(2, inspection.numLayers)
        assertEquals(2, inspection.numHeads)
        assertEquals(5, inspection.topNextTokens.size)
        assertTrue(inspection.entropy >= 0f && inspection.entropy.isFinite())

        // Verify each causal attention row sums to 1.0
        val tLen = inspection.tokens.size
        val mat = inspection.attentionMatrices[0][0]
        for (q in 0 until tLen) {
            var rowSum = 0f
            for (k in 0..q) rowSum += mat[q * tLen + k]
            assertEquals(1f, rowSum, 1e-4f)
        }

        val neighbors = engine.findNearestTokens(inspection.tokens.first().id, topK = 4)
        assertEquals(4, neighbors.size)
        assertTrue(neighbors.first().similarity >= neighbors.last().similarity)
    }

    @Test
    fun aiFileFormatV2_roundTripPreservesBpeAndValLoss() {
        val corpus = "User: hi\nAI: hello hello hello transformer!"
        val tokenizer = PureTokenizer(TokenMode.BPE).apply { buildFromText(corpus, TokenMode.BPE) }
        val cfg = ModelConfig(
            name = "SaveTestV2",
            embedDim = 16,
            numHeads = 2,
            numLayers = 1,
            seqLen = 16,
            hiddenDim = 32,
            vocabSize = tokenizer.vocabSize,
            tokenMode = TokenMode.BPE
        )
        val weights = TransformerWeights(cfg).apply {
            initializeRandom(99L)
            adamStep = 7
        }
        val meta = BrainSnapshotMeta(
            modelName = cfg.name,
            savedAtMs = 1700000000000L,
            totalEpochsTrained = 12,
            lastLoss = 0.42f,
            lossHistory = listOf(2.5f, 1.4f, 0.42f),
            trainingCorpus = corpus,
            lastValLoss = 0.58f,
            valLossHistory = listOf(2.6f, 1.6f, 0.58f)
        )

        val encoded = AiFileFormat.encodeFullBrain(weights, tokenizer, meta)
        val decoded = AiFileFormat.decode(ByteArrayInputStream(encoded)).getOrThrow() as AiFilePayload.FullBrain
        assertEquals(cfg, decoded.config)
        assertEquals(TokenMode.BPE, decoded.tokenizer.mode)
        assertEquals(tokenizer.exportBpeMerges(), decoded.tokenizer.exportBpeMerges())
        assertEquals(0.58f, decoded.meta.lastValLoss, 1e-5f)
        assertEquals(3, decoded.meta.valLossHistory.size)
        assertArrayEquals(weights.tokEmb.data, decoded.weights.tokEmb.data, 0f)

        // Corrupt payload byte to confirm CRC32 rejects it
        val corrupted = encoded.copyOf()
        corrupted[corrupted.size - 1] = (corrupted[corrupted.size - 1].toInt() xor 0xFF).toByte()
        assertTrue(AiFileFormat.decode(ByteArrayInputStream(corrupted)).isFailure)
    }
}
