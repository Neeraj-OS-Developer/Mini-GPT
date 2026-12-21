package com.example.engine

/**
 * Data holder for a single learned Byte-Pair Encoding merge rule:
 * merge (left, right) -> left + right.
 */
data class BpeMerge(
    val left: String,
    val right: String
) {
    val merged: String get() = left + right
}

/**
 * Pure Kotlin Byte-Pair Encoding (BPE) subword trainer and codec.
 * Operates deterministically over whitespace-preserving pre-tokenized chunks
 * so decoded text reproduces spaces, punctuation, and newlines faithfully.
 */
class BpeCodec(
    merges: List<BpeMerge> = emptyList()
) {
    private val _merges = ArrayList<BpeMerge>(merges)
    private val mergeRank = HashMap<Pair<String, String>, Int>()

    val merges: List<BpeMerge>
        get() = _merges

    val mergeCount: Int
        get() = _merges.size

    init {
        rebuildRanks()
    }

    private fun rebuildRanks() {
        mergeRank.clear()
        _merges.forEachIndexed { idx, m ->
            mergeRank[m.left to m.right] = idx
        }
    }

    fun setMerges(newMerges: List<BpeMerge>) {
        _merges.clear()
        _merges.addAll(newMerges)
        rebuildRanks()
    }

    /**
     * GPT-style pre-tokenization that keeps leading spaces attached to words
     * so BPE merges learn clean subword units without crossing word/newline boundaries.
     */
    private fun preTokenizeWords(text: String): List<String> {
        if (text.isEmpty()) return emptyList()
        val result = ArrayList<String>()
        val sb = StringBuilder()
        var i = 0
        while (i < text.length) {
            val c = text[i]
            when {
                c == '\n' || c == '\r' || c == '\t' -> {
                    if (sb.isNotEmpty()) {
                        result.add(sb.toString())
                        sb.clear()
                    }
                    result.add(c.toString())
                    i++
                }
                c == ' ' -> {
                    if (sb.isNotEmpty()) {
                        result.add(sb.toString())
                        sb.clear()
                    }
                    if (i + 1 < text.length && text[i + 1].isLetterOrDigit()) {
                        sb.append(' ')
                        i++
                    } else {
                        result.add(" ")
                        i++
                    }
                }
                c.isLetterOrDigit() || c == '\'' -> {
                    sb.append(c)
                    i++
                }
                else -> {
                    if (sb.isNotEmpty()) {
                        result.add(sb.toString())
                        sb.clear()
                    }
                    result.add(c.toString())
                    i++
                }
            }
        }
        if (sb.isNotEmpty()) result.add(sb.toString())
        return result
    }

    /**
     * Learns up to [numMerges] deterministic BPE merge rules from [text] and returns
     * the ordered vocabulary (base characters + merged subwords).
     */
    fun train(text: String, numMerges: Int = 140, maxVocabSize: Int = 512): List<String> {
        _merges.clear()
        val wordCounts = LinkedHashMap<List<String>, Int>()
        val baseChars = LinkedHashSet<String>()

        for (chunk in preTokenizeWords(text)) {
            val symbols = chunk.map { it.toString() }
            for (s in symbols) baseChars.add(s)
            wordCounts[symbols] = (wordCounts[symbols] ?: 0) + 1
        }

        // Seed essential printable ASCII characters so unseen user prompts remain encodable
        val essentials = "\n !?.,:;'\"-()0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
        for (ch in essentials) baseChars.add(ch.toString())

        val vocab = ArrayList<String>(baseChars)
        val remaining = (maxVocabSize - 4 - vocab.size).coerceAtMost(numMerges).coerceAtLeast(0)

        var currentWords = wordCounts
        repeat(remaining) {
            val pairFreq = LinkedHashMap<Pair<String, String>, Int>()
            for ((syms, freq) in currentWords) {
                if (syms.size < 2) continue
                for (i in 0 until syms.size - 1) {
                    val pair = syms[i] to syms[i + 1]
                    pairFreq[pair] = (pairFreq[pair] ?: 0) + freq
                }
            }
            val best = pairFreq.entries.maxWithOrNull(
                compareBy<Map.Entry<Pair<String, String>, Int>> { it.value }
                    .thenByDescending { it.key.first.length + it.key.second.length }
            ) ?: return@repeat

            if (best.value < 2) return@repeat

            val (left, right) = best.key
            val merged = left + right
            _merges.add(BpeMerge(left, right))
            if (baseChars.add(merged)) {
                vocab.add(merged)
            }

            val updated = LinkedHashMap<List<String>, Int>(currentWords.size)
            for ((syms, freq) in currentWords) {
                val out = applySingleMerge(syms, left, right, merged)
                updated[out] = (updated[out] ?: 0) + freq
            }
            currentWords = updated
        }

        rebuildRanks()
        return vocab
    }

    /**
     * Incrementally learns additional BPE merges from new corpus text without modifying
     * or reordering existing merges. Returns only the newly discovered token strings so
     * the caller can append them to the vocabulary while preserving existing token IDs.
     */
    fun trainIncremental(
        text: String,
        existingVocab: Set<String>,
        maxNewMerges: Int = 32,
        maxVocabSize: Int = 768
    ): List<String> {
        val room = (maxVocabSize - existingVocab.size).coerceAtLeast(0)
        if (room == 0 || maxNewMerges <= 0) return emptyList()

        val newTokens = LinkedHashSet<String>()
        val wordCounts = LinkedHashMap<List<String>, Int>()

        for (chunk in preTokenizeWords(text)) {
            val encodedPieces = encodeChunkWithCurrentMerges(chunk)
            for (p in encodedPieces) {
                if (!existingVocab.contains(p) && !newTokens.contains(p)) {
                    if (newTokens.size < room) newTokens.add(p)
                }
            }
            wordCounts[encodedPieces] = (wordCounts[encodedPieces] ?: 0) + 1
        }

        var currentWords = wordCounts
        var mergesAdded = 0
        while (mergesAdded < maxNewMerges && existingVocab.size + newTokens.size < maxVocabSize) {
            val pairFreq = LinkedHashMap<Pair<String, String>, Int>()
            for ((syms, freq) in currentWords) {
                if (syms.size < 2) continue
                for (i in 0 until syms.size - 1) {
                    val pair = syms[i] to syms[i + 1]
                    pairFreq[pair] = (pairFreq[pair] ?: 0) + freq
                }
            }
            val best = pairFreq.entries.maxWithOrNull(
                compareBy<Map.Entry<Pair<String, String>, Int>> { it.value }
                    .thenByDescending { it.key.first.length + it.key.second.length }
            ) ?: break

            if (best.value < 2) break

            val (left, right) = best.key
            val merged = left + right
            if (mergeRank.containsKey(left to right)) break
            mergeRank[left to right] = _merges.size
            _merges.add(BpeMerge(left, right))
            mergesAdded++
            if (!existingVocab.contains(merged)) {
                newTokens.add(merged)
            }

            val updated = LinkedHashMap<List<String>, Int>(currentWords.size)
            for ((syms, freq) in currentWords) {
                val out = applySingleMerge(syms, left, right, merged)
                updated[out] = (updated[out] ?: 0) + freq
            }
            currentWords = updated
        }

        return newTokens.toList()
    }

    private fun applySingleMerge(
        symbols: List<String>,
        left: String,
        right: String,
        merged: String
    ): List<String> {
        if (symbols.size < 2) return symbols
        val out = ArrayList<String>(symbols.size)
        var i = 0
        while (i < symbols.size) {
            if (i + 1 < symbols.size && symbols[i] == left && symbols[i + 1] == right) {
                out.add(merged)
                i += 2
            } else {
                out.add(symbols[i])
                i++
            }
        }
        return out
    }

    private fun encodeChunkWithCurrentMerges(chunk: String): List<String> {
        if (chunk.length <= 1 || mergeRank.isEmpty()) {
            return chunk.map { it.toString() }
        }
        var syms = chunk.map { it.toString() }
        while (syms.size >= 2) {
            var bestRank = Int.MAX_VALUE
            var bestPair: Pair<String, String>? = null
            for (i in 0 until syms.size - 1) {
                val p = syms[i] to syms[i + 1]
                val r = mergeRank[p]
                if (r != null && r < bestRank) {
                    bestRank = r
                    bestPair = p
                }
            }
            if (bestPair == null) break
            syms = applySingleMerge(syms, bestPair.first, bestPair.second, bestPair.first + bestPair.second)
        }
        return syms
    }

    /**
     * Encodes raw text into subword token strings using the learned merge priority order.
     */
    fun encodeToPieces(text: String): List<String> {
        if (text.isEmpty()) return emptyList()
        val result = ArrayList<String>()
        for (chunk in preTokenizeWords(text)) {
            result.addAll(encodeChunkWithCurrentMerges(chunk))
        }
        return result
    }

    fun copy(): BpeCodec = BpeCodec(_merges.toList())
}
