package com.example.engine

/**
 * Tokenization strategy supported by the scratch PureAI tokenizer.
 */
enum class TokenMode(val label: String) {
    CHAR("Char"),
    WORD("Word"),
    BPE("BPE")
}

/**
 * Visual breakdown entry for the Token Inspector UI.
 */
data class TokenSpan(
    val id: Int,
    val display: String,
    val isSpecial: Boolean
)

/**
 * Pure Kotlin bidirectional tokenizer supporting character-level, word/punctuation,
 * and learned Byte-Pair Encoding (BPE) subword tokenization with automatic vocabulary growth.
 */
class PureTokenizer(
    var mode: TokenMode = TokenMode.CHAR
) {
    companion object {
        const val PAD_TOKEN = "<PAD>"
        const val BOS_TOKEN = "<BOS>"
        const val EOS_TOKEN = "<EOS>"
        const val UNK_TOKEN = "<UNK>"

        const val PAD_ID = 0
        const val BOS_ID = 1
        const val EOS_ID = 2
        const val UNK_ID = 3
    }

    private val tokenToId = LinkedHashMap<String, Int>()
    private val idToToken = ArrayList<String>()
    private val bpeCodec = BpeCodec()

    val vocabSize: Int
        get() = idToToken.size

    val bpeMergeCount: Int
        get() = bpeCodec.mergeCount

    init {
        resetSpecialTokens()
    }

    private fun resetSpecialTokens() {
        tokenToId.clear()
        idToToken.clear()
        addTokenInternal(PAD_TOKEN)
        addTokenInternal(BOS_TOKEN)
        addTokenInternal(EOS_TOKEN)
        addTokenInternal(UNK_TOKEN)
    }

    private fun addTokenInternal(token: String): Int {
        val existing = tokenToId[token]
        if (existing != null) return existing
        val id = idToToken.size
        tokenToId[token] = id
        idToToken.add(token)
        return id
    }

    fun getToken(id: Int): String = if (id in idToToken.indices) idToToken[id] else UNK_TOKEN

    fun getId(token: String): Int = tokenToId[token] ?: UNK_ID

    fun exportVocab(): List<String> = idToToken.toList()

    fun exportBpeMerges(): List<BpeMerge> = bpeCodec.merges.toList()

    fun loadVocab(
        newMode: TokenMode,
        vocab: List<String>,
        bpeMerges: List<BpeMerge> = emptyList()
    ) {
        mode = newMode
        bpeCodec.setMerges(bpeMerges)
        tokenToId.clear()
        idToToken.clear()
        if (vocab.size >= 4) {
            for (tok in vocab) {
                if (!tokenToId.containsKey(tok)) {
                    tokenToId[tok] = idToToken.size
                    idToToken.add(tok)
                }
            }
        } else {
            resetSpecialTokens()
        }
    }

    /**
     * Rebuilds the vocabulary from scratch from the provided text corpus.
     */
    fun buildFromText(
        text: String,
        newMode: TokenMode = mode,
        maxVocabSize: Int = 512,
        bpeMaxMerges: Int = 140
    ) {
        mode = newMode
        resetSpecialTokens()
        if (mode == TokenMode.BPE) {
            val learned = bpeCodec.train(text, numMerges = bpeMaxMerges, maxVocabSize = maxVocabSize)
            for (tok in learned) {
                if (idToToken.size >= maxVocabSize) break
                addTokenInternal(tok)
            }
            return
        }

        bpeCodec.setMerges(emptyList())
        val freq = LinkedHashMap<String, Int>()
        val rawTokens = splitRaw(text)
        for (tok in rawTokens) {
            freq[tok] = (freq[tok] ?: 0) + 1
        }
        val sorted = freq.entries.sortedWith(
            compareByDescending<Map.Entry<String, Int>> { it.value }.thenBy { it.key }
        )
        for (entry in sorted) {
            if (idToToken.size >= maxVocabSize) break
            addTokenInternal(entry.key)
        }
        if (mode == TokenMode.CHAR) {
            val essentials = "\n !?.,:;'\"-()0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
            for (ch in essentials) {
                if (idToToken.size >= maxVocabSize) break
                addTokenInternal(ch.toString())
            }
        }
    }

    /**
     * Extends existing vocabulary with any new tokens found in [text].
     * In BPE mode, optionally appends newly learned merge rules while keeping existing IDs intact.
     * Returns the number of newly added tokens.
     */
    fun extendFromText(
        text: String,
        maxVocabSize: Int = 768,
        maxNewBpeMerges: Int = 24
    ): Int {
        var added = 0
        if (mode == TokenMode.BPE) {
            val newTokens = bpeCodec.trainIncremental(
                text = text,
                existingVocab = tokenToId.keys,
                maxNewMerges = maxNewBpeMerges,
                maxVocabSize = maxVocabSize
            )
            for (tok in newTokens) {
                if (idToToken.size >= maxVocabSize) break
                if (!tokenToId.containsKey(tok)) {
                    addTokenInternal(tok)
                    added++
                }
            }
            return added
        }
        for (tok in splitRaw(text)) {
            if (idToToken.size >= maxVocabSize) break
            if (!tokenToId.containsKey(tok)) {
                addTokenInternal(tok)
                added++
            }
        }
        return added
    }

    fun splitRaw(text: String): List<String> {
        if (text.isEmpty()) return emptyList()
        return when (mode) {
            TokenMode.CHAR -> text.map { it.toString() }
            TokenMode.WORD -> tokenizeWords(text)
            TokenMode.BPE -> bpeCodec.encodeToPieces(text)
        }
    }

    private fun tokenizeWords(text: String): List<String> {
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

    fun encode(text: String, addBos: Boolean = false, addEos: Boolean = false): IntArray {
        val raw = splitRaw(text)
        val extra = (if (addBos) 1 else 0) + (if (addEos) 1 else 0)
        val out = IntArray(raw.size + extra)
        var idx = 0
        if (addBos) out[idx++] = BOS_ID
        for (tok in raw) {
            out[idx++] = tokenToId[tok] ?: UNK_ID
        }
        if (addEos) out[idx] = EOS_ID
        return out
    }

    fun decode(ids: IntArray, skipSpecial: Boolean = true): String {
        val sb = StringBuilder()
        for (id in ids) {
            if (skipSpecial && id in 0..3) continue
            sb.append(getToken(id))
        }
        return sb.toString()
    }

    fun decodeToken(id: Int): String = getToken(id)

    fun formatTokenDisplay(token: String): String = when (token) {
        " " -> "␠"
        "\n" -> "↵"
        "\r" -> "\\r"
        "\t" -> "⇥"
        else -> token.replace(" ", "␠")
    }

    fun inspect(text: String): List<TokenSpan> {
        if (text.isEmpty()) return emptyList()
        return splitRaw(text).map { tok ->
            val id = tokenToId[tok] ?: UNK_ID
            TokenSpan(
                id = id,
                display = formatTokenDisplay(tok),
                isSpecial = id == UNK_ID
            )
        }
    }

    fun copy(): PureTokenizer {
        val clone = PureTokenizer(mode)
        clone.loadVocab(mode, exportVocab(), exportBpeMerges())
        return clone
    }
}
