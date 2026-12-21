package com.example.storage

import com.example.engine.BpeMerge
import com.example.engine.ModelConfig
import com.example.engine.PureTokenizer
import com.example.engine.TokenMode
import com.example.engine.TransformerWeights
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.InputStream
import java.io.OutputStream
import java.util.zip.CRC32

/**
 * Type of package contained inside a custom `.ai` file.
 */
enum class AiFileType(val code: Byte, val label: String) {
    FULL_BRAIN(1, "Full Brain"),
    DATASET_ONLY(2, "Dataset Only");

    companion object {
        fun fromCode(code: Byte): AiFileType? = entries.firstOrNull { it.code == code }
    }
}

/**
 * Metadata and training stats bundled inside a full brain `.ai` file.
 */
data class BrainSnapshotMeta(
    val modelName: String,
    val savedAtMs: Long,
    val totalEpochsTrained: Int,
    val lastLoss: Float,
    val lossHistory: List<Float>,
    val trainingCorpus: String,
    val lastValLoss: Float = 0f,
    val valLossHistory: List<Float> = emptyList()
)

/**
 * Decoded payload returned after verifying a `.ai` file's header, version, and CRC32 checksum.
 */
sealed class AiFilePayload {
    data class FullBrain(
        val config: ModelConfig,
        val tokenizer: PureTokenizer,
        val weights: TransformerWeights,
        val meta: BrainSnapshotMeta,
        val fileSizeBytes: Int
    ) : AiFilePayload()

    data class DatasetOnly(
        val datasetName: String,
        val savedAtMs: Long,
        val corpus: String,
        val fileSizeBytes: Int
    ) : AiFilePayload()
}

/**
 * Custom binary `.ai` package serializer/deserializer with magic header,
 * format versioning (writes v2, reads v1 & v2), bounds checking, and CRC32 integrity checks.
 */
object AiFileFormat {
    private val MAGIC = "PUREAI01".toByteArray(Charsets.US_ASCII)
    const val FORMAT_VERSION = 2
    private const val MAX_PAYLOAD_BYTES = 128 * 1024 * 1024

    fun encodeFullBrain(
        weights: TransformerWeights,
        tokenizer: PureTokenizer,
        meta: BrainSnapshotMeta
    ): ByteArray {
        val payloadOut = ByteArrayOutputStream()
        DataOutputStream(payloadOut).use { dos ->
            val cfg = weights.config
            dos.writeUTF(cfg.name)
            dos.writeInt(cfg.embedDim)
            dos.writeInt(cfg.numHeads)
            dos.writeInt(cfg.numLayers)
            dos.writeInt(cfg.seqLen)
            dos.writeInt(cfg.hiddenDim)
            dos.writeInt(cfg.vocabSize)
            dos.writeByte(cfg.tokenMode.ordinal)

            dos.writeInt(weights.adamStep)
            dos.writeLong(meta.savedAtMs)
            dos.writeInt(meta.totalEpochsTrained)
            dos.writeFloat(meta.lastLoss)

            val history = meta.lossHistory.takeLast(500)
            dos.writeInt(history.size)
            for (l in history) dos.writeFloat(l)

            writeLargeString(dos, meta.trainingCorpus)

            val vocab = tokenizer.exportVocab()
            dos.writeByte(tokenizer.mode.ordinal)
            dos.writeInt(vocab.size)
            for (tok in vocab) dos.writeUTF(tok)

            val tensors = weights.allTensors()
            dos.writeInt(tensors.size)
            for (t in tensors) {
                dos.writeUTF(t.name)
                dos.writeInt(t.rows)
                dos.writeInt(t.cols)
                dos.writeInt(t.data.size)
                for (v in t.data) dos.writeFloat(v)
                for (v in t.m) dos.writeFloat(v)
                for (v in t.v) dos.writeFloat(v)
            }

            // Format v2 extension: validation loss history & BPE merge table
            dos.writeFloat(meta.lastValLoss)
            val valHist = meta.valLossHistory.takeLast(500)
            dos.writeInt(valHist.size)
            for (l in valHist) dos.writeFloat(l)

            val merges = tokenizer.exportBpeMerges()
            dos.writeInt(merges.size)
            for (m in merges) {
                dos.writeUTF(m.left)
                dos.writeUTF(m.right)
            }
            dos.flush()
        }
        return wrapWithHeader(AiFileType.FULL_BRAIN, payloadOut.toByteArray())
    }

    fun encodeDatasetOnly(
        datasetName: String,
        corpus: String,
        savedAtMs: Long = System.currentTimeMillis()
    ): ByteArray {
        val payloadOut = ByteArrayOutputStream()
        DataOutputStream(payloadOut).use { dos ->
            dos.writeUTF(datasetName)
            dos.writeLong(savedAtMs)
            writeLargeString(dos, corpus)
            dos.flush()
        }
        return wrapWithHeader(AiFileType.DATASET_ONLY, payloadOut.toByteArray())
    }

    fun writeFullBrain(
        output: OutputStream,
        weights: TransformerWeights,
        tokenizer: PureTokenizer,
        meta: BrainSnapshotMeta
    ): Int {
        val bytes = encodeFullBrain(weights, tokenizer, meta)
        output.write(bytes)
        output.flush()
        return bytes.size
    }

    fun writeDatasetOnly(
        output: OutputStream,
        datasetName: String,
        corpus: String
    ): Int {
        val bytes = encodeDatasetOnly(datasetName, corpus)
        output.write(bytes)
        output.flush()
        return bytes.size
    }

    fun decode(input: InputStream): Result<AiFilePayload> = runCatching {
        val dis = DataInputStream(input)
        val header = ByteArray(MAGIC.size)
        dis.readFully(header)
        if (!header.contentEquals(MAGIC)) {
            throw IllegalArgumentException("Invalid .ai file header (expected PUREAI01).")
        }
        val version = dis.readInt()
        if (version != 1 && version != FORMAT_VERSION) {
            throw IllegalArgumentException("Unsupported .ai format version: $version (expected 1 or $FORMAT_VERSION).")
        }
        val typeCode = dis.readByte()
        val fileType = AiFileType.fromCode(typeCode)
            ?: throw IllegalArgumentException("Unknown .ai package type code: $typeCode.")
        val expectedCrc = dis.readLong()
        val payloadLen = dis.readInt()
        if (payloadLen <= 0 || payloadLen > MAX_PAYLOAD_BYTES) {
            throw IllegalArgumentException("Invalid .ai payload length: $payloadLen bytes.")
        }
        val payload = ByteArray(payloadLen)
        dis.readFully(payload)

        val crc = CRC32()
        crc.update(payload)
        if (crc.value != expectedCrc) {
            throw IllegalArgumentException("Integrity check failed (CRC32 mismatch). File may be corrupted.")
        }

        val totalSize = MAGIC.size + 4 + 1 + 8 + 4 + payloadLen
        val pIn = DataInputStream(ByteArrayInputStream(payload))
        when (fileType) {
            AiFileType.FULL_BRAIN -> decodeFullBrainPayload(pIn, totalSize, version)
            AiFileType.DATASET_ONLY -> decodeDatasetPayload(pIn, totalSize)
        }
    }

    private fun decodeFullBrainPayload(
        dis: DataInputStream,
        totalSize: Int,
        version: Int
    ): AiFilePayload.FullBrain {
        val name = dis.readUTF()
        val embedDim = dis.readInt()
        val numHeads = dis.readInt()
        val numLayers = dis.readInt()
        val seqLen = dis.readInt()
        val hiddenDim = dis.readInt()
        val vocabSize = dis.readInt()
        val modeIdx = dis.readByte().toInt().coerceIn(0, TokenMode.entries.lastIndex)
        val tokenMode = TokenMode.entries[modeIdx]

        val cfg = ModelConfig(
            name = name,
            embedDim = embedDim,
            numHeads = numHeads,
            numLayers = numLayers,
            seqLen = seqLen,
            hiddenDim = hiddenDim,
            vocabSize = vocabSize,
            tokenMode = tokenMode
        )

        val adamStep = dis.readInt()
        val savedAtMs = dis.readLong()
        val totalEpochs = dis.readInt()
        val lastLoss = dis.readFloat()

        val histCount = dis.readInt().coerceIn(0, 5000)
        val history = ArrayList<Float>(histCount)
        repeat(histCount) { history.add(dis.readFloat()) }

        val corpus = readLargeString(dis)

        val tokModeIdx = dis.readByte().toInt().coerceIn(0, TokenMode.entries.lastIndex)
        val tokMode = TokenMode.entries[tokModeIdx]
        val vCount = dis.readInt()
        if (vCount < 4 || vCount > 50_000) {
            throw IllegalArgumentException("Invalid vocabulary size: $vCount.")
        }
        val vocab = ArrayList<String>(vCount)
        repeat(vCount) { vocab.add(dis.readUTF()) }

        val weights = TransformerWeights(cfg)
        weights.adamStep = adamStep
        val expectedTensors = weights.allTensors()
        val tensorCount = dis.readInt()
        if (tensorCount != expectedTensors.size) {
            throw IllegalArgumentException("Tensor count mismatch: got $tensorCount, expected ${expectedTensors.size}.")
        }

        val byName = expectedTensors.associateBy { it.name }
        repeat(tensorCount) {
            val tName = dis.readUTF()
            val rows = dis.readInt()
            val cols = dis.readInt()
            val size = dis.readInt()
            val target = byName[tName]
                ?: throw IllegalArgumentException("Unexpected tensor '$tName' in .ai package.")
            if (target.rows != rows || target.cols != cols || target.size != size) {
                throw IllegalArgumentException("Shape mismatch for tensor '$tName'.")
            }
            for (i in 0 until size) target.data[i] = dis.readFloat()
            for (i in 0 until size) target.m[i] = dis.readFloat()
            for (i in 0 until size) target.v[i] = dis.readFloat()
            target.zeroGrad()
        }

        var lastValLoss = 0f
        val valHistory = ArrayList<Float>()
        val bpeMerges = ArrayList<BpeMerge>()

        if (version >= 2) {
            lastValLoss = dis.readFloat()
            val vHistCount = dis.readInt().coerceIn(0, 5000)
            repeat(vHistCount) { valHistory.add(dis.readFloat()) }
            val mergeCount = dis.readInt().coerceIn(0, 20_000)
            repeat(mergeCount) {
                bpeMerges.add(BpeMerge(dis.readUTF(), dis.readUTF()))
            }
        }

        val tokenizer = PureTokenizer(tokMode).apply { loadVocab(tokMode, vocab, bpeMerges) }

        return AiFilePayload.FullBrain(
            config = cfg,
            tokenizer = tokenizer,
            weights = weights,
            meta = BrainSnapshotMeta(
                modelName = name,
                savedAtMs = savedAtMs,
                totalEpochsTrained = totalEpochs,
                lastLoss = lastLoss,
                lossHistory = history,
                trainingCorpus = corpus,
                lastValLoss = lastValLoss,
                valLossHistory = valHistory
            ),
            fileSizeBytes = totalSize
        )
    }

    private fun decodeDatasetPayload(dis: DataInputStream, totalSize: Int): AiFilePayload.DatasetOnly {
        val datasetName = dis.readUTF()
        val savedAtMs = dis.readLong()
        val corpus = readLargeString(dis)
        return AiFilePayload.DatasetOnly(
            datasetName = datasetName,
            savedAtMs = savedAtMs,
            corpus = corpus,
            fileSizeBytes = totalSize
        )
    }

    private fun wrapWithHeader(type: AiFileType, payload: ByteArray): ByteArray {
        val crc = CRC32()
        crc.update(payload)
        val out = ByteArrayOutputStream(MAGIC.size + 17 + payload.size)
        DataOutputStream(out).use { dos ->
            dos.write(MAGIC)
            dos.writeInt(FORMAT_VERSION)
            dos.writeByte(type.code.toInt())
            dos.writeLong(crc.value)
            dos.writeInt(payload.size)
            dos.write(payload)
            dos.flush()
        }
        return out.toByteArray()
    }

    private fun writeLargeString(dos: DataOutputStream, text: String) {
        val bytes = text.toByteArray(Charsets.UTF_8)
        dos.writeInt(bytes.size)
        dos.write(bytes)
    }

    private fun readLargeString(dis: DataInputStream): String {
        val len = dis.readInt()
        if (len < 0 || len > MAX_PAYLOAD_BYTES) {
            throw IllegalArgumentException("Invalid string length: $len.")
        }
        val bytes = ByteArray(len)
        dis.readFully(bytes)
        return String(bytes, Charsets.UTF_8)
    }
}
