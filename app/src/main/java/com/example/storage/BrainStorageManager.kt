package com.example.storage

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import com.example.engine.PureTokenizer
import com.example.engine.TransformerWeights
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream

/**
 * Audit log entry displayed in the Brain & Storage Import/Export hub.
 */
data class RecentAiFile(
    val id: String,
    val fileName: String,
    val action: String, // "Exported Brain", "Exported Dataset", "Imported Brain", "Imported Data"
    val fileType: String,
    val sizeBytes: Long,
    val timestampMs: Long,
    val summary: String
)

/**
 * Handles automatic persistence of the active PureAI brain in `context.filesDir`,
 * recent `.ai` activity tracking, and Android Storage Access Framework import/export.
 */
class BrainStorageManager(private val context: Context) {

    private val brainFile: File
        get() = File(context.filesDir, BRAIN_FILENAME)

    private val recentLogFile: File
        get() = File(context.filesDir, RECENT_LOG_FILENAME)

    fun getInternalBrainSizeBytes(): Long = if (brainFile.exists()) brainFile.length() else 0L

    fun hasSavedBrain(): Boolean = brainFile.exists() && brainFile.length() > 0L

    suspend fun saveBrainInternal(
        weights: TransformerWeights,
        tokenizer: PureTokenizer,
        meta: BrainSnapshotMeta
    ): Result<Long> = withContext(Dispatchers.IO) {
        runCatching {
            val tempFile = File(context.filesDir, "$BRAIN_FILENAME.tmp")
            val written = BufferedOutputStream(FileOutputStream(tempFile)).use { out ->
                AiFileFormat.writeFullBrain(out, weights, tokenizer, meta)
            }
            if (brainFile.exists()) brainFile.delete()
            if (!tempFile.renameTo(brainFile)) {
                tempFile.copyTo(brainFile, overwrite = true)
                tempFile.delete()
            }
            written.toLong()
        }
    }

    suspend fun loadBrainInternal(): Result<AiFilePayload.FullBrain> = withContext(Dispatchers.IO) {
        if (!brainFile.exists()) {
            return@withContext Result.failure(IllegalStateException("No saved brain found in internal storage."))
        }
        val decoded = runCatching {
            BufferedInputStream(FileInputStream(brainFile)).use { inp ->
                AiFileFormat.decode(inp).getOrThrow()
            }
        }
        decoded.mapCatching { payload ->
            payload as? AiFilePayload.FullBrain
                ?: throw IllegalStateException("Internal brain file is not a FULL_BRAIN package.")
        }
    }

    suspend fun deleteSavedBrain(): Boolean = withContext(Dispatchers.IO) {
        if (brainFile.exists()) brainFile.delete() else true
    }

    suspend fun exportFullBrainToUri(
        uri: Uri,
        weights: TransformerWeights,
        tokenizer: PureTokenizer,
        meta: BrainSnapshotMeta
    ): Result<RecentAiFile> = withContext(Dispatchers.IO) {
        runCatching {
            val outStream = context.contentResolver.openOutputStream(uri)
                ?: throw IllegalStateException("Could not open destination file for writing.")
            val size = BufferedOutputStream(outStream).use { out ->
                AiFileFormat.writeFullBrain(out, weights, tokenizer, meta)
            }
            val displayName = resolveDisplayName(uri) ?: "${meta.modelName}.ai"
            val entry = RecentAiFile(
                id = "${System.currentTimeMillis()}_exp_brain",
                fileName = displayName,
                action = "Exported Brain",
                fileType = "Full Brain",
                sizeBytes = size.toLong(),
                timestampMs = System.currentTimeMillis(),
                summary = "${weights.config.parameterCount} params • v=${weights.config.vocabSize}"
            )
            appendRecentFile(entry)
            entry
        }
    }

    suspend fun exportDatasetToUri(
        uri: Uri,
        datasetName: String,
        corpus: String
    ): Result<RecentAiFile> = withContext(Dispatchers.IO) {
        runCatching {
            val outStream = context.contentResolver.openOutputStream(uri)
                ?: throw IllegalStateException("Could not open destination file for writing.")
            val size = BufferedOutputStream(outStream).use { out ->
                AiFileFormat.writeDatasetOnly(out, datasetName, corpus)
            }
            val displayName = resolveDisplayName(uri) ?: "$datasetName.ai"
            val entry = RecentAiFile(
                id = "${System.currentTimeMillis()}_exp_data",
                fileName = displayName,
                action = "Exported Dataset",
                fileType = "Dataset Only",
                sizeBytes = size.toLong(),
                timestampMs = System.currentTimeMillis(),
                summary = "${corpus.length} chars bundled"
            )
            appendRecentFile(entry)
            entry
        }
    }

    suspend fun importAiFileFromUri(uri: Uri): Result<Pair<String, AiFilePayload>> =
        withContext(Dispatchers.IO) {
            runCatching {
                val inpStream = context.contentResolver.openInputStream(uri)
                    ?: throw IllegalStateException("Could not open selected .ai file.")
                val payload = BufferedInputStream(inpStream).use { inp ->
                    AiFileFormat.decode(inp).getOrThrow()
                }
                val name = resolveDisplayName(uri) ?: "imported_model.ai"
                name to payload
            }
        }

    suspend fun readTextFileFromUri(uri: Uri): Result<Pair<String, String>> =
        withContext(Dispatchers.IO) {
            runCatching {
                val inpStream = context.contentResolver.openInputStream(uri)
                    ?: throw IllegalStateException("Could not open selected text file.")
                val text = inpStream.bufferedReader(Charsets.UTF_8).use { it.readText() }
                val name = resolveDisplayName(uri) ?: "corpus.txt"
                name to text
            }
        }

    suspend fun recordImportActivity(
        fileName: String,
        payload: AiFilePayload,
        asAppend: Boolean
    ): RecentAiFile = withContext(Dispatchers.IO) {
        val entry = when (payload) {
            is AiFilePayload.FullBrain -> RecentAiFile(
                id = "${System.currentTimeMillis()}_imp_brain",
                fileName = fileName,
                action = if (asAppend) "Appended Training Data" else "Replaced Brain",
                fileType = "Full Brain",
                sizeBytes = payload.fileSizeBytes.toLong(),
                timestampMs = System.currentTimeMillis(),
                summary = "${payload.config.parameterCount} params • ${payload.meta.totalEpochsTrained} epochs"
            )
            is AiFilePayload.DatasetOnly -> RecentAiFile(
                id = "${System.currentTimeMillis()}_imp_data",
                fileName = fileName,
                action = "Imported Dataset",
                fileType = "Dataset Only",
                sizeBytes = payload.fileSizeBytes.toLong(),
                timestampMs = System.currentTimeMillis(),
                summary = "${payload.corpus.length} chars imported"
            )
        }
        appendRecentFile(entry)
        entry
    }

    suspend fun loadRecentFiles(): List<RecentAiFile> = withContext(Dispatchers.IO) {
        if (!recentLogFile.exists()) return@withContext emptyList()
        runCatching {
            val raw = recentLogFile.readText(Charsets.UTF_8)
            val arr = JSONArray(raw)
            val out = ArrayList<RecentAiFile>(arr.length())
            for (i in 0 until arr.length()) {
                val obj = arr.getJSONObject(i)
                out.add(
                    RecentAiFile(
                        id = obj.getString("id"),
                        fileName = obj.getString("fileName"),
                        action = obj.getString("action"),
                        fileType = obj.getString("fileType"),
                        sizeBytes = obj.getLong("sizeBytes"),
                        timestampMs = obj.getLong("timestampMs"),
                        summary = obj.getString("summary")
                    )
                )
            }
            out
        }.getOrDefault(emptyList())
    }

    private fun appendRecentFile(entry: RecentAiFile) {
        val existing = runCatching {
            if (!recentLogFile.exists()) mutableListOf()
            else {
                val arr = JSONArray(recentLogFile.readText(Charsets.UTF_8))
                MutableList(arr.length()) { arr.getJSONObject(it) }
            }
        }.getOrDefault(mutableListOf())

        val newObj = JSONObject().apply {
            put("id", entry.id)
            put("fileName", entry.fileName)
            put("action", entry.action)
            put("fileType", entry.fileType)
            put("sizeBytes", entry.sizeBytes)
            put("timestampMs", entry.timestampMs)
            put("summary", entry.summary)
        }
        existing.add(0, newObj)
        val trimmed = JSONArray()
        existing.take(20).forEach { trimmed.put(it) }
        recentLogFile.writeText(trimmed.toString(), Charsets.UTF_8)
    }

    suspend fun clearRecentFiles() = withContext(Dispatchers.IO) {
        if (recentLogFile.exists()) recentLogFile.delete()
    }

    private fun resolveDisplayName(uri: Uri): String? {
        return runCatching {
            context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
                ?.use { cursor ->
                    if (cursor.moveToFirst()) {
                        val idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                        if (idx >= 0) cursor.getString(idx) else null
                    } else null
                }
        }.getOrNull()
    }

    companion object {
        const val BRAIN_FILENAME = "pureai_brain.ai"
        const val RECENT_LOG_FILENAME = "pureai_recent_files.json"
    }
}
