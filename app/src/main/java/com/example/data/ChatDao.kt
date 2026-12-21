package com.example.data

import androidx.room.Dao
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.Query
import kotlinx.coroutines.flow.Flow

@Dao
interface ChatDao {
    @Query(
        """
        SELECT s.id, s.title, s.updatedAt,
               COUNT(m.id) AS messageCount,
               COALESCE((SELECT content FROM chat_messages WHERE sessionId = s.id ORDER BY timestamp DESC, id DESC LIMIT 1), '') AS preview
        FROM chat_sessions s
        LEFT JOIN chat_messages m ON m.sessionId = s.id
        GROUP BY s.id
        ORDER BY s.updatedAt DESC
        """
    )
    fun observeSessionSummaries(): Flow<List<ChatSessionSummary>>

    @Query("SELECT * FROM chat_messages WHERE sessionId = :sessionId ORDER BY timestamp ASC, id ASC")
    fun observeMessages(sessionId: Long): Flow<List<ChatMessageEntity>>

    @Query("SELECT * FROM chat_messages WHERE sessionId = :sessionId ORDER BY timestamp ASC, id ASC")
    suspend fun getMessagesOnce(sessionId: Long): List<ChatMessageEntity>

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insertSession(session: ChatSessionEntity): Long

    @Query("UPDATE chat_sessions SET title = :title, updatedAt = :updatedAt WHERE id = :sessionId")
    suspend fun updateSessionHeader(sessionId: Long, title: String, updatedAt: Long)

    @Query("UPDATE chat_sessions SET updatedAt = :updatedAt WHERE id = :sessionId")
    suspend fun touchSession(sessionId: Long, updatedAt: Long)

    @Query("DELETE FROM chat_sessions WHERE id = :sessionId")
    suspend fun deleteSession(sessionId: Long)

    @Query("DELETE FROM chat_sessions")
    suspend fun clearAllSessions()

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insertMessage(message: ChatMessageEntity): Long

    @Query("UPDATE chat_messages SET content = :content, tokenCount = :tokenCount, tokPerSec = :tokPerSec, latencyMs = :latencyMs WHERE id = :messageId")
    suspend fun updateMessageContent(
        messageId: Long,
        content: String,
        tokenCount: Int,
        tokPerSec: Float,
        latencyMs: Long
    )

    @Query("DELETE FROM chat_messages WHERE id = :messageId")
    suspend fun deleteMessageById(messageId: Long)
}
