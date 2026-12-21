package com.example.data

import kotlinx.coroutines.flow.Flow

/**
 * Repository mediating access to the local Room chat database.
 */
class ChatRepository(private val chatDao: ChatDao) {

    val sessions: Flow<List<ChatSessionSummary>> = chatDao.observeSessionSummaries()

    fun observeMessages(sessionId: Long): Flow<List<ChatMessageEntity>> =
        chatDao.observeMessages(sessionId)

    suspend fun getMessagesOnce(sessionId: Long): List<ChatMessageEntity> =
        chatDao.getMessagesOnce(sessionId)

    suspend fun createSession(title: String = "New Thread"): Long {
        val now = System.currentTimeMillis()
        return chatDao.insertSession(
            ChatSessionEntity(title = title, createdAt = now, updatedAt = now)
        )
    }

    suspend fun updateSessionHeader(sessionId: Long, title: String) {
        chatDao.updateSessionHeader(sessionId, title.take(42), System.currentTimeMillis())
    }

    suspend fun deleteSession(sessionId: Long) {
        chatDao.deleteSession(sessionId)
    }

    suspend fun clearAllSessions() {
        chatDao.clearAllSessions()
    }

    suspend fun addMessage(
        sessionId: Long,
        role: String,
        content: String,
        tokenCount: Int
    ): Long {
        val now = System.currentTimeMillis()
        val id = chatDao.insertMessage(
            ChatMessageEntity(
                sessionId = sessionId,
                role = role,
                content = content,
                timestamp = now,
                tokenCount = tokenCount
            )
        )
        chatDao.touchSession(sessionId, now)
        return id
    }

    suspend fun updateMessage(
        messageId: Long,
        content: String,
        tokenCount: Int,
        tokPerSec: Float = 0f,
        latencyMs: Long = 0L
    ) {
        chatDao.updateMessageContent(messageId, content, tokenCount, tokPerSec, latencyMs)
    }

    suspend fun deleteMessage(messageId: Long) {
        chatDao.deleteMessageById(messageId)
    }
}
