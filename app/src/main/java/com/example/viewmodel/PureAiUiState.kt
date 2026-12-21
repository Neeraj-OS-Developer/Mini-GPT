package com.example.viewmodel

import com.example.data.ChatMessageEntity
import com.example.data.ChatSessionSummary
import com.example.engine.AttentionInspection
import com.example.engine.BpeMerge
import com.example.engine.LrScheduleMode
import com.example.engine.ModelConfig
import com.example.engine.ModelPreset
import com.example.engine.PromptFormatMode
import com.example.engine.SamplingParams
import com.example.engine.SimilarToken
import com.example.engine.TokenMode
import com.example.engine.TokenSpan
import com.example.engine.WeightStats
import com.example.storage.AiFilePayload
import com.example.storage.RecentAiFile

enum class PureAiTab(val route: String) {
    CHAT("chat"),
    TRAIN("train"),
    BRAIN("brain")
}

enum class TrainingStatus {
    IDLE,
    RUNNING,
    PAUSED,
    COMPLETED,
    STOPPED
}

data class PendingImport(
    val fileName: String,
    val payload: AiFilePayload
)

data class PureAiUiState(
    val isBooting: Boolean = true,
    val activeTab: PureAiTab = PureAiTab.CHAT,
    val statusBanner: String? = null,
    val errorBanner: String? = null,

    // Active brain metadata
    val modelConfig: ModelConfig = ModelConfig(),
    val modelPreset: ModelPreset = ModelPreset.TINY,
    val internalStorageBytes: Long = 0L,
    val totalEpochsTrained: Int = 0,
    val lastLoss: Float = 0f,
    val lastValLoss: Float = 0f,
    val adamStep: Int = 0,
    val globalMeanAbsWeight: Float = 0f,

    // Chat state
    val sessions: List<ChatSessionSummary> = emptyList(),
    val activeSessionId: Long? = null,
    val activeMessages: List<ChatMessageEntity> = emptyList(),
    val chatInput: String = "",
    val isGenerating: Boolean = false,
    val streamingMessageId: Long? = null,
    val samplingParams: SamplingParams = SamplingParams(),
    val promptFormatMode: PromptFormatMode = PromptFormatMode.CHAT_QA,
    val contextMessagesCount: Int = 4,
    val learnFromChat: Boolean = false,
    val showSamplingPanel: Boolean = false,
    val showHistorySheet: Boolean = false,

    // Train state (Brain Lab)
    val trainingCorpus: String = "",
    val trainPreset: ModelPreset = ModelPreset.TINY,
    val trainTokenMode: TokenMode = TokenMode.CHAR,
    val bpeMaxMerges: Int = 140,
    val bpeMergeCount: Int = 0,
    val bpeMergesPreview: List<BpeMerge> = emptyList(),
    val trainEpochs: Int = 25,
    val learningRate: Float = 0.008f,
    val currentScheduledLr: Float = 0.008f,
    val lrScheduleMode: LrScheduleMode = LrScheduleMode.COSINE,
    val batchSize: Int = 4,
    val dropoutRate: Float = 0.1f,
    val trainingStatus: TrainingStatus = TrainingStatus.IDLE,
    val currentEpoch: Int = 0,
    val liveLoss: Float = 0f,
    val liveValLoss: Float = 0f,
    val lossHistory: List<Float> = emptyList(),
    val valLossHistory: List<Float> = emptyList(),
    val tokensPerSec: Float = 0f,
    val liveSampleOutput: String = "",

    // Brain & Storage visualizer + interpretability state
    val vizInput: String = "Hello PureAI transformer!",
    val vizTokens: List<TokenSpan> = emptyList(),
    val attentionInspection: AttentionInspection? = null,
    val inspectLayerIdx: Int = 0,
    val inspectHeadIdx: Int = 0,
    val selectedSimTokenId: Int? = null,
    val selectedSimTokenLabel: String = "",
    val similarTokens: List<SimilarToken> = emptyList(),
    val availableTensors: List<String> = emptyList(),
    val selectedTensorName: String = "tokEmb",
    val selectedTensorStats: WeightStats? = null,
    val recentFiles: List<RecentAiFile> = emptyList(),
    val pendingImport: PendingImport? = null
)
