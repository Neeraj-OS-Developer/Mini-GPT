package com.example.viewmodel

import android.app.Application
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.example.data.ChatRepository
import com.example.data.PureAiDatabase
import com.example.engine.LrScheduleMode
import com.example.engine.ModelPreset
import com.example.engine.PromptFormatMode
import com.example.engine.PureTokenizer
import com.example.engine.SamplingParams
import com.example.engine.StarterCorpus
import com.example.engine.TokenMode
import com.example.engine.TransformerEngine
import com.example.engine.TransformerWeights
import com.example.engine.computeScheduledLr
import com.example.storage.AiFilePayload
import com.example.storage.BrainSnapshotMeta
import com.example.storage.BrainStorageManager
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Locale
import kotlin.math.max
import kotlin.random.Random

class PureAiViewModel(application: Application) : AndroidViewModel(application) {

    private val database = PureAiDatabase.getInstance(application)
    private val chatRepository = ChatRepository(database.chatDao())
    private val storageManager = BrainStorageManager(application)

    private lateinit var engine: TransformerEngine

    private val _uiState = MutableStateFlow(PureAiUiState(trainingCorpus = StarterCorpus.DEFAULT_CORPUS))
    val uiState: StateFlow<PureAiUiState> = _uiState.asStateFlow()

    private var messagesJob: Job? = null
    private var generationJob: Job? = null
    private var trainingJob: Job? = null

    @Volatile
    private var isTrainingPaused = false

    @Volatile
    private var stopTrainingRequested = false

    init {
        observeSessions()
        bootstrapEngine()
    }

    private fun observeSessions() {
        viewModelScope.launch {
            chatRepository.sessions.collectLatest { list ->
                _uiState.update { it.copy(sessions = list) }
                if (_uiState.value.activeSessionId == null && list.isNotEmpty()) {
                    selectSession(list.first().id)
                }
            }
        }
    }

    private fun bootstrapEngine() {
        viewModelScope.launch(Dispatchers.Default) {
            val loaded = storageManager.loadBrainInternal()
            val recent = storageManager.loadRecentFiles()
            if (loaded.isSuccess) {
                val brain = loaded.getOrThrow()
                engine = TransformerEngine(brain.weights, brain.tokenizer)
                _uiState.update {
                    it.copy(
                        isBooting = false,
                        trainingCorpus = brain.meta.trainingCorpus.ifBlank { StarterCorpus.DEFAULT_CORPUS },
                        trainPreset = ModelPreset.fromConfig(brain.config),
                        trainTokenMode = brain.tokenizer.mode,
                        totalEpochsTrained = brain.meta.totalEpochsTrained,
                        lastLoss = brain.meta.lastLoss,
                        liveLoss = brain.meta.lastLoss,
                        lastValLoss = brain.meta.lastValLoss,
                        liveValLoss = brain.meta.lastValLoss,
                        lossHistory = brain.meta.lossHistory,
                        valLossHistory = brain.meta.valLossHistory,
                        recentFiles = recent,
                        statusBanner = "Loaded saved brain from internal storage"
                    )
                }
            } else {
                val starter = StarterCorpus.DEFAULT_CORPUS
                val tokenizer = PureTokenizer(TokenMode.CHAR).apply {
                    buildFromText(starter, TokenMode.CHAR)
                }
                val config = ModelPreset.TINY.toConfig(tokenizer.vocabSize, TokenMode.CHAR)
                val weights = TransformerWeights(config).apply { initializeRandom(42L) }
                engine = TransformerEngine(weights, tokenizer)

                val allPairs = engine.buildTrainingPairs(starter, stride = 12)
                val splitIdx = if (allPairs.size >= 4) (allPairs.size * 0.85f).toInt().coerceAtLeast(1) else allPairs.size
                val trainPairs = allPairs.take(splitIdx)
                val valPairs = if (splitIdx < allPairs.size) allPairs.drop(splitIdx) else emptyList()

                var lastL = 0f
                var lastV = 0f
                val warmHistory = ArrayList<Float>()
                val warmValHistory = ArrayList<Float>()
                if (trainPairs.isNotEmpty()) {
                    repeat(10) {
                        val shuffled = trainPairs.shuffled(Random(42L + it))
                        var sum = 0f
                        var count = 0
                        for (chunk in shuffled.chunked(4)) {
                            sum += engine.trainStepBatch(chunk, learningRate = 0.012f)
                            count++
                        }
                        lastL = if (count > 0) sum / count else lastL
                        warmHistory.add(lastL)
                        if (valPairs.isNotEmpty()) {
                            lastV = engine.computeLossOnly(valPairs)
                            warmValHistory.add(lastV)
                        }
                    }
                }
                val sample = engine.generateSample(
                    "User: hello\nAI:",
                    SamplingParams(temperature = 0.5f, topK = 10, maxNewTokens = 48, repetitionPenalty = 1.15f),
                    stopStrings = listOf("\nUser:", "\n\n")
                )
                saveBrainSnapshot(
                    totalEpochs = warmHistory.size,
                    lastLoss = lastL,
                    lossHistory = warmHistory,
                    lastValLoss = lastV,
                    valLossHistory = warmValHistory,
                    corpus = starter
                )
                _uiState.update {
                    it.copy(
                        isBooting = false,
                        trainingCorpus = starter,
                        trainPreset = ModelPreset.TINY,
                        trainTokenMode = TokenMode.CHAR,
                        totalEpochsTrained = warmHistory.size,
                        lastLoss = lastL,
                        liveLoss = lastL,
                        lastValLoss = lastV,
                        liveValLoss = lastV,
                        lossHistory = warmHistory,
                        valLossHistory = warmValHistory,
                        liveSampleOutput = sample,
                        recentFiles = recent,
                        statusBanner = "Initialized starter PureAI brain"
                    )
                }
            }
            refreshEngineMetrics()

            val existing = _uiState.value.sessions
            if (existing.isEmpty()) {
                val id = chatRepository.createSession("PureAI Session 1")
                selectSession(id)
            } else if (_uiState.value.activeSessionId == null) {
                selectSession(existing.first().id)
            }
        }
    }

    private fun refreshEngineMetrics() {
        if (!::engine.isInitialized) return
        val cfg = engine.weights.config
        val tensorNames = engine.weights.allTensors().map { it.name }
        val currentVizInput = _uiState.value.vizInput
        val selectedName = if (_uiState.value.selectedTensorName in tensorNames) {
            _uiState.value.selectedTensorName
        } else {
            tensorNames.firstOrNull() ?: "tokEmb"
        }
        val stats = engine.weights.getTensorByName(selectedName)?.computeStats(16)
        val inspection = engine.inspectForward(currentVizInput, topK = 5)
        val tokens = engine.tokenizer.inspect(currentVizInput)
        val safeLayer = _uiState.value.inspectLayerIdx.coerceIn(0, (cfg.numLayers - 1).coerceAtLeast(0))
        val safeHead = _uiState.value.inspectHeadIdx.coerceIn(0, (cfg.numHeads - 1).coerceAtLeast(0))

        val simTokenId = _uiState.value.selectedSimTokenId?.takeIf { it in 0 until cfg.vocabSize }
            ?: tokens.firstOrNull { !it.isSpecial }?.id
            ?: tokens.firstOrNull()?.id
        val simLabel = simTokenId?.let { engine.tokenizer.formatTokenDisplay(engine.tokenizer.getToken(it)) } ?: ""
        val simNeighbors = simTokenId?.let { engine.findNearestTokens(it, topK = 6) } ?: emptyList()

        val sizeBytes = storageManager.getInternalBrainSizeBytes()
        val meanAbs = engine.weights.getGlobalNormSummary()
        _uiState.update {
            it.copy(
                modelConfig = cfg,
                modelPreset = ModelPreset.fromConfig(cfg),
                internalStorageBytes = sizeBytes,
                adamStep = engine.weights.adamStep,
                globalMeanAbsWeight = meanAbs,
                availableTensors = tensorNames,
                selectedTensorName = selectedName,
                selectedTensorStats = stats,
                bpeMergeCount = engine.tokenizer.bpeMergeCount,
                bpeMergesPreview = engine.tokenizer.exportBpeMerges().take(24),
                vizTokens = tokens,
                attentionInspection = inspection,
                inspectLayerIdx = safeLayer,
                inspectHeadIdx = safeHead,
                selectedSimTokenId = simTokenId,
                selectedSimTokenLabel = simLabel,
                similarTokens = simNeighbors
            )
        }
    }

    private suspend fun saveBrainSnapshot(
        totalEpochs: Int = _uiState.value.totalEpochsTrained,
        lastLoss: Float = _uiState.value.lastLoss,
        lossHistory: List<Float> = _uiState.value.lossHistory,
        lastValLoss: Float = _uiState.value.lastValLoss,
        valLossHistory: List<Float> = _uiState.value.valLossHistory,
        corpus: String = _uiState.value.trainingCorpus
    ): Result<Long> {
        val meta = BrainSnapshotMeta(
            modelName = engine.weights.config.name,
            savedAtMs = System.currentTimeMillis(),
            totalEpochsTrained = totalEpochs,
            lastLoss = lastLoss,
            lossHistory = lossHistory,
            trainingCorpus = corpus,
            lastValLoss = lastValLoss,
            valLossHistory = valLossHistory
        )
        return storageManager.saveBrainInternal(engine.weights, engine.tokenizer, meta)
    }

    fun selectTab(tab: PureAiTab) {
        _uiState.update { it.copy(activeTab = tab) }
        if (tab == PureAiTab.BRAIN) {
            refreshEngineMetrics()
        }
    }

    fun clearBanners() {
        _uiState.update { it.copy(statusBanner = null, errorBanner = null) }
    }

    // -------------------------------------------------------------------------
    // Chat Session Management & KV-Cached Streaming Generation
    // -------------------------------------------------------------------------

    fun toggleHistorySheet(show: Boolean) {
        _uiState.update { it.copy(showHistorySheet = show) }
    }

    fun toggleSamplingPanel() {
        _uiState.update { it.copy(showSamplingPanel = !it.showSamplingPanel) }
    }

    fun toggleLearnFromChat(enabled: Boolean) {
        _uiState.update { it.copy(learnFromChat = enabled) }
    }

    fun setPromptFormatMode(mode: PromptFormatMode) {
        _uiState.update { it.copy(promptFormatMode = mode) }
    }

    fun updateSamplingParams(transform: (SamplingParams) -> SamplingParams) {
        _uiState.update { it.copy(samplingParams = transform(it.samplingParams)) }
    }

    fun updateContextWindow(count: Int) {
        _uiState.update { it.copy(contextMessagesCount = count.coerceIn(1, 10)) }
    }

    fun onChatInputChanged(text: String) {
        _uiState.update { it.copy(chatInput = text) }
    }

    fun createNewSession() {
        viewModelScope.launch {
            stopGeneration()
            val num = _uiState.value.sessions.size + 1
            val id = chatRepository.createSession("Chat Thread #$num")
            selectSession(id)
            _uiState.update { it.copy(showHistorySheet = false) }
        }
    }

    fun selectSession(sessionId: Long) {
        messagesJob?.cancel()
        _uiState.update { it.copy(activeSessionId = sessionId, showHistorySheet = false) }
        messagesJob = viewModelScope.launch {
            chatRepository.observeMessages(sessionId).collectLatest { msgs ->
                _uiState.update { it.copy(activeMessages = msgs) }
            }
        }
    }

    fun deleteSession(sessionId: Long) {
        viewModelScope.launch {
            if (_uiState.value.activeSessionId == sessionId) {
                stopGeneration()
            }
            chatRepository.deleteSession(sessionId)
            val remaining = _uiState.value.sessions.filter { it.id != sessionId }
            if (_uiState.value.activeSessionId == sessionId) {
                if (remaining.isNotEmpty()) {
                    selectSession(remaining.first().id)
                } else {
                    val newId = chatRepository.createSession("PureAI Session 1")
                    selectSession(newId)
                }
            }
            _uiState.update { it.copy(statusBanner = "Chat thread deleted") }
        }
    }

    fun clearAllChats() {
        viewModelScope.launch {
            stopGeneration()
            chatRepository.clearAllSessions()
            val newId = chatRepository.createSession("PureAI Session 1")
            selectSession(newId)
            _uiState.update {
                it.copy(
                    showHistorySheet = false,
                    statusBanner = "Cleared all chat history (AI weights preserved)"
                )
            }
        }
    }

    fun deleteMessage(messageId: Long) {
        viewModelScope.launch {
            chatRepository.deleteMessage(messageId)
        }
    }

    fun addMessageToTraining(text: String) {
        val cleaned = text.trim()
        if (cleaned.isEmpty()) return
        _uiState.update {
            val sep = if (it.trainingCorpus.isBlank()) "" else "\n"
            it.copy(
                trainingCorpus = it.trainingCorpus + sep + cleaned,
                statusBanner = "Added message to Brain Lab training corpus"
            )
        }
    }

    fun sendMessage() {
        if (!::engine.isInitialized) return
        val prompt = _uiState.value.chatInput.trim()
        if (prompt.isEmpty() || _uiState.value.isGenerating) return

        viewModelScope.launch {
            val sessionId = _uiState.value.activeSessionId ?: chatRepository.createSession(prompt.take(30))
            val currentMessages = _uiState.value.activeMessages
            if (currentMessages.isEmpty()) {
                val title = prompt.replace("\n", " ").take(32)
                chatRepository.updateSessionHeader(sessionId, title)
            }
            val promptTokens = engine.tokenizer.encode(prompt).size
            chatRepository.addMessage(sessionId, "user", prompt, promptTokens)
            _uiState.update { it.copy(chatInput = "") }

            if (_uiState.value.learnFromChat) {
                val prefix = if (_uiState.value.promptFormatMode == PromptFormatMode.CHAT_QA) "User: " else ""
                addMessageToTraining("$prefix$prompt")
            }

            runGeneration(sessionId)
        }
    }

    fun regenerateLastAssistant(messageId: Long) {
        if (!::engine.isInitialized || _uiState.value.isGenerating) return
        val sessionId = _uiState.value.activeSessionId ?: return
        viewModelScope.launch {
            chatRepository.deleteMessage(messageId)
            delay(40)
            runGeneration(sessionId)
        }
    }

    fun stopGeneration() {
        generationJob?.cancel()
        generationJob = null
        _uiState.update { it.copy(isGenerating = false, streamingMessageId = null) }
    }

    private fun runGeneration(sessionId: Long) {
        if (_uiState.value.trainingStatus == TrainingStatus.RUNNING) {
            _uiState.update { it.copy(errorBanner = "Pause or stop Brain Lab training before chatting.") }
            return
        }
        generationJob?.cancel()
        generationJob = viewModelScope.launch {
            val history = chatRepository.getMessagesOnce(sessionId)
            val formatMode = _uiState.value.promptFormatMode
            val ctxCount = _uiState.value.contextMessagesCount
            val recent = history.takeLast(ctxCount)

            val formattedPrompt = when (formatMode) {
                PromptFormatMode.CHAT_QA -> buildString {
                    for (msg in recent) {
                        if (msg.role == "user") {
                            append("User: ").append(msg.content).append('\n')
                        } else {
                            append("AI: ").append(msg.content).append('\n')
                        }
                    }
                    append("AI:")
                }
                PromptFormatMode.RAW_COMPLETION -> recent.lastOrNull { it.role == "user" }?.content ?: ""
            }

            val assistantMsgId = chatRepository.addMessage(sessionId, "assistant", "", 0)
            _uiState.update { it.copy(isGenerating = true, streamingMessageId = assistantMsgId) }

            val params = _uiState.value.samplingParams
            val rng = Random(System.nanoTime())
            val sb = StringBuilder()
            val stopMarkers = if (formatMode == PromptFormatMode.CHAT_QA) {
                listOf("\nUser:", "\n\nUser:", "<EOS>")
            } else {
                listOf("<EOS>")
            }

            var generatedCount = 0
            val startNs = System.nanoTime()
            var finalTokPerSec = 0f
            var finalLatencyMs = 0L

            try {
                withContext(Dispatchers.Default) {
                    val fullCtx = engine.tokenizer.encode(formattedPrompt, addBos = true, addEos = false).toMutableList()
                    val kvCache = engine.createKvCache()
                    var logits = engine.prefillKvCache(fullCtx.toIntArray(), kvCache)
                    val recentGenerated = ArrayList<Int>()
                    var lastEmitNs = 0L

                    for (step in 0 until params.maxNewTokens) {
                        if (!isActive) break
                        val nextId = engine.sampleNextToken(
                            logits = logits,
                            params = params,
                            rng = rng,
                            recentTokenIds = recentGenerated.takeLast(28)
                        )
                        if (nextId == PureTokenizer.EOS_ID) break

                        recentGenerated.add(nextId)
                        fullCtx.add(nextId)
                        generatedCount++
                        sb.append(engine.tokenizer.decodeToken(nextId))

                        val raw = sb.toString()
                        val hitStop = stopMarkers.firstOrNull { raw.contains(it) }
                        val cleaned = if (hitStop != null) raw.substringBefore(hitStop).trim() else raw.trimStart()

                        val nowNs = System.nanoTime()
                        val elapsedSec = max((nowNs - startNs) / 1_000_000_000f, 0.001f)
                        finalTokPerSec = generatedCount / elapsedSec
                        finalLatencyMs = (nowNs - startNs) / 1_000_000L

                        // Throttle Room writes slightly during fast KV-cache streaming for buttery UI
                        if (hitStop != null || step == 0 || (nowNs - lastEmitNs) > 36_000_000L) {
                            chatRepository.updateMessage(
                                assistantMsgId,
                                cleaned,
                                generatedCount,
                                finalTokPerSec,
                                finalLatencyMs
                            )
                            lastEmitNs = nowNs
                        }

                        if (hitStop != null) break

                        logits = if (kvCache.length < engine.weights.config.seqLen) {
                            engine.decodeTokenCached(nextId, kvCache)
                        } else {
                            engine.prefillKvCache(fullCtx.toIntArray(), kvCache)
                        }
                    }
                }
                val finalContent = sb.toString().let { raw ->
                    val hit = stopMarkers.firstOrNull { raw.contains(it) }
                    if (hit != null) raw.substringBefore(hit).trim() else raw.trim()
                }.ifEmpty { "…" }
                val totalMs = max((System.nanoTime() - startNs) / 1_000_000L, 1L)
                finalLatencyMs = totalMs
                finalTokPerSec = if (generatedCount > 0) generatedCount / (totalMs / 1000f) else 0f
                chatRepository.updateMessage(assistantMsgId, finalContent, generatedCount, finalTokPerSec, finalLatencyMs)
                if (_uiState.value.learnFromChat && finalContent != "…") {
                    val prefix = if (formatMode == PromptFormatMode.CHAT_QA) "AI: " else ""
                    addMessageToTraining("$prefix$finalContent\n")
                }
            } finally {
                _uiState.update { it.copy(isGenerating = false, streamingMessageId = null) }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Brain Lab (Training with Cosine LR, Val Split, Batch Size & Dropout)
    // -------------------------------------------------------------------------

    fun onCorpusChanged(text: String) {
        _uiState.update { it.copy(trainingCorpus = text) }
    }

    fun loadStarterCorpus() {
        _uiState.update {
            it.copy(
                trainingCorpus = StarterCorpus.DEFAULT_CORPUS,
                statusBanner = "Loaded starter conversational corpus"
            )
        }
    }

    fun setTrainPreset(preset: ModelPreset) {
        _uiState.update { it.copy(trainPreset = preset) }
    }

    fun setTrainTokenMode(mode: TokenMode) {
        _uiState.update { it.copy(trainTokenMode = mode) }
    }

    fun setBpeMaxMerges(merges: Int) {
        _uiState.update { it.copy(bpeMaxMerges = merges.coerceIn(32, 280)) }
    }

    fun setTrainEpochs(epochs: Int) {
        _uiState.update { it.copy(trainEpochs = epochs.coerceIn(1, 250)) }
    }

    fun setLearningRate(lr: Float) {
        _uiState.update {
            it.copy(
                learningRate = lr.coerceIn(0.0005f, 0.05f),
                currentScheduledLr = lr.coerceIn(0.0005f, 0.05f)
            )
        }
    }

    fun setLrScheduleMode(mode: LrScheduleMode) {
        _uiState.update { it.copy(lrScheduleMode = mode) }
    }

    fun setBatchSize(size: Int) {
        _uiState.update { it.copy(batchSize = size.coerceIn(1, 16)) }
    }

    fun setDropoutRate(rate: Float) {
        _uiState.update { it.copy(dropoutRate = rate.coerceIn(0f, 0.4f)) }
    }

    fun startOrResumeTraining() {
        if (!::engine.isInitialized) return
        if (_uiState.value.trainingStatus == TrainingStatus.PAUSED) {
            isTrainingPaused = false
            _uiState.update { it.copy(trainingStatus = TrainingStatus.RUNNING) }
            return
        }
        if (_uiState.value.trainingStatus == TrainingStatus.RUNNING) return

        val corpus = _uiState.value.trainingCorpus.trim()
        if (corpus.length < 16) {
            _uiState.update { it.copy(errorBanner = "Enter at least 16 characters of training text first.") }
            return
        }

        stopGeneration()
        isTrainingPaused = false
        stopTrainingRequested = false

        val requestedPreset = _uiState.value.trainPreset
        val requestedMode = _uiState.value.trainTokenMode
        val totalEpochs = _uiState.value.trainEpochs
        val peakLr = _uiState.value.learningRate
        val lrMode = _uiState.value.lrScheduleMode
        val batchSize = _uiState.value.batchSize.coerceIn(1, 16)
        val dropoutRate = _uiState.value.dropoutRate.coerceIn(0f, 0.4f)

        trainingJob = viewModelScope.launch(Dispatchers.Default) {
            _uiState.update {
                it.copy(
                    trainingStatus = TrainingStatus.RUNNING,
                    currentEpoch = 0,
                    tokensPerSec = 0f,
                    currentScheduledLr = peakLr,
                    errorBanner = null,
                    statusBanner = null
                )
            }

            val currentPreset = ModelPreset.fromConfig(engine.weights.config)
            if (currentPreset != requestedPreset || engine.tokenizer.mode != requestedMode) {
                val newTok = PureTokenizer(requestedMode).apply {
                    buildFromText(corpus, requestedMode, bpeMaxMerges = _uiState.value.bpeMaxMerges)
                }
                val newCfg = requestedPreset.toConfig(newTok.vocabSize, requestedMode)
                val newWeights = TransformerWeights(newCfg).apply { initializeRandom() }
                engine = TransformerEngine(newWeights, newTok)
                _uiState.update {
                    it.copy(
                        lossHistory = emptyList(),
                        valLossHistory = emptyList(),
                        totalEpochsTrained = 0,
                        liveValLoss = 0f,
                        lastValLoss = 0f
                    )
                }
            } else {
                val added = engine.tokenizer.extendFromText(corpus)
                if (added > 0) {
                    engine.weights.resizeVocab(engine.tokenizer.vocabSize)
                }
            }
            refreshEngineMetrics()

            val allPairs = engine.buildTrainingPairs(corpus)
            if (allPairs.isEmpty()) {
                _uiState.update {
                    it.copy(
                        trainingStatus = TrainingStatus.IDLE,
                        errorBanner = "Corpus is too short for the selected sequence length."
                    )
                }
                return@launch
            }

            // 85/15 Train / Validation split
            val splitRng = Random(1337L)
            val shuffledAll = allPairs.shuffled(splitRng)
            val splitIdx = if (shuffledAll.size >= 5) {
                (shuffledAll.size * 0.85f).toInt().coerceAtLeast(1)
            } else {
                shuffledAll.size
            }
            val trainPairs = shuffledAll.take(splitIdx)
            val valPairs = if (splitIdx < shuffledAll.size) shuffledAll.drop(splitIdx) else emptyList()

            val history = _uiState.value.lossHistory.toMutableList()
            val valHistory = _uiState.value.valLossHistory.toMutableList()
            var cumulativeEpochs = _uiState.value.totalEpochsTrained
            var lastEpochLoss = _uiState.value.lastLoss
            var lastEpochValLoss = _uiState.value.lastValLoss
            val rng = Random(System.nanoTime())

            val samplePrompt = if (corpus.contains("User:")) {
                "User: " + corpus.substringAfter("User:").substringBefore("\n").trim().take(24) + "\nAI:"
            } else {
                corpus.take(20)
            }

            for (epoch in 1..totalEpochs) {
                while (isTrainingPaused && !stopTrainingRequested && isActive) {
                    delay(120L)
                }
                if (stopTrainingRequested || !isActive) break

                val epochLr = computeScheduledLr(
                    step = epoch - 1,
                    totalSteps = totalEpochs,
                    peakLr = peakLr,
                    mode = lrMode
                )

                val startNs = System.nanoTime()
                val shuffled = trainPairs.shuffled(rng)
                var lossSum = 0f
                var steps = 0
                var tokensProcessed = 0

                for (chunk in shuffled.chunked(batchSize)) {
                    while (isTrainingPaused && !stopTrainingRequested && isActive) {
                        delay(120L)
                    }
                    if (stopTrainingRequested || !isActive) break
                    lossSum += engine.trainStepBatch(
                        batches = chunk,
                        learningRate = epochLr,
                        dropoutRate = dropoutRate,
                        rng = rng
                    )
                    steps++
                    tokensProcessed += chunk.sumOf { it.first.size }
                }

                if (steps > 0) {
                    lastEpochLoss = lossSum / steps
                    cumulativeEpochs++
                    history.add(lastEpochLoss)
                    if (history.size > 200) history.removeAt(0)

                    if (valPairs.isNotEmpty()) {
                        lastEpochValLoss = engine.computeLossOnly(valPairs)
                        valHistory.add(lastEpochValLoss)
                        if (valHistory.size > 200) valHistory.removeAt(0)
                    }
                }

                val elapsedSec = max((System.nanoTime() - startNs) / 1_000_000_000f, 0.001f)
                val tokPerSec = tokensProcessed / elapsedSec

                val sampleText = if (epoch == 1 || epoch % 3 == 0 || epoch == totalEpochs) {
                    engine.generateSample(
                        prompt = samplePrompt,
                        params = SamplingParams(temperature = 0.65f, topK = 12, maxNewTokens = 44, repetitionPenalty = 1.15f),
                        stopStrings = listOf("\nUser:", "\n\n")
                    )
                } else {
                    _uiState.value.liveSampleOutput
                }

                _uiState.update {
                    it.copy(
                        currentEpoch = epoch,
                        totalEpochsTrained = cumulativeEpochs,
                        currentScheduledLr = epochLr,
                        liveLoss = lastEpochLoss,
                        lastLoss = lastEpochLoss,
                        liveValLoss = lastEpochValLoss,
                        lastValLoss = lastEpochValLoss,
                        lossHistory = history.toList(),
                        valLossHistory = valHistory.toList(),
                        tokensPerSec = tokPerSec,
                        liveSampleOutput = sampleText
                    )
                }
            }

            val finalStatus = if (stopTrainingRequested) TrainingStatus.STOPPED else TrainingStatus.COMPLETED
            saveBrainSnapshot(
                totalEpochs = cumulativeEpochs,
                lastLoss = lastEpochLoss,
                lossHistory = history.toList(),
                lastValLoss = lastEpochValLoss,
                valLossHistory = valHistory.toList(),
                corpus = corpus
            )
            refreshEngineMetrics()
            _uiState.update {
                it.copy(
                    trainingStatus = finalStatus,
                    statusBanner = if (finalStatus == TrainingStatus.COMPLETED) {
                        "Training complete! Auto-saved (loss ${String.format(Locale.US, "%.3f", lastEpochLoss)})."
                    } else {
                        "Training stopped. Current weights saved."
                    }
                )
            }
        }
    }

    fun pauseTraining() {
        if (_uiState.value.trainingStatus == TrainingStatus.RUNNING) {
            isTrainingPaused = true
            _uiState.update { it.copy(trainingStatus = TrainingStatus.PAUSED) }
        }
    }

    fun stopTraining() {
        stopTrainingRequested = true
        isTrainingPaused = false
    }

    fun saveWeightsManually() {
        if (!::engine.isInitialized) return
        viewModelScope.launch {
            val res = saveBrainSnapshot()
            refreshEngineMetrics()
            if (res.isSuccess) {
                _uiState.update { it.copy(statusBanner = "Saved weights & optimizer state (${formatBytes(res.getOrThrow())})") }
            } else {
                _uiState.update { it.copy(errorBanner = "Save failed: ${res.exceptionOrNull()?.message}") }
            }
        }
    }

    fun resetBrainWeights() {
        stopTraining()
        stopGeneration()
        viewModelScope.launch(Dispatchers.Default) {
            val preset = _uiState.value.trainPreset
            val mode = _uiState.value.trainTokenMode
            val corpus = _uiState.value.trainingCorpus.ifBlank { StarterCorpus.DEFAULT_CORPUS }
            val newTok = PureTokenizer(mode).apply {
                buildFromText(corpus, mode, bpeMaxMerges = _uiState.value.bpeMaxMerges)
            }
            val newCfg = preset.toConfig(newTok.vocabSize, mode)
            val newWeights = TransformerWeights(newCfg).apply { initializeRandom() }
            engine = TransformerEngine(newWeights, newTok)
            saveBrainSnapshot(
                totalEpochs = 0,
                lastLoss = 0f,
                lossHistory = emptyList(),
                lastValLoss = 0f,
                valLossHistory = emptyList(),
                corpus = corpus
            )
            refreshEngineMetrics()
            _uiState.update {
                it.copy(
                    trainingStatus = TrainingStatus.IDLE,
                    currentEpoch = 0,
                    totalEpochsTrained = 0,
                    lastLoss = 0f,
                    liveLoss = 0f,
                    lastValLoss = 0f,
                    liveValLoss = 0f,
                    lossHistory = emptyList(),
                    valLossHistory = emptyList(),
                    liveSampleOutput = "",
                    statusBanner = "Brain wiped and re-initialized randomly (${preset.displayName}, ${mode.label})"
                )
            }
        }
    }

    fun loadCorpusFromTxtUri(uri: Uri) {
        viewModelScope.launch {
            val res = storageManager.readTextFileFromUri(uri)
            if (res.isSuccess) {
                val (name, text) = res.getOrThrow()
                _uiState.update {
                    it.copy(
                        trainingCorpus = text,
                        statusBanner = "Loaded $name (${text.length} chars)"
                    )
                }
            } else {
                _uiState.update { it.copy(errorBanner = "Failed to load .txt file: ${res.exceptionOrNull()?.message}") }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Token, Attention, Embedding & Weight Visualizer
    // -------------------------------------------------------------------------

    fun onVizInputChanged(text: String) {
        if (!::engine.isInitialized) return
        val tokens = engine.tokenizer.inspect(text)
        val inspection = engine.inspectForward(text, topK = 5)
        val firstTok = tokens.firstOrNull { !it.isSpecial } ?: tokens.firstOrNull()
        val neighbors = firstTok?.let { engine.findNearestTokens(it.id, topK = 6) } ?: emptyList()
        _uiState.update {
            it.copy(
                vizInput = text,
                vizTokens = tokens,
                attentionInspection = inspection,
                selectedSimTokenId = firstTok?.id,
                selectedSimTokenLabel = firstTok?.display ?: "",
                similarTokens = neighbors
            )
        }
    }

    fun selectInspectLayer(layerIdx: Int) {
        val maxIdx = (_uiState.value.modelConfig.numLayers - 1).coerceAtLeast(0)
        _uiState.update { it.copy(inspectLayerIdx = layerIdx.coerceIn(0, maxIdx)) }
    }

    fun selectInspectHead(headIdx: Int) {
        val maxIdx = (_uiState.value.modelConfig.numHeads - 1).coerceAtLeast(0)
        _uiState.update { it.copy(inspectHeadIdx = headIdx.coerceIn(0, maxIdx)) }
    }

    fun selectSimilarityToken(tokenId: Int, display: String) {
        if (!::engine.isInitialized) return
        val neighbors = engine.findNearestTokens(tokenId, topK = 6)
        _uiState.update {
            it.copy(
                selectedSimTokenId = tokenId,
                selectedSimTokenLabel = display,
                similarTokens = neighbors
            )
        }
    }

    fun selectTensorForInspection(tensorName: String) {
        val stats = if (::engine.isInitialized) {
            engine.weights.getTensorByName(tensorName)?.computeStats(16)
        } else null
        _uiState.update {
            it.copy(
                selectedTensorName = tensorName,
                selectedTensorStats = stats
            )
        }
    }

    // -------------------------------------------------------------------------
    // .ai File Import / Export & Danger Zone
    // -------------------------------------------------------------------------

    fun exportFullBrain(uri: Uri) {
        if (!::engine.isInitialized) return
        viewModelScope.launch {
            val meta = BrainSnapshotMeta(
                modelName = engine.weights.config.name,
                savedAtMs = System.currentTimeMillis(),
                totalEpochsTrained = _uiState.value.totalEpochsTrained,
                lastLoss = _uiState.value.lastLoss,
                lossHistory = _uiState.value.lossHistory,
                trainingCorpus = _uiState.value.trainingCorpus,
                lastValLoss = _uiState.value.lastValLoss,
                valLossHistory = _uiState.value.valLossHistory
            )
            val res = storageManager.exportFullBrainToUri(uri, engine.weights, engine.tokenizer, meta)
            if (res.isSuccess) {
                val entry = res.getOrThrow()
                val recent = storageManager.loadRecentFiles()
                _uiState.update {
                    it.copy(
                        recentFiles = recent,
                        statusBanner = "Exported ${entry.fileName} (${formatBytes(entry.sizeBytes)})"
                    )
                }
            } else {
                _uiState.update { it.copy(errorBanner = "Export failed: ${res.exceptionOrNull()?.message}") }
            }
        }
    }

    fun exportDatasetOnly(uri: Uri) {
        viewModelScope.launch {
            val corpus = _uiState.value.trainingCorpus
            if (corpus.isBlank()) {
                _uiState.update { it.copy(errorBanner = "Training corpus is empty.") }
                return@launch
            }
            val res = storageManager.exportDatasetToUri(uri, "pureai_dataset", corpus)
            if (res.isSuccess) {
                val entry = res.getOrThrow()
                val recent = storageManager.loadRecentFiles()
                _uiState.update {
                    it.copy(
                        recentFiles = recent,
                        statusBanner = "Exported dataset ${entry.fileName} (${formatBytes(entry.sizeBytes)})"
                    )
                }
            } else {
                _uiState.update { it.copy(errorBanner = "Dataset export failed: ${res.exceptionOrNull()?.message}") }
            }
        }
    }

    fun inspectImportUri(uri: Uri) {
        viewModelScope.launch {
            val res = storageManager.importAiFileFromUri(uri)
            if (res.isSuccess) {
                val (fileName, payload) = res.getOrThrow()
                _uiState.update {
                    it.copy(pendingImport = PendingImport(fileName, payload))
                }
            } else {
                _uiState.update {
                    it.copy(errorBanner = "Invalid .ai file: ${res.exceptionOrNull()?.message}")
                }
            }
        }
    }

    fun dismissPendingImport() {
        _uiState.update { it.copy(pendingImport = null) }
    }

    fun applyPendingImport(replaceBrain: Boolean) {
        val pending = _uiState.value.pendingImport ?: return
        _uiState.update { it.copy(pendingImport = null) }

        viewModelScope.launch(Dispatchers.Default) {
            when (val payload = pending.payload) {
                is AiFilePayload.FullBrain -> {
                    if (replaceBrain) {
                        stopGeneration()
                        stopTraining()
                        engine = TransformerEngine(payload.weights, payload.tokenizer)
                        saveBrainSnapshot(
                            totalEpochs = payload.meta.totalEpochsTrained,
                            lastLoss = payload.meta.lastLoss,
                            lossHistory = payload.meta.lossHistory,
                            lastValLoss = payload.meta.lastValLoss,
                            valLossHistory = payload.meta.valLossHistory,
                            corpus = payload.meta.trainingCorpus
                        )
                        storageManager.recordImportActivity(pending.fileName, payload, asAppend = false)
                        val recent = storageManager.loadRecentFiles()
                        _uiState.update {
                            it.copy(
                                trainingCorpus = payload.meta.trainingCorpus,
                                trainPreset = ModelPreset.fromConfig(payload.config),
                                trainTokenMode = payload.tokenizer.mode,
                                totalEpochsTrained = payload.meta.totalEpochsTrained,
                                lastLoss = payload.meta.lastLoss,
                                liveLoss = payload.meta.lastLoss,
                                lastValLoss = payload.meta.lastValLoss,
                                liveValLoss = payload.meta.lastValLoss,
                                lossHistory = payload.meta.lossHistory,
                                valLossHistory = payload.meta.valLossHistory,
                                recentFiles = recent,
                                statusBanner = "Replaced active brain with ${pending.fileName}"
                            )
                        }
                        refreshEngineMetrics()
                    } else {
                        val importedText = payload.meta.trainingCorpus.trim()
                        storageManager.recordImportActivity(pending.fileName, payload, asAppend = true)
                        val recent = storageManager.loadRecentFiles()
                        _uiState.update {
                            val sep = if (it.trainingCorpus.isBlank() || importedText.isBlank()) "" else "\n\n"
                            it.copy(
                                trainingCorpus = it.trainingCorpus + sep + importedText,
                                recentFiles = recent,
                                statusBanner = "Appended training corpus from ${pending.fileName}"
                            )
                        }
                    }
                }
                is AiFilePayload.DatasetOnly -> {
                    storageManager.recordImportActivity(pending.fileName, payload, asAppend = true)
                    val recent = storageManager.loadRecentFiles()
                    _uiState.update {
                        val sep = if (it.trainingCorpus.isBlank()) "" else "\n\n"
                        it.copy(
                            trainingCorpus = it.trainingCorpus + sep + payload.corpus.trim(),
                            recentFiles = recent,
                            statusBanner = "Appended dataset from ${pending.fileName}"
                        )
                    }
                }
            }
        }
    }

    fun deleteSavedWeightsOnly() {
        viewModelScope.launch {
            storageManager.deleteSavedBrain()
            refreshEngineMetrics()
            _uiState.update { it.copy(statusBanner = "Deleted saved brain file from internal storage") }
        }
    }

    fun factoryReset() {
        stopGeneration()
        stopTraining()
        viewModelScope.launch(Dispatchers.Default) {
            chatRepository.clearAllSessions()
            storageManager.deleteSavedBrain()
            storageManager.clearRecentFiles()

            val starter = StarterCorpus.DEFAULT_CORPUS
            val tok = PureTokenizer(TokenMode.CHAR).apply { buildFromText(starter, TokenMode.CHAR) }
            val cfg = ModelPreset.TINY.toConfig(tok.vocabSize, TokenMode.CHAR)
            val weights = TransformerWeights(cfg).apply { initializeRandom(42L) }
            engine = TransformerEngine(weights, tok)
            saveBrainSnapshot(totalEpochs = 0, lastLoss = 0f, lossHistory = emptyList(), corpus = starter)
            val newId = chatRepository.createSession("PureAI Session 1")
            selectSession(newId)
            refreshEngineMetrics()

            _uiState.update {
                it.copy(
                    trainingCorpus = starter,
                    trainPreset = ModelPreset.TINY,
                    trainTokenMode = TokenMode.CHAR,
                    trainingStatus = TrainingStatus.IDLE,
                    currentEpoch = 0,
                    totalEpochsTrained = 0,
                    lastLoss = 0f,
                    liveLoss = 0f,
                    lastValLoss = 0f,
                    liveValLoss = 0f,
                    lossHistory = emptyList(),
                    valLossHistory = emptyList(),
                    liveSampleOutput = "",
                    recentFiles = emptyList(),
                    statusBanner = "Factory reset complete"
                )
            }
        }
    }

    companion object {
        fun formatBytes(bytes: Long): String {
            return when {
                bytes >= 1024L * 1024L -> String.format(Locale.US, "%.2f MB", bytes / (1024f * 1024f))
                bytes >= 1024L -> String.format(Locale.US, "%.1f KB", bytes / 1024f)
                else -> "$bytes B"
            }
        }

        fun formatParams(count: Int): String {
            return when {
                count >= 1_000_000 -> String.format(Locale.US, "%.2fM", count / 1_000_000f)
                count >= 1_000 -> String.format(Locale.US, "%.1fK", count / 1_000f)
                else -> count.toString()
            }
        }
    }
}
