package com.example

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.Crossfade
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ChatBubble
import androidx.compose.material.icons.filled.Psychology
import androidx.compose.material.icons.filled.Storage
import androidx.compose.material.icons.outlined.ChatBubbleOutline
import androidx.compose.material.icons.outlined.Psychology
import androidx.compose.material.icons.outlined.Storage
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.example.ui.components.StatusBannerOverlay
import com.example.ui.screens.BrainStorageScreen
import com.example.ui.screens.ChatHistorySheet
import com.example.ui.screens.ChatScreen
import com.example.ui.screens.TrainScreen
import com.example.ui.theme.PureAITheme
import com.example.ui.theme.VoidObsidian
import com.example.viewmodel.PureAiTab
import com.example.viewmodel.PureAiViewModel
import kotlinx.coroutines.delay

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(VoidObsidian.toArgb()),
            navigationBarStyle = SystemBarStyle.dark(VoidObsidian.toArgb())
        )
        setContent {
            PureAITheme {
                PureAiApp()
            }
        }
    }
}

@Composable
private fun PureAiApp(
    viewModel: PureAiViewModel = viewModel()
) {
    val state by viewModel.uiState.collectAsStateWithLifecycle()

    // SAF Launchers (Zero broad storage permissions needed!)
    val exportFullBrainLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.CreateDocument("application/octet-stream")
    ) { uri ->
        if (uri != null) viewModel.exportFullBrain(uri)
    }

    val exportDatasetLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.CreateDocument("application/octet-stream")
    ) { uri ->
        if (uri != null) viewModel.exportDatasetOnly(uri)
    }

    val importAiLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) viewModel.inspectImportUri(uri)
    }

    val loadTxtLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) viewModel.loadCorpusFromTxtUri(uri)
    }

    // Auto-dismiss transient success banners
    LaunchedEffect(state.statusBanner) {
        if (state.statusBanner != null) {
            delay(3800)
            viewModel.clearBanners()
        }
    }

    // Back handler returns secondary tabs to Chat home
    BackHandler(enabled = state.activeTab != PureAiTab.CHAT) {
        viewModel.selectTab(PureAiTab.CHAT)
    }

    if (state.isBooting) {
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(MaterialTheme.colorScheme.background)
                .windowInsetsPadding(WindowInsets.safeDrawing),
            contentAlignment = Alignment.Center
        ) {
            Column(
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.Center
            ) {
                CircularProgressIndicator(
                    color = MaterialTheme.colorScheme.primary,
                    modifier = Modifier.size(38.dp)
                )
                Spacer(Modifier.height(14.dp))
                Text(
                    text = "Booting PureAI Transformer…",
                    style = MaterialTheme.typography.titleMedium,
                    color = MaterialTheme.colorScheme.onBackground
                )
                Spacer(Modifier.height(4.dp))
                Text(
                    text = "Loading on-device weights & tokenizer",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
        }
        return
    }

    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        contentWindowInsets = WindowInsets.safeDrawing,
        bottomBar = {
            NavigationBar(
                containerColor = MaterialTheme.colorScheme.surface,
                contentColor = MaterialTheme.colorScheme.onSurface,
                tonalElevation = 0.dp
            ) {
                NavigationBarItem(
                    selected = state.activeTab == PureAiTab.CHAT,
                    onClick = { viewModel.selectTab(PureAiTab.CHAT) },
                    icon = {
                        Icon(
                            imageVector = if (state.activeTab == PureAiTab.CHAT) Icons.Filled.ChatBubble
                            else Icons.Outlined.ChatBubbleOutline,
                            contentDescription = stringResource(R.string.nav_chat)
                        )
                    },
                    label = { Text(stringResource(R.string.nav_chat)) },
                    colors = NavigationBarItemDefaults.colors(
                        selectedIconColor = MaterialTheme.colorScheme.primary,
                        selectedTextColor = MaterialTheme.colorScheme.primary,
                        indicatorColor = MaterialTheme.colorScheme.primaryContainer,
                        unselectedIconColor = MaterialTheme.colorScheme.onSurfaceVariant,
                        unselectedTextColor = MaterialTheme.colorScheme.onSurfaceVariant
                    ),
                    modifier = Modifier.testTag("nav_tab_chat")
                )
                NavigationBarItem(
                    selected = state.activeTab == PureAiTab.TRAIN,
                    onClick = { viewModel.selectTab(PureAiTab.TRAIN) },
                    icon = {
                        Icon(
                            imageVector = if (state.activeTab == PureAiTab.TRAIN) Icons.Filled.Psychology
                            else Icons.Outlined.Psychology,
                            contentDescription = stringResource(R.string.nav_train)
                        )
                    },
                    label = { Text(stringResource(R.string.nav_train)) },
                    colors = NavigationBarItemDefaults.colors(
                        selectedIconColor = MaterialTheme.colorScheme.primary,
                        selectedTextColor = MaterialTheme.colorScheme.primary,
                        indicatorColor = MaterialTheme.colorScheme.primaryContainer,
                        unselectedIconColor = MaterialTheme.colorScheme.onSurfaceVariant,
                        unselectedTextColor = MaterialTheme.colorScheme.onSurfaceVariant
                    ),
                    modifier = Modifier.testTag("nav_tab_train")
                )
                NavigationBarItem(
                    selected = state.activeTab == PureAiTab.BRAIN,
                    onClick = { viewModel.selectTab(PureAiTab.BRAIN) },
                    icon = {
                        Icon(
                            imageVector = if (state.activeTab == PureAiTab.BRAIN) Icons.Filled.Storage
                            else Icons.Outlined.Storage,
                            contentDescription = stringResource(R.string.nav_brain)
                        )
                    },
                    label = { Text(stringResource(R.string.nav_brain)) },
                    colors = NavigationBarItemDefaults.colors(
                        selectedIconColor = MaterialTheme.colorScheme.primary,
                        selectedTextColor = MaterialTheme.colorScheme.primary,
                        indicatorColor = MaterialTheme.colorScheme.primaryContainer,
                        unselectedIconColor = MaterialTheme.colorScheme.onSurfaceVariant,
                        unselectedTextColor = MaterialTheme.colorScheme.onSurfaceVariant
                    ),
                    modifier = Modifier.testTag("nav_tab_brain")
                )
            }
        }
    ) { innerPadding ->
        Box(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
        ) {
            Crossfade(
                targetState = state.activeTab,
                label = "pureai_tab_crossfade",
                modifier = Modifier.fillMaxSize()
            ) { tab ->
                when (tab) {
                    PureAiTab.CHAT -> ChatScreen(
                        state = state,
                        onInputChanged = viewModel::onChatInputChanged,
                        onSend = viewModel::sendMessage,
                        onStop = viewModel::stopGeneration,
                        onNewChat = viewModel::createNewSession,
                        onOpenHistory = { viewModel.toggleHistorySheet(true) },
                        onToggleControls = viewModel::toggleSamplingPanel,
                        onToggleLearnFromChat = viewModel::toggleLearnFromChat,
                        onPromptFormatChanged = viewModel::setPromptFormatMode,
                        onTempChanged = { t -> viewModel.updateSamplingParams { it.copy(temperature = t) } },
                        onMaxTokensChanged = { m -> viewModel.updateSamplingParams { it.copy(maxNewTokens = m) } },
                        onTopKChanged = { k -> viewModel.updateSamplingParams { it.copy(topK = k) } },
                        onTopPChanged = { p -> viewModel.updateSamplingParams { it.copy(topP = p) } },
                        onRepPenaltyChanged = { r -> viewModel.updateSamplingParams { it.copy(repetitionPenalty = r) } },
                        onContextChanged = viewModel::updateContextWindow,
                        onDeleteMessage = viewModel::deleteMessage,
                        onRegenerateMessage = viewModel::regenerateLastAssistant,
                        onFeedMessageToTraining = viewModel::addMessageToTraining
                    )

                    PureAiTab.TRAIN -> TrainScreen(
                        state = state,
                        onCorpusChanged = viewModel::onCorpusChanged,
                        onLoadTxtClick = { loadTxtLauncher.launch(arrayOf("text/plain", "text/*")) },
                        onLoadStarterClick = viewModel::loadStarterCorpus,
                        onPresetSelected = viewModel::setTrainPreset,
                        onTokenModeSelected = viewModel::setTrainTokenMode,
                        onBpeMaxMergesChanged = viewModel::setBpeMaxMerges,
                        onLrScheduleSelected = viewModel::setLrScheduleMode,
                        onBatchSizeChanged = viewModel::setBatchSize,
                        onDropoutChanged = viewModel::setDropoutRate,
                        onEpochsChanged = viewModel::setTrainEpochs,
                        onLearningRateChanged = viewModel::setLearningRate,
                        onStartOrResume = viewModel::startOrResumeTraining,
                        onPause = viewModel::pauseTraining,
                        onStop = viewModel::stopTraining,
                        onSaveWeights = viewModel::saveWeightsManually,
                        onResetBrain = viewModel::resetBrainWeights,
                        onExportDatasetClick = {
                            exportDatasetLauncher.launch("pureai_dataset_v1.ai")
                        }
                    )

                    PureAiTab.BRAIN -> BrainStorageScreen(
                        state = state,
                        onVizInputChanged = viewModel::onVizInputChanged,
                        onSelectInspectLayer = viewModel::selectInspectLayer,
                        onSelectInspectHead = viewModel::selectInspectHead,
                        onSelectSimilarityToken = viewModel::selectSimilarityToken,
                        onSelectTensor = viewModel::selectTensorForInspection,
                        onExportFullBrainClick = {
                            val cleanName = state.modelConfig.name.lowercase().replace(" ", "_")
                            exportFullBrainLauncher.launch("${cleanName}_v1.ai")
                        },
                        onImportAiClick = {
                            importAiLauncher.launch(arrayOf("*/*"))
                        },
                        onApplyPendingImport = viewModel::applyPendingImport,
                        onDismissPendingImport = viewModel::dismissPendingImport,
                        onClearAllChats = viewModel::clearAllChats,
                        onDeleteSavedWeights = viewModel::deleteSavedWeightsOnly,
                        onFactoryReset = viewModel::factoryReset
                    )
                }
            }

            StatusBannerOverlay(
                statusMessage = state.statusBanner,
                errorMessage = state.errorBanner,
                onDismiss = viewModel::clearBanners,
                modifier = Modifier.align(Alignment.TopCenter)
            )
        }
    }

    if (state.showHistorySheet) {
        ChatHistorySheet(
            sessions = state.sessions,
            activeSessionId = state.activeSessionId,
            onSelectSession = viewModel::selectSession,
            onNewSession = viewModel::createNewSession,
            onDeleteSession = viewModel::deleteSession,
            onClearAll = viewModel::clearAllChats,
            onDismiss = { viewModel.toggleHistorySheet(false) }
        )
    }
}
