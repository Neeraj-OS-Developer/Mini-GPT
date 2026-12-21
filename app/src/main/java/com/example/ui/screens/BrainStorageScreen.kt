package com.example.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Architecture
import androidx.compose.material.icons.outlined.DeleteForever
import androidx.compose.material.icons.outlined.DeleteSweep
import androidx.compose.material.icons.outlined.FileDownload
import androidx.compose.material.icons.outlined.FileUpload
import androidx.compose.material.icons.outlined.FolderOpen
import androidx.compose.material.icons.outlined.GridOn
import androidx.compose.material.icons.outlined.History
import androidx.compose.material.icons.outlined.Memory
import androidx.compose.material.icons.outlined.Storage
import androidx.compose.material.icons.outlined.WarningAmber
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.example.R
import com.example.storage.AiFilePayload
import com.example.ui.components.AttentionHeatmapCanvas
import com.example.ui.components.EmbeddingSimilarityList
import com.example.ui.components.MetricTile
import com.example.ui.components.ParamBadge
import com.example.ui.components.SectionHeader
import com.example.ui.components.TopTokenProbBars
import com.example.ui.components.WeightHistogramCanvas
import com.example.ui.theme.JetBrainsMonoFontFamily
import com.example.viewmodel.PendingImport
import com.example.viewmodel.PureAiUiState
import com.example.viewmodel.PureAiViewModel
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun BrainStorageScreen(
    state: PureAiUiState,
    onVizInputChanged: (String) -> Unit,
    onSelectInspectLayer: (Int) -> Unit,
    onSelectInspectHead: (Int) -> Unit,
    onSelectSimilarityToken: (Int, String) -> Unit,
    onSelectTensor: (String) -> Unit,
    onExportFullBrainClick: () -> Unit,
    onImportAiClick: () -> Unit,
    onApplyPendingImport: (replaceBrain: Boolean) -> Unit,
    onDismissPendingImport: () -> Unit,
    onClearAllChats: () -> Unit,
    onDeleteSavedWeights: () -> Unit,
    onFactoryReset: () -> Unit,
    modifier: Modifier = Modifier
) {
    var showClearChatsConfirm by remember { mutableStateOf(false) }
    var showDeleteWeightsConfirm by remember { mutableStateOf(false) }
    var showFactoryResetConfirm by remember { mutableStateOf(false) }

    val cfg = state.modelConfig

    Box(
        modifier = modifier.fillMaxSize(),
        contentAlignment = Alignment.TopCenter
    ) {
        LazyColumn(
            modifier = Modifier
                .fillMaxSize()
                .widthIn(max = 640.dp),
            contentPadding = PaddingValues(horizontal = 16.dp, vertical = 14.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp)
        ) {
            // Header
            item {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Column {
                        Text(
                            text = stringResource(R.string.brain_title),
                            style = MaterialTheme.typography.headlineMedium
                        )
                        Text(
                            text = "Architecture, interpretability & .ai packages",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                    ParamBadge(
                        label = PureAiViewModel.formatBytes(state.internalStorageBytes),
                        color = MaterialTheme.colorScheme.secondary,
                        containerColor = MaterialTheme.colorScheme.secondaryContainer
                    )
                }
            }

            // Import / Export Hub
            item {
                Surface(
                    shape = RoundedCornerShape(18.dp),
                    color = MaterialTheme.colorScheme.surfaceContainerLow,
                    border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant)
                ) {
                    Column(modifier = Modifier.padding(14.dp)) {
                        SectionHeader(
                            title = stringResource(R.string.brain_io_title),
                            icon = Icons.Outlined.FolderOpen
                        )
                        Spacer(Modifier.height(12.dp))
                        Button(
                            onClick = onExportFullBrainClick,
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(50.dp)
                                .testTag("export_full_brain_button"),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = MaterialTheme.colorScheme.primary,
                                contentColor = MaterialTheme.colorScheme.onPrimary
                            )
                        ) {
                            Icon(Icons.Outlined.FileDownload, contentDescription = null, modifier = Modifier.size(20.dp))
                            Spacer(Modifier.width(8.dp))
                            Text(stringResource(R.string.brain_export_full))
                        }
                        Spacer(Modifier.height(8.dp))
                        OutlinedButton(
                            onClick = onImportAiClick,
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(50.dp)
                                .testTag("import_ai_file_button"),
                            border = BorderStroke(1.dp, MaterialTheme.colorScheme.primary.copy(alpha = 0.5f))
                        ) {
                            Icon(Icons.Outlined.FileUpload, contentDescription = null, modifier = Modifier.size(20.dp))
                            Spacer(Modifier.width(8.dp))
                            Text(stringResource(R.string.brain_import_file))
                        }

                        if (state.recentFiles.isNotEmpty()) {
                            Spacer(Modifier.height(14.dp))
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Icon(
                                    imageVector = Icons.Outlined.History,
                                    contentDescription = null,
                                    tint = MaterialTheme.colorScheme.onSurfaceVariant,
                                    modifier = Modifier.size(16.dp)
                                )
                                Spacer(Modifier.width(6.dp))
                                Text(
                                    text = stringResource(R.string.brain_recent_files),
                                    style = MaterialTheme.typography.titleSmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }
                            Spacer(Modifier.height(8.dp))
                            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                                state.recentFiles.take(5).forEach { entry ->
                                    Surface(
                                        shape = RoundedCornerShape(10.dp),
                                        color = MaterialTheme.colorScheme.surfaceContainer,
                                        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant)
                                    ) {
                                        Row(
                                            modifier = Modifier
                                                .fillMaxWidth()
                                                .padding(horizontal = 12.dp, vertical = 8.dp),
                                            horizontalArrangement = Arrangement.SpaceBetween,
                                            verticalAlignment = Alignment.CenterVertically
                                        ) {
                                            Column(modifier = Modifier.weight(1f)) {
                                                Text(
                                                    text = entry.fileName,
                                                    style = MaterialTheme.typography.labelLarge,
                                                    maxLines = 1,
                                                    overflow = TextOverflow.Ellipsis
                                                )
                                                Text(
                                                    text = "${entry.action} • ${entry.summary}",
                                                    style = MaterialTheme.typography.labelSmall,
                                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                                    maxLines = 1,
                                                    overflow = TextOverflow.Ellipsis
                                                )
                                            }
                                            Spacer(Modifier.width(8.dp))
                                            Column(horizontalAlignment = Alignment.End) {
                                                Text(
                                                    text = PureAiViewModel.formatBytes(entry.sizeBytes),
                                                    style = MaterialTheme.typography.labelMedium,
                                                    color = MaterialTheme.colorScheme.primary
                                                )
                                                Text(
                                                    text = formatActivityTime(entry.timestampMs),
                                                    style = MaterialTheme.typography.labelSmall,
                                                    color = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.7f)
                                                )
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Interpretability Hub: Tokenizer, Top-5 Probs & Embedding Similarity
            item {
                Surface(
                    shape = RoundedCornerShape(18.dp),
                    color = MaterialTheme.colorScheme.surfaceContainerLow,
                    border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant)
                ) {
                    Column(modifier = Modifier.padding(14.dp)) {
                        SectionHeader(
                            title = stringResource(R.string.brain_viz_title),
                            icon = Icons.Outlined.Memory
                        )
                        Spacer(Modifier.height(10.dp))
                        OutlinedTextField(
                            value = state.vizInput,
                            onValueChange = onVizInputChanged,
                            modifier = Modifier
                                .fillMaxWidth()
                                .testTag("token_viz_input"),
                            placeholder = { Text(stringResource(R.string.brain_viz_hint)) },
                            singleLine = true,
                            shape = RoundedCornerShape(12.dp),
                            colors = OutlinedTextFieldDefaults.colors(
                                focusedContainerColor = MaterialTheme.colorScheme.surfaceContainerLowest,
                                unfocusedContainerColor = MaterialTheme.colorScheme.surfaceContainerLowest,
                                focusedBorderColor = MaterialTheme.colorScheme.secondary,
                                unfocusedBorderColor = MaterialTheme.colorScheme.outlineVariant
                            )
                        )
                        Spacer(Modifier.height(8.dp))
                        Text(
                            text = "Tap any token chip to inspect embedding cosine neighbors:",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                        Spacer(Modifier.height(6.dp))
                        if (state.vizTokens.isNotEmpty()) {
                            FlowRow(
                                horizontalArrangement = Arrangement.spacedBy(6.dp),
                                verticalArrangement = Arrangement.spacedBy(6.dp),
                                modifier = Modifier.fillMaxWidth()
                            ) {
                                state.vizTokens.take(32).forEach { span ->
                                    val isSelected = span.id == state.selectedSimTokenId
                                    Surface(
                                        onClick = { onSelectSimilarityToken(span.id, span.display) },
                                        shape = RoundedCornerShape(8.dp),
                                        color = when {
                                            isSelected -> MaterialTheme.colorScheme.primaryContainer
                                            span.isSpecial -> MaterialTheme.colorScheme.errorContainer
                                            else -> MaterialTheme.colorScheme.surfaceContainerHigh
                                        },
                                        border = BorderStroke(
                                            1.dp,
                                            when {
                                                isSelected -> MaterialTheme.colorScheme.primary
                                                span.isSpecial -> MaterialTheme.colorScheme.error.copy(alpha = 0.5f)
                                                else -> MaterialTheme.colorScheme.secondary.copy(alpha = 0.35f)
                                            }
                                        )
                                    ) {
                                        Row(
                                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 6.dp),
                                            verticalAlignment = Alignment.CenterVertically
                                        ) {
                                            Text(
                                                text = span.display,
                                                style = MaterialTheme.typography.labelMedium,
                                                color = MaterialTheme.colorScheme.onSurface
                                            )
                                            Spacer(Modifier.width(4.dp))
                                            Text(
                                                text = "#${span.id}",
                                                style = MaterialTheme.typography.labelSmall,
                                                color = if (isSelected) MaterialTheme.colorScheme.primary
                                                else if (span.isSpecial) MaterialTheme.colorScheme.error
                                                else MaterialTheme.colorScheme.secondary
                                            )
                                        }
                                    }
                                }
                            }
                        }

                        Spacer(Modifier.height(12.dp))
                        TopTokenProbBars(
                            candidates = state.attentionInspection?.topNextTokens.orEmpty(),
                            entropy = state.attentionInspection?.entropy ?: 0f
                        )

                        if (cfg.tokenMode == com.example.engine.TokenMode.BPE && state.bpeMergesPreview.isNotEmpty()) {
                            Spacer(Modifier.height(10.dp))
                            Text(
                                text = "Learned BPE Merges (${state.bpeMergeCount} total)",
                                style = MaterialTheme.typography.labelLarge,
                                color = MaterialTheme.colorScheme.secondary
                            )
                            Spacer(Modifier.height(6.dp))
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .horizontalScroll(rememberScrollState()),
                                horizontalArrangement = Arrangement.spacedBy(6.dp)
                            ) {
                                state.bpeMergesPreview.forEach { rule ->
                                    val l = rule.left.replace(" ", "␠").replace("\n", "↵")
                                    val r = rule.right.replace(" ", "␠").replace("\n", "↵")
                                    val m = rule.merged.replace(" ", "␠").replace("\n", "↵")
                                    Surface(
                                        shape = RoundedCornerShape(8.dp),
                                        color = MaterialTheme.colorScheme.secondaryContainer.copy(alpha = 0.65f),
                                        border = BorderStroke(1.dp, MaterialTheme.colorScheme.secondary.copy(alpha = 0.35f))
                                    ) {
                                        Text(
                                            text = "$l + $r → $m",
                                            style = MaterialTheme.typography.labelSmall.copy(fontFamily = JetBrainsMonoFontFamily),
                                            color = MaterialTheme.colorScheme.secondary,
                                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 5.dp)
                                        )
                                    }
                                }
                            }
                        }

                        Spacer(Modifier.height(10.dp))
                        EmbeddingSimilarityList(
                            anchorLabel = state.selectedSimTokenLabel.ifBlank { "token" },
                            neighbors = state.similarTokens
                        )
                    }
                }
            }

            // Live Causal Attention Heatmap
            item {
                val inspection = state.attentionInspection
                val safeLayer = state.inspectLayerIdx.coerceIn(0, ((inspection?.numLayers ?: 1) - 1).coerceAtLeast(0))
                val safeHead = state.inspectHeadIdx.coerceIn(0, ((inspection?.numHeads ?: 1) - 1).coerceAtLeast(0))
                val matrix = inspection?.attentionMatrices?.getOrNull(safeLayer)?.getOrNull(safeHead) ?: FloatArray(0)

                Surface(
                    shape = RoundedCornerShape(18.dp),
                    color = MaterialTheme.colorScheme.surfaceContainerLow,
                    border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant)
                ) {
                    Column(modifier = Modifier.padding(14.dp)) {
                        SectionHeader(
                            title = stringResource(R.string.brain_attention_title),
                            icon = Icons.Outlined.GridOn
                        )
                        Spacer(Modifier.height(10.dp))
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .horizontalScroll(rememberScrollState()),
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = "L:",
                                style = MaterialTheme.typography.labelMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                            for (l in 0 until cfg.numLayers) {
                                FilterChip(
                                    selected = safeLayer == l,
                                    onClick = { onSelectInspectLayer(l) },
                                    label = { Text("L$l") },
                                    colors = FilterChipDefaults.filterChipColors(
                                        selectedContainerColor = MaterialTheme.colorScheme.primaryContainer,
                                        selectedLabelColor = MaterialTheme.colorScheme.primary
                                    )
                                )
                            }
                            Spacer(Modifier.width(8.dp))
                            Text(
                                text = "H:",
                                style = MaterialTheme.typography.labelMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                            for (h in 0 until cfg.numHeads) {
                                FilterChip(
                                    selected = safeHead == h,
                                    onClick = { onSelectInspectHead(h) },
                                    label = { Text("H$h") },
                                    colors = FilterChipDefaults.filterChipColors(
                                        selectedContainerColor = MaterialTheme.colorScheme.secondaryContainer,
                                        selectedLabelColor = MaterialTheme.colorScheme.secondary
                                    )
                                )
                            }
                        }
                        Spacer(Modifier.height(8.dp))
                        AttentionHeatmapCanvas(
                            tokens = inspection?.tokens.orEmpty(),
                            matrix = matrix
                        )
                    }
                }
            }

            // Architecture Inspector & Weight Matrix Histogram
            item {
                Surface(
                    shape = RoundedCornerShape(18.dp),
                    color = MaterialTheme.colorScheme.surfaceContainerLow,
                    border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant)
                ) {
                    Column(modifier = Modifier.padding(14.dp)) {
                        SectionHeader(
                            title = stringResource(R.string.brain_arch_title),
                            icon = Icons.Outlined.Architecture,
                            trailing = {
                                Text(
                                    text = cfg.name,
                                    style = MaterialTheme.typography.labelMedium,
                                    color = MaterialTheme.colorScheme.primary
                                )
                            }
                        )
                        Spacer(Modifier.height(12.dp))
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            MetricTile(
                                label = "Parameters",
                                value = PureAiViewModel.formatParams(cfg.parameterCount),
                                subtext = "${cfg.parameterCount} floats",
                                accent = MaterialTheme.colorScheme.primary,
                                modifier = Modifier.weight(1f)
                            )
                            MetricTile(
                                label = "Vocabulary",
                                value = "${cfg.vocabSize}",
                                subtext = if (cfg.tokenMode == com.example.engine.TokenMode.BPE) {
                                    "BPE (${state.bpeMergeCount} merges)"
                                } else {
                                    cfg.tokenMode.label
                                },
                                accent = MaterialTheme.colorScheme.secondary,
                                modifier = Modifier.weight(1f)
                            )
                        }
                        Spacer(Modifier.height(8.dp))
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            MetricTile(
                                label = "embedDim",
                                value = "${cfg.embedDim}",
                                subtext = "headDim ${cfg.headDim}",
                                accent = MaterialTheme.colorScheme.onSurface,
                                modifier = Modifier.weight(1f)
                            )
                            MetricTile(
                                label = "Heads",
                                value = "${cfg.numHeads}",
                                subtext = "${cfg.numLayers} layers",
                                accent = MaterialTheme.colorScheme.onSurface,
                                modifier = Modifier.weight(1f)
                            )
                            MetricTile(
                                label = "Est. RAM",
                                value = String.format(Locale.US, "%.2f MB", cfg.estimatedRamMb),
                                subtext = "seqLen ${cfg.seqLen}",
                                accent = MaterialTheme.colorScheme.tertiary,
                                modifier = Modifier.weight(1f)
                            )
                        }

                        Spacer(Modifier.height(14.dp))
                        Text(
                            text = "Weight Matrix Inspector",
                            style = MaterialTheme.typography.titleSmall,
                            color = MaterialTheme.colorScheme.onSurface
                        )
                        Spacer(Modifier.height(6.dp))
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .horizontalScroll(rememberScrollState()),
                            horizontalArrangement = Arrangement.spacedBy(6.dp)
                        ) {
                            state.availableTensors.forEach { tName ->
                                FilterChip(
                                    selected = state.selectedTensorName == tName,
                                    onClick = { onSelectTensor(tName) },
                                    label = {
                                        Text(
                                            text = tName,
                                            style = MaterialTheme.typography.labelMedium.copy(fontFamily = JetBrainsMonoFontFamily)
                                        )
                                    },
                                    colors = FilterChipDefaults.filterChipColors(
                                        selectedContainerColor = MaterialTheme.colorScheme.secondaryContainer,
                                        selectedLabelColor = MaterialTheme.colorScheme.secondary
                                    )
                                )
                            }
                        }

                        state.selectedTensorStats?.let { stats ->
                            Spacer(Modifier.height(8.dp))
                            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                MetricTile(
                                    label = "Shape",
                                    value = "${stats.rows}×${stats.cols}",
                                    accent = MaterialTheme.colorScheme.onSurface,
                                    modifier = Modifier.weight(1f)
                                )
                                MetricTile(
                                    label = "Mean",
                                    value = String.format(Locale.US, "%.4f", stats.mean),
                                    accent = MaterialTheme.colorScheme.primary,
                                    modifier = Modifier.weight(1f)
                                )
                                MetricTile(
                                    label = "Std",
                                    value = String.format(Locale.US, "%.4f", stats.stdDev),
                                    accent = MaterialTheme.colorScheme.secondary,
                                    modifier = Modifier.weight(1f)
                                )
                            }
                            Spacer(Modifier.height(8.dp))
                            WeightHistogramCanvas(
                                bins = stats.bins,
                                minVal = stats.minVal,
                                maxVal = stats.maxVal
                            )
                        }
                    }
                }
            }

            // Danger Zone
            item {
                Surface(
                    shape = RoundedCornerShape(18.dp),
                    color = MaterialTheme.colorScheme.errorContainer.copy(alpha = 0.25f),
                    border = BorderStroke(1.dp, MaterialTheme.colorScheme.error.copy(alpha = 0.45f))
                ) {
                    Column(modifier = Modifier.padding(14.dp)) {
                        SectionHeader(
                            title = stringResource(R.string.brain_danger_title),
                            icon = Icons.Outlined.WarningAmber
                        )
                        Spacer(Modifier.height(10.dp))
                        OutlinedButton(
                            onClick = { showClearChatsConfirm = true },
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(48.dp)
                                .testTag("danger_clear_chats_button"),
                            border = BorderStroke(1.dp, MaterialTheme.colorScheme.error.copy(alpha = 0.5f)),
                            colors = ButtonDefaults.outlinedButtonColors(contentColor = MaterialTheme.colorScheme.error)
                        ) {
                            Icon(Icons.Outlined.DeleteSweep, contentDescription = null, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(8.dp))
                            Text(stringResource(R.string.brain_clear_chats))
                        }
                        Spacer(Modifier.height(8.dp))
                        OutlinedButton(
                            onClick = { showDeleteWeightsConfirm = true },
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(48.dp)
                                .testTag("danger_delete_weights_button"),
                            border = BorderStroke(1.dp, MaterialTheme.colorScheme.error.copy(alpha = 0.5f)),
                            colors = ButtonDefaults.outlinedButtonColors(contentColor = MaterialTheme.colorScheme.error)
                        ) {
                            Icon(Icons.Outlined.Storage, contentDescription = null, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(8.dp))
                            Text(stringResource(R.string.brain_delete_weights))
                        }
                        Spacer(Modifier.height(8.dp))
                        Button(
                            onClick = { showFactoryResetConfirm = true },
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(48.dp)
                                .testTag("danger_factory_reset_button"),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = MaterialTheme.colorScheme.error,
                                contentColor = MaterialTheme.colorScheme.onError
                            )
                        ) {
                            Icon(Icons.Outlined.DeleteForever, contentDescription = null, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(8.dp))
                            Text(stringResource(R.string.brain_factory_reset))
                        }
                    }
                }
                Spacer(Modifier.height(8.dp))
            }
        }
    }

    state.pendingImport?.let { pending ->
        ImportChoiceDialog(
            pending = pending,
            onReplaceBrain = { onApplyPendingImport(true) },
            onAppendDataset = { onApplyPendingImport(false) },
            onDismiss = onDismissPendingImport
        )
    }

    if (showClearChatsConfirm) {
        AlertDialog(
            onDismissRequest = { showClearChatsConfirm = false },
            title = { Text(stringResource(R.string.chat_clear_all_title)) },
            text = { Text(stringResource(R.string.chat_clear_all_body)) },
            confirmButton = {
                TextButton(
                    onClick = {
                        showClearChatsConfirm = false
                        onClearAllChats()
                    },
                    colors = ButtonDefaults.textButtonColors(contentColor = MaterialTheme.colorScheme.error)
                ) { Text(stringResource(R.string.action_confirm)) }
            },
            dismissButton = {
                TextButton(onClick = { showClearChatsConfirm = false }) { Text(stringResource(R.string.action_cancel)) }
            }
        )
    }

    if (showDeleteWeightsConfirm) {
        AlertDialog(
            onDismissRequest = { showDeleteWeightsConfirm = false },
            title = { Text("Delete saved brain file?") },
            text = { Text("Removes pureai_brain.ai from internal storage. Active in-memory weights remain until restart.") },
            confirmButton = {
                TextButton(
                    onClick = {
                        showDeleteWeightsConfirm = false
                        onDeleteSavedWeights()
                    },
                    colors = ButtonDefaults.textButtonColors(contentColor = MaterialTheme.colorScheme.error)
                ) { Text(stringResource(R.string.action_delete)) }
            },
            dismissButton = {
                TextButton(onClick = { showDeleteWeightsConfirm = false }) { Text(stringResource(R.string.action_cancel)) }
            }
        )
    }

    if (showFactoryResetConfirm) {
        AlertDialog(
            onDismissRequest = { showFactoryResetConfirm = false },
            title = { Text(stringResource(R.string.brain_factory_reset_title)) },
            text = { Text(stringResource(R.string.brain_factory_reset_body)) },
            confirmButton = {
                TextButton(
                    onClick = {
                        showFactoryResetConfirm = false
                        onFactoryReset()
                    },
                    colors = ButtonDefaults.textButtonColors(contentColor = MaterialTheme.colorScheme.error)
                ) { Text(stringResource(R.string.action_confirm)) }
            },
            dismissButton = {
                TextButton(onClick = { showFactoryResetConfirm = false }) { Text(stringResource(R.string.action_cancel)) }
            }
        )
    }
}

@Composable
private fun ImportChoiceDialog(
    pending: PendingImport,
    onReplaceBrain: () -> Unit,
    onAppendDataset: () -> Unit,
    onDismiss: () -> Unit
) {
    val payload = pending.payload
    val isFullBrain = payload is AiFilePayload.FullBrain
    val description = when (payload) {
        is AiFilePayload.FullBrain ->
            "Verified PUREAI01 Full Brain package (${pending.fileName})\n" +
                "• Architecture: ${payload.config.numLayers}L / ${payload.config.numHeads}H / d${payload.config.embedDim}\n" +
                "• Parameters: ${PureAiViewModel.formatParams(payload.config.parameterCount)}\n" +
                "• Vocab: ${payload.config.vocabSize} (${payload.tokenizer.mode.label})\n" +
                "• Epochs trained: ${payload.meta.totalEpochsTrained}\n" +
                "• Size: ${PureAiViewModel.formatBytes(payload.fileSizeBytes.toLong())}"
        is AiFilePayload.DatasetOnly ->
            "Verified PUREAI01 Dataset package (${pending.fileName})\n" +
                "• Characters: ${payload.corpus.length}\n" +
                "• Size: ${PureAiViewModel.formatBytes(payload.fileSizeBytes.toLong())}"
    }

    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text(stringResource(R.string.brain_import_dialog_title)) },
        text = { Text(description, style = MaterialTheme.typography.bodySmall) },
        confirmButton = {
            if (isFullBrain) {
                Button(onClick = onReplaceBrain) {
                    Text(stringResource(R.string.brain_replace_brain))
                }
            } else {
                Button(onClick = onAppendDataset) {
                    Text(stringResource(R.string.brain_append_dataset))
                }
            }
        },
        dismissButton = {
            Row {
                if (isFullBrain) {
                    TextButton(onClick = onAppendDataset) {
                        Text(stringResource(R.string.brain_append_dataset))
                    }
                }
                TextButton(onClick = onDismiss) {
                    Text(stringResource(R.string.action_cancel))
                }
            }
        }
    )
}

private fun formatActivityTime(ts: Long): String {
    val sdf = SimpleDateFormat("MMM d, HH:mm", Locale.US)
    return sdf.format(Date(ts))
}
