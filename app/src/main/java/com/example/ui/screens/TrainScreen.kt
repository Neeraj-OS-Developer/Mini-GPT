package com.example.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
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
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Pause
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material.icons.outlined.AutoStories
import androidx.compose.material.icons.outlined.Description
import androidx.compose.material.icons.outlined.FileDownload
import androidx.compose.material.icons.outlined.Insights
import androidx.compose.material.icons.outlined.RestartAlt
import androidx.compose.material.icons.outlined.Save
import androidx.compose.material.icons.outlined.SettingsSuggest
import androidx.compose.material.icons.outlined.Terminal
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Slider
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
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import com.example.R
import com.example.engine.LrScheduleMode
import com.example.engine.ModelPreset
import com.example.engine.TokenMode
import com.example.ui.components.DualLossSparklineCanvas
import com.example.ui.components.MetricTile
import com.example.ui.components.ParamBadge
import com.example.ui.components.SectionHeader
import com.example.ui.theme.JetBrainsMonoFontFamily
import com.example.viewmodel.PureAiUiState
import com.example.viewmodel.TrainingStatus
import java.util.Locale
import kotlin.math.roundToInt

@Composable
fun TrainScreen(
    state: PureAiUiState,
    onCorpusChanged: (String) -> Unit,
    onLoadTxtClick: () -> Unit,
    onLoadStarterClick: () -> Unit,
    onPresetSelected: (ModelPreset) -> Unit,
    onTokenModeSelected: (TokenMode) -> Unit,
    onBpeMaxMergesChanged: (Int) -> Unit,
    onLrScheduleSelected: (LrScheduleMode) -> Unit,
    onBatchSizeChanged: (Int) -> Unit,
    onDropoutChanged: (Float) -> Unit,
    onEpochsChanged: (Int) -> Unit,
    onLearningRateChanged: (Float) -> Unit,
    onStartOrResume: () -> Unit,
    onPause: () -> Unit,
    onStop: () -> Unit,
    onSaveWeights: () -> Unit,
    onResetBrain: () -> Unit,
    onExportDatasetClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    var showResetConfirm by remember { mutableStateOf(false) }
    val isRunning = state.trainingStatus == TrainingStatus.RUNNING
    val isPaused = state.trainingStatus == TrainingStatus.PAUSED
    val isBusy = isRunning || isPaused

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
                            text = stringResource(R.string.train_title),
                            style = MaterialTheme.typography.headlineMedium
                        )
                        Text(
                            text = "Backprop, AdamW, Cosine LR & validation split",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                    ParamBadge(
                        label = state.trainingStatus.name,
                        color = when (state.trainingStatus) {
                            TrainingStatus.RUNNING -> MaterialTheme.colorScheme.primary
                            TrainingStatus.PAUSED -> MaterialTheme.colorScheme.tertiary
                            TrainingStatus.COMPLETED -> MaterialTheme.colorScheme.primary
                            TrainingStatus.STOPPED -> MaterialTheme.colorScheme.error
                            TrainingStatus.IDLE -> MaterialTheme.colorScheme.onSurfaceVariant
                        },
                        containerColor = when (state.trainingStatus) {
                            TrainingStatus.RUNNING, TrainingStatus.COMPLETED -> MaterialTheme.colorScheme.primaryContainer
                            TrainingStatus.PAUSED -> MaterialTheme.colorScheme.tertiaryContainer
                            TrainingStatus.STOPPED -> MaterialTheme.colorScheme.errorContainer
                            TrainingStatus.IDLE -> MaterialTheme.colorScheme.surfaceContainerHigh
                        }
                    )
                }
            }

            // Live Training Telemetry Dashboard
            item {
                Surface(
                    shape = RoundedCornerShape(18.dp),
                    color = MaterialTheme.colorScheme.surfaceContainerLow,
                    border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant)
                ) {
                    Column(modifier = Modifier.padding(14.dp)) {
                        SectionHeader(
                            title = stringResource(R.string.train_dashboard_title),
                            icon = Icons.Outlined.Insights,
                            trailing = {
                                Text(
                                    text = String.format(Locale.US, "LR %.4f", state.currentScheduledLr),
                                    style = MaterialTheme.typography.labelMedium,
                                    color = MaterialTheme.colorScheme.secondary
                                )
                            }
                        )
                        Spacer(Modifier.height(12.dp))
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            MetricTile(
                                label = "Epoch",
                                value = if (isBusy) "${state.currentEpoch}/${state.trainEpochs}" else "${state.totalEpochsTrained}",
                                subtext = "step ${state.adamStep}",
                                accent = MaterialTheme.colorScheme.primary,
                                modifier = Modifier.weight(1f)
                            )
                            MetricTile(
                                label = "Train Loss",
                                value = if (state.liveLoss > 0f) String.format(Locale.US, "%.3f", state.liveLoss) else "--",
                                subtext = "cross-entropy",
                                accent = MaterialTheme.colorScheme.tertiary,
                                modifier = Modifier.weight(1f)
                            )
                            MetricTile(
                                label = "Val Loss",
                                value = if (state.liveValLoss > 0f) String.format(Locale.US, "%.3f", state.liveValLoss) else "--",
                                subtext = if (state.tokensPerSec > 0f) "${state.tokensPerSec.roundToInt()} t/s" else "15% split",
                                accent = MaterialTheme.colorScheme.secondary,
                                modifier = Modifier.weight(1f)
                            )
                        }
                        if (isBusy) {
                            Spacer(Modifier.height(10.dp))
                            LinearProgressIndicator(
                                progress = {
                                    (state.currentEpoch.toFloat() / state.trainEpochs.coerceAtLeast(1)).coerceIn(0f, 1f)
                                },
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(6.dp)
                                    .clip(RoundedCornerShape(4.dp)),
                                color = MaterialTheme.colorScheme.primary,
                                trackColor = MaterialTheme.colorScheme.surfaceContainerHigh
                            )
                        }
                        Spacer(Modifier.height(12.dp))
                        DualLossSparklineCanvas(
                            trainHistory = state.lossHistory,
                            valHistory = state.valLossHistory
                        )

                        Spacer(Modifier.height(12.dp))
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            if (!isRunning) {
                                Button(
                                    onClick = onStartOrResume,
                                    modifier = Modifier
                                        .weight(1f)
                                        .height(48.dp)
                                        .testTag("start_training_button"),
                                    colors = ButtonDefaults.buttonColors(
                                        containerColor = MaterialTheme.colorScheme.primary,
                                        contentColor = MaterialTheme.colorScheme.onPrimary
                                    )
                                ) {
                                    Icon(Icons.Filled.PlayArrow, contentDescription = null, modifier = Modifier.size(20.dp))
                                    Spacer(Modifier.width(6.dp))
                                    Text(
                                        text = stringResource(if (isPaused) R.string.train_resume else R.string.train_start)
                                    )
                                }
                            } else {
                                Button(
                                    onClick = onPause,
                                    modifier = Modifier
                                        .weight(1f)
                                        .height(48.dp)
                                        .testTag("pause_training_button"),
                                    colors = ButtonDefaults.buttonColors(
                                        containerColor = MaterialTheme.colorScheme.tertiary,
                                        contentColor = MaterialTheme.colorScheme.onTertiary
                                    )
                                ) {
                                    Icon(Icons.Filled.Pause, contentDescription = null, modifier = Modifier.size(20.dp))
                                    Spacer(Modifier.width(6.dp))
                                    Text(stringResource(R.string.train_pause))
                                }
                            }

                            if (isBusy) {
                                OutlinedButton(
                                    onClick = onStop,
                                    modifier = Modifier
                                        .height(48.dp)
                                        .testTag("stop_training_button"),
                                    border = BorderStroke(1.dp, MaterialTheme.colorScheme.error.copy(alpha = 0.7f)),
                                    colors = ButtonDefaults.outlinedButtonColors(
                                        contentColor = MaterialTheme.colorScheme.error
                                    )
                                ) {
                                    Icon(Icons.Filled.Stop, contentDescription = null, modifier = Modifier.size(20.dp))
                                    Spacer(Modifier.width(4.dp))
                                    Text(stringResource(R.string.train_stop))
                                }
                            }
                        }
                    }
                }
            }

            // Live Sample Output Preview
            item {
                Surface(
                    shape = RoundedCornerShape(16.dp),
                    color = MaterialTheme.colorScheme.surfaceContainer,
                    border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant)
                ) {
                    Column(modifier = Modifier.padding(14.dp)) {
                        SectionHeader(
                            title = stringResource(R.string.train_sample_output),
                            icon = Icons.Outlined.Terminal
                        )
                        Spacer(Modifier.height(10.dp))
                        Surface(
                            modifier = Modifier.fillMaxWidth(),
                            shape = RoundedCornerShape(10.dp),
                            color = MaterialTheme.colorScheme.surfaceContainerLowest
                        ) {
                            Text(
                                text = state.liveSampleOutput.ifBlank { "Sample predictions appear here every few epochs…" },
                                style = MaterialTheme.typography.bodySmall.copy(fontFamily = JetBrainsMonoFontFamily),
                                color = if (state.liveSampleOutput.isNotBlank()) MaterialTheme.colorScheme.primary
                                else MaterialTheme.colorScheme.onSurfaceVariant,
                                modifier = Modifier.padding(12.dp)
                            )
                        }
                    }
                }
            }

            // Training Corpus Editor
            item {
                Surface(
                    shape = RoundedCornerShape(18.dp),
                    color = MaterialTheme.colorScheme.surfaceContainerLow,
                    border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant)
                ) {
                    Column(modifier = Modifier.padding(14.dp)) {
                        SectionHeader(
                            title = stringResource(R.string.train_corpus_label),
                            icon = Icons.Outlined.Description,
                            trailing = {
                                Text(
                                    text = "${state.trainingCorpus.length} chars",
                                    style = MaterialTheme.typography.labelMedium,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }
                        )
                        Spacer(Modifier.height(10.dp))
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            OutlinedButton(
                                onClick = onLoadTxtClick,
                                enabled = !isBusy,
                                modifier = Modifier
                                    .weight(1f)
                                    .testTag("load_txt_button")
                            ) {
                                Icon(Icons.Outlined.Description, contentDescription = null, modifier = Modifier.size(16.dp))
                                Spacer(Modifier.width(6.dp))
                                Text(stringResource(R.string.train_load_txt))
                            }
                            OutlinedButton(
                                onClick = onLoadStarterClick,
                                enabled = !isBusy,
                                modifier = Modifier
                                    .weight(1f)
                                    .testTag("load_starter_button")
                            ) {
                                Icon(Icons.Outlined.AutoStories, contentDescription = null, modifier = Modifier.size(16.dp))
                                Spacer(Modifier.width(6.dp))
                                Text(stringResource(R.string.train_load_starter))
                            }
                        }
                        Spacer(Modifier.height(10.dp))
                        OutlinedTextField(
                            value = state.trainingCorpus,
                            onValueChange = onCorpusChanged,
                            enabled = !isBusy,
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(160.dp)
                                .testTag("training_corpus_input"),
                            placeholder = { Text(stringResource(R.string.train_corpus_hint)) },
                            textStyle = MaterialTheme.typography.bodySmall.copy(fontFamily = JetBrainsMonoFontFamily),
                            shape = RoundedCornerShape(12.dp),
                            colors = OutlinedTextFieldDefaults.colors(
                                focusedContainerColor = MaterialTheme.colorScheme.surfaceContainerLowest,
                                unfocusedContainerColor = MaterialTheme.colorScheme.surfaceContainerLowest,
                                focusedBorderColor = MaterialTheme.colorScheme.primary,
                                unfocusedBorderColor = MaterialTheme.colorScheme.outlineVariant
                            )
                        )
                    }
                }
            }

            // Hyperparameters Configuration
            item {
                Surface(
                    shape = RoundedCornerShape(18.dp),
                    color = MaterialTheme.colorScheme.surfaceContainerLow,
                    border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant)
                ) {
                    Column(modifier = Modifier.padding(14.dp)) {
                        SectionHeader(
                            title = stringResource(R.string.train_config_title),
                            icon = Icons.Outlined.SettingsSuggest
                        )
                        Spacer(Modifier.height(12.dp))
                        Text(
                            text = stringResource(R.string.train_preset_label),
                            style = MaterialTheme.typography.labelLarge,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                        Spacer(Modifier.height(6.dp))
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            ModelPreset.entries.forEach { preset ->
                                FilterChip(
                                    selected = state.trainPreset == preset,
                                    onClick = { if (!isBusy) onPresetSelected(preset) },
                                    enabled = !isBusy,
                                    label = { Text("${preset.displayName} (d${preset.embedDim})") },
                                    colors = FilterChipDefaults.filterChipColors(
                                        selectedContainerColor = MaterialTheme.colorScheme.primaryContainer,
                                        selectedLabelColor = MaterialTheme.colorScheme.primary
                                    ),
                                    modifier = Modifier
                                        .weight(1f)
                                        .testTag("preset_chip_${preset.name.lowercase()}")
                                )
                            }
                        }

                        Spacer(Modifier.height(12.dp))
                        Text(
                            text = stringResource(R.string.train_tokenizer_label),
                            style = MaterialTheme.typography.labelLarge,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                        Spacer(Modifier.height(6.dp))
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            TokenMode.entries.forEach { mode ->
                                FilterChip(
                                    selected = state.trainTokenMode == mode,
                                    onClick = { if (!isBusy) onTokenModeSelected(mode) },
                                    enabled = !isBusy,
                                    label = { Text(mode.label) },
                                    colors = FilterChipDefaults.filterChipColors(
                                        selectedContainerColor = MaterialTheme.colorScheme.secondaryContainer,
                                        selectedLabelColor = MaterialTheme.colorScheme.secondary
                                    ),
                                    modifier = Modifier
                                        .weight(1f)
                                        .testTag("token_mode_chip_${mode.name.lowercase()}")
                                )
                            }
                        }

                        if (state.trainTokenMode == TokenMode.BPE) {
                            Spacer(Modifier.height(10.dp))
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween
                            ) {
                                Text(
                                    text = "BPE Subword Merges",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.secondary
                                )
                                Text(
                                    text = "${state.bpeMaxMerges} merges",
                                    style = MaterialTheme.typography.labelMedium,
                                    color = MaterialTheme.colorScheme.secondary
                                )
                            }
                            Slider(
                                value = state.bpeMaxMerges.toFloat(),
                                onValueChange = { onBpeMaxMergesChanged(it.roundToInt()) },
                                valueRange = 32f..280f,
                                enabled = !isBusy,
                                modifier = Modifier.testTag("bpe_merges_slider")
                            )
                        }

                        Spacer(Modifier.height(12.dp))
                        Text(
                            text = stringResource(R.string.train_lr_schedule_label),
                            style = MaterialTheme.typography.labelLarge,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                        Spacer(Modifier.height(6.dp))
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            LrScheduleMode.entries.forEach { sched ->
                                FilterChip(
                                    selected = state.lrScheduleMode == sched,
                                    onClick = { if (!isBusy) onLrScheduleSelected(sched) },
                                    enabled = !isBusy,
                                    label = { Text(sched.label) },
                                    colors = FilterChipDefaults.filterChipColors(
                                        selectedContainerColor = MaterialTheme.colorScheme.tertiaryContainer,
                                        selectedLabelColor = MaterialTheme.colorScheme.tertiary
                                    ),
                                    modifier = Modifier
                                        .weight(1f)
                                        .testTag("lr_sched_chip_${sched.name.lowercase()}")
                                )
                            }
                        }

                        Spacer(Modifier.height(14.dp))
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween
                        ) {
                            Text(
                                text = stringResource(R.string.train_epochs_label),
                                style = MaterialTheme.typography.bodyMedium
                            )
                            Text(
                                text = "${state.trainEpochs}",
                                style = MaterialTheme.typography.labelMedium,
                                color = MaterialTheme.colorScheme.primary
                            )
                        }
                        Slider(
                            value = state.trainEpochs.toFloat(),
                            onValueChange = { onEpochsChanged(it.roundToInt()) },
                            valueRange = 5f..150f,
                            enabled = !isBusy
                        )

                        Spacer(Modifier.height(4.dp))
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween
                        ) {
                            Text(
                                text = stringResource(R.string.train_lr_label),
                                style = MaterialTheme.typography.bodyMedium
                            )
                            Text(
                                text = String.format(Locale.US, "%.4f", state.learningRate),
                                style = MaterialTheme.typography.labelMedium,
                                color = MaterialTheme.colorScheme.tertiary
                            )
                        }
                        Slider(
                            value = state.learningRate,
                            onValueChange = onLearningRateChanged,
                            valueRange = 0.0005f..0.03f,
                            enabled = !isBusy
                        )

                        Spacer(Modifier.height(4.dp))
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(14.dp)
                        ) {
                            Column(modifier = Modifier.weight(1f)) {
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.SpaceBetween
                                ) {
                                    Text(
                                        text = stringResource(R.string.train_batch_size_label),
                                        style = MaterialTheme.typography.bodySmall
                                    )
                                    Text(
                                        text = "${state.batchSize}",
                                        style = MaterialTheme.typography.labelMedium,
                                        color = MaterialTheme.colorScheme.primary
                                    )
                                }
                                Slider(
                                    value = state.batchSize.toFloat(),
                                    onValueChange = { onBatchSizeChanged(it.roundToInt()) },
                                    valueRange = 1f..12f,
                                    enabled = !isBusy
                                )
                            }
                            Column(modifier = Modifier.weight(1f)) {
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.SpaceBetween
                                ) {
                                    Text(
                                        text = stringResource(R.string.train_dropout_label),
                                        style = MaterialTheme.typography.bodySmall
                                    )
                                    Text(
                                        text = "${(state.dropoutRate * 100).roundToInt()}%",
                                        style = MaterialTheme.typography.labelMedium,
                                        color = MaterialTheme.colorScheme.secondary
                                    )
                                }
                                Slider(
                                    value = state.dropoutRate,
                                    onValueChange = onDropoutChanged,
                                    valueRange = 0f..0.35f,
                                    enabled = !isBusy
                                )
                            }
                        }
                    }
                }
            }

            // Quick Actions
            item {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    OutlinedButton(
                        onClick = onSaveWeights,
                        enabled = !isBusy,
                        modifier = Modifier
                            .weight(1f)
                            .height(48.dp)
                            .testTag("save_weights_button")
                    ) {
                        Icon(Icons.Outlined.Save, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(6.dp))
                        Text(stringResource(R.string.train_save_weights))
                    }
                    OutlinedButton(
                        onClick = onExportDatasetClick,
                        enabled = !isBusy,
                        modifier = Modifier
                            .weight(1f)
                            .height(48.dp)
                            .testTag("export_dataset_button")
                    ) {
                        Icon(Icons.Outlined.FileDownload, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("Dataset .ai")
                    }
                }
                Spacer(Modifier.height(8.dp))
                OutlinedButton(
                    onClick = { showResetConfirm = true },
                    enabled = !isBusy,
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(48.dp)
                        .testTag("reset_brain_button"),
                    border = BorderStroke(1.dp, MaterialTheme.colorScheme.error.copy(alpha = 0.55f)),
                    colors = ButtonDefaults.outlinedButtonColors(contentColor = MaterialTheme.colorScheme.error)
                ) {
                    Icon(Icons.Outlined.RestartAlt, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text(stringResource(R.string.train_reset_brain))
                }
                Spacer(Modifier.height(8.dp))
            }
        }
    }

    if (showResetConfirm) {
        AlertDialog(
            onDismissRequest = { showResetConfirm = false },
            title = { Text(stringResource(R.string.train_reset_dialog_title)) },
            text = { Text(stringResource(R.string.train_reset_dialog_body)) },
            confirmButton = {
                TextButton(
                    onClick = {
                        showResetConfirm = false
                        onResetBrain()
                    },
                    colors = ButtonDefaults.textButtonColors(contentColor = MaterialTheme.colorScheme.error)
                ) {
                    Text(stringResource(R.string.action_confirm))
                }
            },
            dismissButton = {
                TextButton(onClick = { showResetConfirm = false }) {
                    Text(stringResource(R.string.action_cancel))
                }
            }
        )
    }
}
