package com.example.ui.components

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.example.engine.SimilarToken
import com.example.engine.TokenProbability
import com.example.engine.TokenSpan
import com.example.ui.theme.JetBrainsMonoFontFamily
import java.util.Locale
import kotlin.math.max

/**
 * Dual-line Canvas sparkline plotting Training Cross-Entropy Loss alongside
 * held-out Validation Loss so overfitting is visible immediately.
 */
@Composable
fun DualLossSparklineCanvas(
    trainHistory: List<Float>,
    valHistory: List<Float>,
    modifier: Modifier = Modifier
) {
    val trainColor = MaterialTheme.colorScheme.tertiary
    val valColor = MaterialTheme.colorScheme.secondary
    val accentDot = MaterialTheme.colorScheme.primary
    val gridColor = MaterialTheme.colorScheme.outline.copy(alpha = 0.4f)
    val surfaceLow = MaterialTheme.colorScheme.surfaceContainerLowest

    Surface(
        modifier = modifier
            .fillMaxWidth()
            .height(158.dp),
        shape = RoundedCornerShape(14.dp),
        color = surfaceLow,
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant)
    ) {
        if (trainHistory.isEmpty()) {
            Box(contentAlignment = Alignment.Center) {
                Text(
                    text = "Loss curve appears here once training starts",
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
        } else {
            val combined = if (valHistory.isNotEmpty()) trainHistory + valHistory else trainHistory
            val minLoss = combined.minOrNull() ?: 0f
            val maxLoss = combined.maxOrNull() ?: 1f
            val range = max(maxLoss - minLoss, 0.05f)

            Column(modifier = Modifier.padding(12.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                        LegendDot(color = trainColor, label = "Train")
                        if (valHistory.isNotEmpty()) {
                            LegendDot(color = valColor, label = "Val")
                        }
                    }
                    Text(
                        text = String.format(Locale.US, "min %.2f / max %.2f", minLoss, maxLoss),
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
                Spacer(Modifier.height(6.dp))
                Canvas(
                    modifier = Modifier
                        .fillMaxWidth()
                        .weight(1f)
                ) {
                    val w = size.width
                    val h = size.height
                    val pad = 8f
                    val plotH = max(h - pad * 2f, 1f)

                    val dash = PathEffect.dashPathEffect(floatArrayOf(8f, 8f), 0f)
                    for (step in 0..2) {
                        val y = pad + plotH * step / 2f
                        drawLine(
                            color = gridColor,
                            start = Offset(0f, y),
                            end = Offset(w, y),
                            strokeWidth = 1.2f,
                            pathEffect = dash
                        )
                    }

                    fun drawCurve(series: List<Float>, color: Color, fill: Boolean) {
                        if (series.isEmpty()) return
                        if (series.size == 1) {
                            val norm = ((series[0] - minLoss) / range).coerceIn(0f, 1f)
                            val cy = pad + plotH * (1f - norm)
                            drawCircle(color = color, radius = 5.5f, center = Offset(w / 2f, cy))
                            return
                        }
                        val linePath = Path()
                        val fillPath = Path()
                        val lastIdx = series.lastIndex.toFloat()
                        series.forEachIndexed { idx, value ->
                            val x = (idx / lastIdx) * w
                            val norm = ((value - minLoss) / range).coerceIn(0f, 1f)
                            val y = pad + plotH * (1f - norm)
                            if (idx == 0) {
                                linePath.moveTo(x, y)
                                if (fill) {
                                    fillPath.moveTo(x, h)
                                    fillPath.lineTo(x, y)
                                }
                            } else {
                                linePath.lineTo(x, y)
                                if (fill) fillPath.lineTo(x, y)
                            }
                        }
                        if (fill) {
                            fillPath.lineTo(w, h)
                            fillPath.close()
                            drawPath(
                                path = fillPath,
                                brush = Brush.verticalGradient(
                                    colors = listOf(color.copy(alpha = 0.24f), color.copy(alpha = 0.02f))
                                )
                            )
                        }
                        drawPath(
                            path = linePath,
                            color = color,
                            style = Stroke(width = 3.2f, cap = StrokeCap.Round, join = StrokeJoin.Round)
                        )
                        val endNorm = ((series.last() - minLoss) / range).coerceIn(0f, 1f)
                        val endY = pad + plotH * (1f - endNorm)
                        drawCircle(color = if (fill) accentDot else color, radius = 4.5f, center = Offset(w, endY))
                    }

                    drawCurve(trainHistory, trainColor, fill = true)
                    if (valHistory.isNotEmpty()) {
                        drawCurve(valHistory, valColor, fill = false)
                    }
                }
            }
        }
    }
}

@Composable
private fun LegendDot(color: Color, label: String) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Box(
            modifier = Modifier
                .size(7.dp)
                .clip(CircleShape)
                .background(color)
        )
        Spacer(Modifier.width(5.dp))
        Text(
            text = label,
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant
        )
    }
}

/**
 * Interactive causal attention weight matrix rendered on Canvas.
 * Rows are query tokens, columns are key tokens (upper triangle masked out).
 */
@Composable
fun AttentionHeatmapCanvas(
    tokens: List<TokenSpan>,
    matrix: FloatArray,
    modifier: Modifier = Modifier
) {
    val activeColor = MaterialTheme.colorScheme.primary
    val maskedColor = MaterialTheme.colorScheme.surfaceContainerHigh.copy(alpha = 0.25f)
    val baseCellColor = MaterialTheme.colorScheme.surfaceContainer
    val bgColor = MaterialTheme.colorScheme.surfaceContainerLowest
    val tLen = tokens.size
    val displayCount = tLen.coerceAtMost(14)
    val startIdx = (tLen - displayCount).coerceAtLeast(0)

    Surface(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(14.dp),
        color = bgColor,
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant)
    ) {
        Column(modifier = Modifier.padding(12.dp)) {
            if (displayCount <= 0 || matrix.size < tLen * tLen) {
                Text(
                    text = "Type a short prompt above to inspect causal attention weights.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            } else {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    verticalAlignment = Alignment.Top
                ) {
                    val cellDp = 22.dp
                    val gapDp = 2.dp
                    // Y-axis query labels
                    Column(
                        verticalArrangement = Arrangement.spacedBy(gapDp),
                        modifier = Modifier.padding(top = 20.dp, end = 6.dp)
                    ) {
                        for (r in 0 until displayCount) {
                            Box(
                                modifier = Modifier
                                    .height(cellDp)
                                    .width(34.dp),
                                contentAlignment = Alignment.CenterEnd
                            ) {
                                Text(
                                    text = tokens[startIdx + r].display,
                                    style = MaterialTheme.typography.labelSmall.copy(fontFamily = JetBrainsMonoFontFamily),
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                            }
                        }
                    }

                    Column {
                        // X-axis key labels
                        Row(
                            horizontalArrangement = Arrangement.spacedBy(gapDp),
                            modifier = Modifier.padding(bottom = 4.dp)
                        ) {
                            for (c in 0 until displayCount) {
                                Box(
                                    modifier = Modifier.size(width = cellDp, height = 16.dp),
                                    contentAlignment = Alignment.Center
                                ) {
                                    Text(
                                        text = tokens[startIdx + c].display.take(2),
                                        style = MaterialTheme.typography.labelSmall.copy(fontFamily = JetBrainsMonoFontFamily),
                                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                                        maxLines = 1
                                    )
                                }
                            }
                        }
                        val gridW = cellDp * displayCount + gapDp * (displayCount - 1)
                        val gridH = cellDp * displayCount + gapDp * (displayCount - 1)
                        Canvas(modifier = Modifier.size(width = gridW, height = gridH)) {
                            val cellPx = cellDp.toPx()
                            val gapPx = gapDp.toPx()
                            for (r in 0 until displayCount) {
                                val qi = startIdx + r
                                for (c in 0 until displayCount) {
                                    val ki = startIdx + c
                                    val x = c * (cellPx + gapPx)
                                    val y = r * (cellPx + gapPx)
                                    val color = if (ki > qi) {
                                        maskedColor
                                    } else {
                                        val w = matrix[qi * tLen + ki].coerceIn(0f, 1f)
                                        androidx.compose.ui.graphics.lerp(baseCellColor, activeColor, w)
                                    }
                                    drawRoundRect(
                                        color = color,
                                        topLeft = Offset(x, y),
                                        size = Size(cellPx, cellPx),
                                        cornerRadius = CornerRadius(4f, 4f)
                                    )
                                }
                            }
                        }
                    }
                }
                Spacer(Modifier.height(6.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Text(
                        text = "Rows: query • Cols: key (causal mask)",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.7f)
                    )
                    Text(
                        text = "0.0 → 1.0",
                        style = MaterialTheme.typography.labelSmall,
                        color = activeColor
                    )
                }
            }
        }
    }
}

/**
 * Horizontal probability bar list showing the Top-5 next-token predictions.
 */
@Composable
fun TopTokenProbBars(
    candidates: List<TokenProbability>,
    entropy: Float,
    modifier: Modifier = Modifier
) {
    Surface(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(14.dp),
        color = MaterialTheme.colorScheme.surfaceContainerLowest,
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant)
    ) {
        Column(
            modifier = Modifier.padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "Top-5 Next Token Probabilities",
                    style = MaterialTheme.typography.labelLarge,
                    color = MaterialTheme.colorScheme.onSurface
                )
                Text(
                    text = String.format(Locale.US, "H=%.2f nats", entropy),
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.tertiary
                )
            }
            if (candidates.isEmpty()) {
                Text(
                    text = "No prediction candidates yet.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            } else {
                candidates.forEachIndexed { idx, item ->
                    val pct = (item.probability * 100f).coerceIn(0f, 100f)
                    val barTint = if (idx == 0) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.secondary
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Surface(
                            shape = RoundedCornerShape(6.dp),
                            color = MaterialTheme.colorScheme.surfaceContainerHigh,
                            modifier = Modifier.width(64.dp)
                        ) {
                            Text(
                                text = item.display,
                                style = MaterialTheme.typography.labelMedium.copy(fontFamily = JetBrainsMonoFontFamily),
                                color = MaterialTheme.colorScheme.onSurface,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                                modifier = Modifier.padding(horizontal = 6.dp, vertical = 3.dp)
                            )
                        }
                        Spacer(Modifier.width(8.dp))
                        Box(
                            modifier = Modifier
                                .weight(1f)
                                .height(10.dp)
                                .clip(RoundedCornerShape(6.dp))
                                .background(MaterialTheme.colorScheme.surfaceContainerHigh)
                        ) {
                            Box(
                                modifier = Modifier
                                    .fillMaxWidth((item.probability).coerceIn(0.02f, 1f))
                                    .height(10.dp)
                                    .clip(RoundedCornerShape(6.dp))
                                    .background(barTint)
                            )
                        }
                        Spacer(Modifier.width(8.dp))
                        Text(
                            text = String.format(Locale.US, "%4.1f%%", pct),
                            style = MaterialTheme.typography.labelSmall.copy(fontFamily = JetBrainsMonoFontFamily),
                            color = barTint,
                            modifier = Modifier.width(42.dp)
                        )
                    }
                }
            }
        }
    }
}

/**
 * Compact cosine similarity ranking list for the selected token embedding.
 */
@Composable
fun EmbeddingSimilarityList(
    anchorLabel: String,
    neighbors: List<SimilarToken>,
    modifier: Modifier = Modifier
) {
    Surface(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(14.dp),
        color = MaterialTheme.colorScheme.surfaceContainerLowest,
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant)
    ) {
        Column(
            modifier = Modifier.padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            Text(
                text = "Nearest in tokEmb to \"$anchorLabel\"",
                style = MaterialTheme.typography.labelLarge,
                color = MaterialTheme.colorScheme.onSurface
            )
            if (neighbors.isEmpty()) {
                Text(
                    text = "Tap any token chip above to explore its cosine neighbors.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            } else {
                neighbors.forEach { n ->
                    val simNorm = ((n.similarity + 1f) / 2f).coerceIn(0.05f, 1f)
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            text = "${n.display} (#${n.id})",
                            style = MaterialTheme.typography.labelMedium.copy(fontFamily = JetBrainsMonoFontFamily),
                            color = MaterialTheme.colorScheme.onSurface,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.width(92.dp)
                        )
                        Box(
                            modifier = Modifier
                                .weight(1f)
                                .height(8.dp)
                                .clip(RoundedCornerShape(4.dp))
                                .background(MaterialTheme.colorScheme.surfaceContainerHigh)
                        ) {
                            Box(
                                modifier = Modifier
                                    .fillMaxWidth(simNorm)
                                    .height(8.dp)
                                    .clip(RoundedCornerShape(4.dp))
                                    .background(
                                        if (n.similarity >= 0f) MaterialTheme.colorScheme.primary
                                        else MaterialTheme.colorScheme.error
                                    )
                            )
                        }
                        Spacer(Modifier.width(8.dp))
                        Text(
                            text = String.format(Locale.US, "%+.2f", n.similarity),
                            style = MaterialTheme.typography.labelSmall.copy(fontFamily = JetBrainsMonoFontFamily),
                            color = if (n.similarity >= 0f) MaterialTheme.colorScheme.primary
                            else MaterialTheme.colorScheme.error,
                            modifier = Modifier.width(42.dp)
                        )
                    }
                }
            }
        }
    }
}
