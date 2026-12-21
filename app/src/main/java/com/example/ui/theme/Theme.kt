package com.example.ui.theme

import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.unit.dp

private val PureAiDarkColorScheme = darkColorScheme(
    primary = NeuralCyan,
    onPrimary = OnNeuralCyan,
    primaryContainer = NeuralCyanContainer,
    onPrimaryContainer = NeuralCyan,
    secondary = TensorViolet,
    onSecondary = OnTensorViolet,
    secondaryContainer = TensorVioletContainer,
    onSecondaryContainer = TensorViolet,
    tertiary = LossAmber,
    onTertiary = OnLossAmber,
    tertiaryContainer = LossAmberContainer,
    onTertiaryContainer = LossAmber,
    error = DangerCoral,
    onError = VoidObsidian,
    errorContainer = DangerCoralContainer,
    onErrorContainer = DangerCoral,
    background = VoidObsidian,
    onBackground = InkPrimary,
    surface = CarbonSurface,
    onSurface = InkPrimary,
    surfaceVariant = SlateElevated,
    onSurfaceVariant = InkSecondary,
    surfaceContainerLowest = VoidObsidian,
    surfaceContainerLow = CarbonSurface,
    surfaceContainer = SlateElevated,
    surfaceContainerHigh = GraphitePanel,
    surfaceContainerHighest = ColorBridge.surfaceHighest,
    outline = GraphiteOutline,
    outlineVariant = GraphiteOutlineSubtle
)

private object ColorBridge {
    val surfaceHighest = androidx.compose.ui.graphics.Color(0xFF232E40)
}

val PureAiShapes = Shapes(
    extraSmall = RoundedCornerShape(6.dp),
    small = RoundedCornerShape(10.dp),
    medium = RoundedCornerShape(14.dp),
    large = RoundedCornerShape(20.dp),
    extraLarge = RoundedCornerShape(26.dp)
)

@Composable
fun PureAITheme(
    content: @Composable () -> Unit
) {
    MaterialTheme(
        colorScheme = PureAiDarkColorScheme,
        typography = PureAiTypography,
        shapes = PureAiShapes,
        content = content
    )
}
