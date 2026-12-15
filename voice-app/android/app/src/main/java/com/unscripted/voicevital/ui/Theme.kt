package com.unscripted.voicevital.ui

import androidx.compose.animation.ContentTransform
import androidx.compose.animation.SizeTransform
import androidx.compose.animation.core.CubicBezierEasing
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.animation.slideInHorizontally
import androidx.compose.animation.slideOutHorizontally
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.compositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

enum class Appearance(val label: String) {
    DARK("Dark"),
    LIGHT("Light"),
    SYSTEM("Match phone"),
}

val PanelShape = RoundedCornerShape(10.dp)
val ButtonShape = RoundedCornerShape(8.dp)
val DialogShape = RoundedCornerShape(18.dp)
val DropdownShape = RoundedCornerShape(14.dp)

val LocalIsDarkTheme = compositionLocalOf { true }

// --- Apple Motion Physics ---
val AppleEaseOut = CubicBezierEasing(0.32f, 0.72f, 0.0f, 1.0f)

fun appleSlideSpring() = spring(
    dampingRatio = Spring.DampingRatioNoBouncy,
    stiffness = 430f,
    visibilityThreshold = IntOffset(1, 1),
)

fun applePushTransition(targetZIndex: Float = 1f): ContentTransform =
    ContentTransform(
        targetContentEnter = slideInHorizontally(appleSlideSpring()) { it },
        initialContentExit = slideOutHorizontally(appleSlideSpring()) { -(it * 0.28f).toInt() } +
            fadeOut(tween(280, easing = AppleEaseOut), targetAlpha = 0.85f),
        targetContentZIndex = targetZIndex,
        sizeTransform = SizeTransform(clip = true),
    )

fun applePopTransition(targetZIndex: Float = -1f): ContentTransform =
    ContentTransform(
        targetContentEnter = slideInHorizontally(appleSlideSpring()) { -(it * 0.28f).toInt() } +
            fadeIn(tween(280, easing = AppleEaseOut), initialAlpha = 0.85f),
        initialContentExit = slideOutHorizontally(appleSlideSpring()) { it },
        targetContentZIndex = targetZIndex,
        sizeTransform = SizeTransform(clip = true),
    )

fun appleTabTransition(): ContentTransform =
    ContentTransform(
        targetContentEnter = fadeIn(tween(180, easing = AppleEaseOut)),
        initialContentExit = fadeOut(tween(150, easing = AppleEaseOut)),
        targetContentZIndex = 0f,
        sizeTransform = SizeTransform(clip = false),
    )

fun appleSegmentTransition(forward: Boolean): ContentTransform =
    ContentTransform(
        targetContentEnter = slideInHorizontally(appleSlideSpring()) { if (forward) it else -it },
        initialContentExit = slideOutHorizontally(appleSlideSpring()) { if (forward) -it else it },
        targetContentZIndex = if (forward) 1f else 0f,
        sizeTransform = SizeTransform(clip = true),
    )

val AppleModalScaleEnter = scaleIn(
    initialScale = 0.92f,
    animationSpec = spring(dampingRatio = Spring.DampingRatioNoBouncy, stiffness = 480f),
) + fadeIn(tween(160, easing = AppleEaseOut))

val AppleModalScaleExit = scaleOut(
    targetScale = 0.92f,
    animationSpec = spring(dampingRatio = Spring.DampingRatioNoBouncy, stiffness = 480f),
) + fadeOut(tween(150, easing = AppleEaseOut))

// --- Semantic Apple Accents ---
val IosBlueLight = Color(0xFF007AFF)
val IosChromeLight = Color(0xFFF6F6F8)

val IosBlue: Color
    @Composable get() = MaterialTheme.colorScheme.primary

val IosSecondary: Color
    @Composable get() = MaterialTheme.colorScheme.onSurfaceVariant

val IosRed: Color
    @Composable get() = MaterialTheme.colorScheme.error

val IosSoftRed: Color
    @Composable get() = if (LocalIsDarkTheme.current) Color(0xFFFF8F86) else Color(0xFFFF3B30)

val IosGreen: Color
    @Composable get() = if (LocalIsDarkTheme.current) Color(0xFF30D158) else Color(0xFF34C759)

val IosPink: Color
    @Composable get() = if (LocalIsDarkTheme.current) Color(0xFFFF375F) else Color(0xFFFF2D55)

val IosOrange: Color
    @Composable get() = if (LocalIsDarkTheme.current) Color(0xFFFF9F0A) else Color(0xFFFF9500)

val IosTeal: Color
    @Composable get() = if (LocalIsDarkTheme.current) Color(0xFF30B0C7) else Color(0xFF4CA8F4)

private val DarkPalette = darkColorScheme(
    primary = Color(0xFF0A84FF),
    onPrimary = Color.White,
    primaryContainer = Color(0xFF0A84FF),
    onPrimaryContainer = Color.White,
    secondary = Color(0xFFA2A2A8),
    onSecondary = Color.Black,
    secondaryContainer = Color(0xFF1C1C1E),
    onSecondaryContainer = Color.White,
    background = Color.Black,
    onBackground = Color.White,
    surface = Color.Black,
    onSurface = Color.White,
    surfaceVariant = Color(0xFF1C1C1E),
    onSurfaceVariant = Color(0xFFA2A2A8),
    surfaceContainerLowest = Color.Black,
    surfaceContainerLow = Color(0xFF1C1C1E),
    surfaceContainer = Color(0xFF1C1C1E),
    surfaceContainerHigh = Color(0xFF2C2C2E),
    surfaceContainerHighest = Color(0xFF3A3A3C),
    surfaceTint = Color.Transparent,
    outline = Color(0xFF68686D),
    outlineVariant = Color(0xFF343437),
    error = Color(0xFFFF453A),
    onError = Color.White,
)

private val LightPalette = lightColorScheme(
    primary = IosBlueLight,
    onPrimary = Color.White,
    primaryContainer = IosBlueLight,
    onPrimaryContainer = Color.White,
    secondary = Color(0xFF6E6E73),
    onSecondary = Color.White,
    secondaryContainer = Color(0xFFEBEBEF),
    onSecondaryContainer = Color(0xFF1D1D1F),
    background = IosChromeLight,
    onBackground = Color(0xFF1D1D1F),
    surface = Color.White,
    onSurface = Color(0xFF1D1D1F),
    surfaceVariant = Color(0xFFECECF0),
    onSurfaceVariant = Color(0xFF636368),
    surfaceContainerLowest = Color.White,
    surfaceContainerLow = Color.White,
    surfaceContainer = Color.White,
    surfaceContainerHigh = Color(0xFFF3F3F6),
    surfaceContainerHighest = Color(0xFFE6E6EA),
    surfaceTint = Color.Transparent,
    outline = Color(0xFFC7C7CC),
    outlineVariant = Color(0xFFE0E0E5),
    error = Color(0xFFFF3B30),
    onError = Color.White,
)

private val AppleFont = FontFamily.SansSerif
private val DefaultType = Typography()
private val AppleTypography = DefaultType.copy(
    headlineLarge = DefaultType.headlineLarge.copy(
        fontFamily = AppleFont,
        fontSize = 32.sp,
        lineHeight = 38.sp,
        fontWeight = FontWeight.Bold,
        letterSpacing = (-0.7).sp,
    ),
    headlineSmall = DefaultType.headlineSmall.copy(
        fontFamily = AppleFont,
        fontSize = 22.sp,
        lineHeight = 28.sp,
        fontWeight = FontWeight.Bold,
        letterSpacing = (-0.4).sp,
    ),
    titleLarge = DefaultType.titleLarge.copy(
        fontFamily = AppleFont,
        fontSize = 17.sp,
        lineHeight = 22.sp,
        fontWeight = FontWeight.SemiBold,
        letterSpacing = (-0.35).sp,
    ),
    titleMedium = DefaultType.titleMedium.copy(
        fontFamily = AppleFont,
        fontSize = 16.sp,
        lineHeight = 21.sp,
        fontWeight = FontWeight.SemiBold,
        letterSpacing = (-0.25).sp,
    ),
    titleSmall = DefaultType.titleSmall.copy(
        fontFamily = AppleFont,
        fontSize = 14.sp,
        lineHeight = 19.sp,
        fontWeight = FontWeight.SemiBold,
        letterSpacing = (-0.15).sp,
    ),
    bodyLarge = DefaultType.bodyLarge.copy(
        fontFamily = AppleFont,
        fontSize = 17.sp,
        lineHeight = 22.sp,
        fontWeight = FontWeight.Normal,
        letterSpacing = (-0.35).sp,
    ),
    bodyMedium = DefaultType.bodyMedium.copy(
        fontFamily = AppleFont,
        fontSize = 15.sp,
        lineHeight = 20.sp,
        fontWeight = FontWeight.Normal,
        letterSpacing = (-0.2).sp,
    ),
    bodySmall = DefaultType.bodySmall.copy(
        fontFamily = AppleFont,
        fontSize = 13.sp,
        lineHeight = 18.sp,
        fontWeight = FontWeight.Normal,
        letterSpacing = (-0.08).sp,
    ),
    labelLarge = DefaultType.labelLarge.copy(
        fontFamily = AppleFont,
        fontSize = 15.sp,
        lineHeight = 20.sp,
        fontWeight = FontWeight.SemiBold,
        letterSpacing = (-0.2).sp,
    ),
    labelMedium = DefaultType.labelMedium.copy(
        fontFamily = AppleFont,
        fontSize = 12.sp,
        lineHeight = 16.sp,
        fontWeight = FontWeight.Medium,
        letterSpacing = 0.sp,
    ),
    labelSmall = DefaultType.labelSmall.copy(
        fontFamily = AppleFont,
        fontSize = 11.sp,
        lineHeight = 14.sp,
        fontWeight = FontWeight.Medium,
        letterSpacing = 0.sp,
    ),
)

@Composable
fun isDarkAppearance(appearance: Appearance): Boolean =
    appearance == Appearance.DARK || (appearance == Appearance.SYSTEM && isSystemInDarkTheme())

@Composable
fun AppleVoiceTheme(
    appearance: Appearance = Appearance.SYSTEM,
    content: @Composable () -> Unit,
) {
    val dark = isDarkAppearance(appearance)
    CompositionLocalProvider(LocalIsDarkTheme provides dark) {
        MaterialTheme(
            colorScheme = if (dark) DarkPalette else LightPalette,
            typography = AppleTypography,
            shapes = Shapes(
                small = ButtonShape,
                medium = ButtonShape,
                large = PanelShape,
                extraLarge = DropdownShape,
            ),
            content = content,
        )
    }
}

/** Semantic color for a triage level. */
@Composable
fun levelColor(level: String?): Color = when (level?.lowercase()) {
    "urgent" -> IosPink
    "elevated" -> IosRed
    "moderate" -> IosOrange
    "low" -> IosGreen
    else -> IosSecondary
}

/** Semantic color for a 0..1 score. */
@Composable
fun scoreColor(score: Double): Color = when {
    score >= 0.65 -> IosRed
    score >= 0.35 -> IosOrange
    else -> IosGreen
}
