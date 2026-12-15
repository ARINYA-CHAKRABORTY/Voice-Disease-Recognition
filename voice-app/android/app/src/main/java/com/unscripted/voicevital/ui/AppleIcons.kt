package com.unscripted.voicevital.ui

import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.PathFillType
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.graphics.vector.path
import androidx.compose.ui.unit.dp

/** Lightweight SF-Symbol-style vector icons without extra icon-pack dependencies. */
object AppleIcons {
    val Waveform: ImageVector by lazy {
        strokeIcon("Waveform") {
            path(
                stroke = SolidColor(Color.Black),
                strokeLineWidth = 2f,
                strokeLineCap = StrokeCap.Round,
            ) {
                moveTo(3f, 10f); lineTo(3f, 14f)
                moveTo(7.5f, 6f); lineTo(7.5f, 18f)
                moveTo(12f, 3f); lineTo(12f, 21f)
                moveTo(16.5f, 7f); lineTo(16.5f, 17f)
                moveTo(21f, 10f); lineTo(21f, 14f)
            }
        }
    }

    val Mic: ImageVector by lazy {
        strokeIcon("Mic") {
            path(
                stroke = SolidColor(Color.Black),
                strokeLineWidth = 2f,
                strokeLineCap = StrokeCap.Round,
                strokeLineJoin = StrokeJoin.Round,
            ) {
                moveTo(12f, 3f)
                curveTo(10.34f, 3f, 9f, 4.34f, 9f, 6f)
                lineTo(9f, 11f)
                curveTo(9f, 12.66f, 10.34f, 14f, 12f, 14f)
                curveTo(13.66f, 14f, 15f, 12.66f, 15f, 11f)
                lineTo(15f, 6f)
                curveTo(15f, 4.34f, 13.66f, 3f, 12f, 3f)
                close()
                moveTo(5.5f, 11f)
                curveTo(5.5f, 14.59f, 8.41f, 17.5f, 12f, 17.5f)
                curveTo(15.59f, 17.5f, 18.5f, 14.59f, 18.5f, 11f)
                moveTo(12f, 17.5f); lineTo(12f, 21f)
                moveTo(9f, 21f); lineTo(15f, 21f)
            }
        }
    }

    val HeartPulse: ImageVector by lazy {
        strokeIcon("HeartPulse") {
            path(
                stroke = SolidColor(Color.Black),
                strokeLineWidth = 1.9f,
                strokeLineCap = StrokeCap.Round,
                strokeLineJoin = StrokeJoin.Round,
            ) {
                moveTo(12f, 20.5f)
                curveTo(12f, 20.5f, 4f, 15.2f, 4f, 9.2f)
                curveTo(4f, 6.4f, 6.2f, 4.3f, 8.8f, 4.3f)
                curveTo(10.4f, 4.3f, 11.4f, 5.1f, 12f, 6.2f)
                curveTo(12.6f, 5.1f, 13.6f, 4.3f, 15.2f, 4.3f)
                curveTo(17.8f, 4.3f, 20f, 6.4f, 20f, 9.2f)
                curveTo(20f, 15.2f, 12f, 20.5f, 12f, 20.5f)
                close()
            }
            path(
                stroke = SolidColor(Color.Black),
                strokeLineWidth = 1.7f,
                strokeLineCap = StrokeCap.Round,
                strokeLineJoin = StrokeJoin.Round,
            ) {
                moveTo(7.5f, 11.5f); lineTo(10f, 11.5f); lineTo(11.3f, 9f); lineTo(13f, 14f); lineTo(14.3f, 11.5f); lineTo(16.5f, 11.5f)
            }
        }
    }

    val HistoryClock: ImageVector by lazy {
        strokeIcon("HistoryClock") {
            path(
                stroke = SolidColor(Color.Black),
                strokeLineWidth = 2f,
                strokeLineCap = StrokeCap.Round,
                strokeLineJoin = StrokeJoin.Round,
            ) {
                moveTo(12f, 3.5f)
                curveTo(16.69f, 3.5f, 20.5f, 7.31f, 20.5f, 12f)
                curveTo(20.5f, 16.69f, 16.69f, 20.5f, 12f, 20.5f)
                curveTo(7.31f, 20.5f, 3.5f, 16.69f, 3.5f, 12f)
                curveTo(3.5f, 7.31f, 7.31f, 3.5f, 12f, 3.5f)
                close()
                moveTo(12f, 7.5f); lineTo(12f, 12f); lineTo(15.2f, 13.8f)
            }
        }
    }

    val Sliders: ImageVector by lazy {
        strokeIcon("Sliders") {
            path(
                stroke = SolidColor(Color.Black),
                strokeLineWidth = 2f,
                strokeLineCap = StrokeCap.Round,
            ) {
                moveTo(4f, 7f); lineTo(13f, 7f)
                moveTo(17f, 7f); lineTo(20f, 7f)
                moveTo(4f, 12f); lineTo(7f, 12f)
                moveTo(11f, 12f); lineTo(20f, 12f)
                moveTo(4f, 17f); lineTo(14f, 17f)
                moveTo(18f, 17f); lineTo(20f, 17f)
                // Small vertical ticks as slider knobs
                moveTo(15f, 5f); lineTo(15f, 9f)
                moveTo(9f, 10f); lineTo(9f, 14f)
                moveTo(16f, 15f); lineTo(16f, 19f)
            }
        }
    }

    val UploadAudio: ImageVector by lazy {
        strokeIcon("UploadAudio") {
            path(
                stroke = SolidColor(Color.Black),
                strokeLineWidth = 2f,
                strokeLineCap = StrokeCap.Round,
                strokeLineJoin = StrokeJoin.Round,
            ) {
                moveTo(12f, 15f); lineTo(12f, 4f)
                moveTo(8f, 8f); lineTo(12f, 4f); lineTo(16f, 8f)
                moveTo(4.5f, 14f); lineTo(4.5f, 18.5f)
                curveTo(4.5f, 19.33f, 5.17f, 20f, 6f, 20f)
                lineTo(18f, 20f)
                curveTo(18.83f, 20f, 19.5f, 19.33f, 19.5f, 18.5f)
                lineTo(19.5f, 14f)
            }
        }
    }

    val AppearanceSunMoon: ImageVector by lazy {
        strokeIcon("AppearanceSunMoon") {
            path(
                stroke = SolidColor(Color.Black),
                strokeLineWidth = 1.9f,
                strokeLineCap = StrokeCap.Round,
                strokeLineJoin = StrokeJoin.Round,
            ) {
                moveTo(12f, 4f)
                curveTo(16.42f, 4f, 20f, 7.58f, 20f, 12f)
                curveTo(20f, 16.42f, 16.42f, 20f, 12f, 20f)
                curveTo(7.58f, 20f, 4f, 16.42f, 4f, 12f)
                curveTo(4f, 7.58f, 7.58f, 4f, 12f, 4f)
                close()
            }
            path(
                fill = SolidColor(Color.Black),
                pathFillType = PathFillType.NonZero,
            ) {
                moveTo(12f, 4f)
                curveTo(16.42f, 4f, 20f, 7.58f, 20f, 12f)
                curveTo(20f, 16.42f, 16.42f, 20f, 12f, 20f)
                close()
            }
        }
    }

    val Chip: ImageVector by lazy {
        strokeIcon("Chip") {
            path(
                stroke = SolidColor(Color.Black),
                strokeLineWidth = 1.8f,
                strokeLineCap = StrokeCap.Round,
                strokeLineJoin = StrokeJoin.Round,
            ) {
                moveTo(7.5f, 6.5f); lineTo(16.5f, 6.5f)
                curveTo(17.05f, 6.5f, 17.5f, 6.95f, 17.5f, 7.5f)
                lineTo(17.5f, 16.5f)
                curveTo(17.5f, 17.05f, 17.05f, 17.5f, 16.5f, 17.5f)
                lineTo(7.5f, 17.5f)
                curveTo(6.95f, 17.5f, 6.5f, 17.05f, 6.5f, 16.5f)
                lineTo(6.5f, 7.5f)
                curveTo(6.5f, 6.95f, 6.95f, 6.5f, 7.5f, 6.5f)
                close()
                moveTo(10f, 10f); lineTo(14f, 10f); lineTo(14f, 14f); lineTo(10f, 14f); close()
                moveTo(10f, 3.5f); lineTo(10f, 6.5f)
                moveTo(14f, 3.5f); lineTo(14f, 6.5f)
                moveTo(10f, 17.5f); lineTo(10f, 20.5f)
                moveTo(14f, 17.5f); lineTo(14f, 20.5f)
                moveTo(3.5f, 10f); lineTo(6.5f, 10f)
                moveTo(3.5f, 14f); lineTo(6.5f, 14f)
                moveTo(17.5f, 10f); lineTo(20.5f, 10f)
                moveTo(17.5f, 14f); lineTo(20.5f, 14f)
            }
        }
    }

    val ServerCloud: ImageVector by lazy {
        strokeIcon("ServerCloud") {
            path(
                stroke = SolidColor(Color.Black),
                strokeLineWidth = 1.9f,
                strokeLineCap = StrokeCap.Round,
                strokeLineJoin = StrokeJoin.Round,
            ) {
                moveTo(7.5f, 18.5f)
                lineTo(17f, 18.5f)
                curveTo(19.21f, 18.5f, 21f, 16.71f, 21f, 14.5f)
                curveTo(21f, 12.46f, 19.47f, 10.78f, 17.5f, 10.54f)
                curveTo(16.91f, 7.66f, 14.37f, 5.5f, 11.3f, 5.5f)
                curveTo(7.82f, 5.5f, 5f, 8.32f, 5f, 11.8f)
                curveTo(5f, 12.02f, 5.01f, 12.23f, 5.04f, 12.44f)
                curveTo(3.84f, 13.06f, 3f, 14.31f, 3f, 15.75f)
                curveTo(3f, 17.27f, 4.23f, 18.5f, 5.75f, 18.5f)
                close()
            }
        }
    }

    val ShieldAlert: ImageVector by lazy {
        strokeIcon("ShieldAlert") {
            path(
                stroke = SolidColor(Color.Black),
                strokeLineWidth = 1.9f,
                strokeLineCap = StrokeCap.Round,
                strokeLineJoin = StrokeJoin.Round,
            ) {
                moveTo(12f, 3.5f)
                lineTo(19f, 6.2f)
                lineTo(19f, 11.5f)
                curveTo(19f, 15.8f, 16f, 19.2f, 12f, 20.5f)
                curveTo(8f, 19.2f, 5f, 15.8f, 5f, 11.5f)
                lineTo(5f, 6.2f)
                close()
                moveTo(12f, 8.5f); lineTo(12f, 12.5f)
                moveTo(12f, 15.5f); lineTo(12f, 15.7f)
            }
        }
    }

    val ChartTrend: ImageVector by lazy {
        strokeIcon("ChartTrend") {
            path(
                stroke = SolidColor(Color.Black),
                strokeLineWidth = 2f,
                strokeLineCap = StrokeCap.Round,
                strokeLineJoin = StrokeJoin.Round,
            ) {
                moveTo(4f, 19f); lineTo(20f, 19f)
                moveTo(5.5f, 14.5f); lineTo(9.5f, 10.5f); lineTo(13.5f, 13f); lineTo(18.5f, 6.5f)
            }
        }
    }

    private fun strokeIcon(name: String, block: ImageVector.Builder.() -> Unit): ImageVector =
        ImageVector.Builder(
            name = name,
            defaultWidth = 24.dp,
            defaultHeight = 24.dp,
            viewportWidth = 24f,
            viewportHeight = 24f,
        ).apply(block).build()
}
