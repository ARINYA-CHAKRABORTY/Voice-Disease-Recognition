package com.unscripted.voicevital.ui

import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.KeyboardArrowDown
import androidx.compose.material.icons.filled.KeyboardArrowUp
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.unscripted.voicevital.AppController
import com.unscripted.voicevital.AppScreen
import com.unscripted.voicevital.data.BaselineMetric
import com.unscripted.voicevital.net.HeadResultDto
import com.unscripted.voicevital.net.ScreenResponseDto
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.abs
import kotlin.math.roundToInt

@Composable
fun ResultScreen(controller: AppController) {
    val result = controller.result
    if (result == null) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .background(MaterialTheme.colorScheme.background),
        ) {
            ScreenBar(title = if (controller.demo) "Demo · Not your result" else "Result", onBack = { controller.goBackFromDetail() })
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .navigationBarsPadding()
                    .padding(16.dp),
                verticalArrangement = Arrangement.Center,
                horizontalAlignment = Alignment.CenterHorizontally,
            ) {
                Text("No analysis available.", style = MaterialTheme.typography.bodyLarge, color = IosSecondary)
                Spacer(Modifier.height(16.dp))
                Button(
                    onClick = { controller.goHome() },
                    shape = ButtonShape,
                    colors = ButtonDefaults.buttonColors(containerColor = IosBlue, contentColor = Color.White),
                ) {
                    Text("Back to Voice Check", style = MaterialTheme.typography.labelLarge)
                }
            }
        }
        return
    }

    var selectedTab by remember { mutableIntStateOf(0) }
    val timestamp = if (controller.resultTime > 0) controller.resultTime else System.currentTimeMillis()
    val dateLabel = SimpleDateFormat("d MMM yyyy, HH:mm", Locale.getDefault()).format(Date(timestamp))
    val modeLabel = if (result.mode == "cardiac") "Heart Sound" else "Voice"

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(MaterialTheme.colorScheme.background),
    ) {
        ScreenBar(
            title = if (controller.demo) "Demo · Not your result" else "Result",
            subtitle = "$dateLabel · $modeLabel",
            onBack = { controller.goBackFromDetail() },
        )

        SectionPicker(
            options = listOf("Summary", "Details"),
            selected = selectedTab,
            onSelect = { selectedTab = it },
        )

        AnimatedContent(
            targetState = selectedTab,
            transitionSpec = { appleSegmentTransition(targetState > initialState) },
            label = "ResultTab",
        ) { tab ->
            if (tab == 0) {
                SummaryTab(controller = controller, result = result)
            } else {
                MetricsTab(controller = controller, result = result)
            }
        }
    }
}

@Composable
private fun SummaryTab(controller: AppController, result: ScreenResponseDto) {
    val triage = result.triage
    val statusColor = levelColor(triage?.level)
    val heads = result.stage2?.entries?.sortedByDescending { it.value.score } ?: emptyList()
    var showAllPatterns by remember { mutableStateOf(false) }


    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .navigationBarsPadding()
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        if (controller.demo) {
            Text("Sample recording · Not saved to history", color = IosBlue)
        }
        Text("Research only. Scores can be wrong and cannot diagnose a condition.",
            style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurface)
        // Apple Health Diagnostic Summary Card
        GroupedPanel {
            Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    AppleStatusPill(text = levelLabel(triage?.level), color = statusColor)
                    result.quality?.let { q ->
                        Text(
                            text = if (!q.passed) "Retake" else if (!q.issues.isNullOrEmpty()) "Check audio" else "Quality OK",
                            style = MaterialTheme.typography.labelSmall,
                            color = if (q.passed && q.issues.isNullOrEmpty()) IosGreen else IosOrange,
                        )
                    }
                }
                Text(
                    text = when {
                        triage?.level == "low" -> "No strong signal in this clip"
                        triage?.level == "elevated" -> "Strong signal in this clip"
                        triage?.level == "moderate" && triage.topScore >= 0.35 -> "Moderate signal in this clip"
                        triage?.level == "retake" -> "Please record again"
                        else -> triage?.headline?.ifBlank { "Result unavailable" } ?: "Result unavailable"
                    },
                    style = MaterialTheme.typography.titleLarge,
                    color = MaterialTheme.colorScheme.onSurface,
                )
                if (triage != null && triage.action.isNotBlank()) {
                    Text(
                        text = when {
                            triage.level == "low" -> "A low score cannot rule out a condition."
                            triage.level == "elevated" -> "Record again in a quiet room. If scores stay high or you have symptoms, speak to a clinician."
                            else -> triage.action
                        },
                        style = MaterialTheme.typography.bodySmall,
                        color = IosSecondary,
                    )
                }
                if (!triage?.redFlags.isNullOrEmpty()) {
                    Surface(
                        color = IosRed.copy(alpha = 0.14f),
                        shape = ButtonShape,
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Text(
                            text = "Red flags: " + triage!!.redFlags!!.joinToString(", ").replace("_", " "),
                            style = MaterialTheme.typography.bodySmall,
                            fontWeight = FontWeight.SemiBold,
                            color = IosSoftRed,
                            modifier = Modifier.padding(10.dp),
                        )
                    }
                }
            }
        }

        // Confidence Bars / Screening Patterns
        if (heads.isNotEmpty()) {
            val flagged = heads.filter { it.value.score >= 0.35 }
            val visibleHeads = when {
                showAllPatterns -> heads
                flagged.isNotEmpty() -> flagged.take(3)
                else -> emptyList()
            }

            SectionLabel("Model scores")
            GroupedPanel {
                if (flagged.isEmpty() && !showAllPatterns) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 14.dp, vertical = 14.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween,
                    ) {
                        Text(
                            text = "All scores below 35",
                            style = MaterialTheme.typography.bodyMedium,
                            fontWeight = FontWeight.Medium,
                            color = IosGreen,
                        )
                        Text(
                            text = "out of 100",
                            style = MaterialTheme.typography.bodySmall,
                            color = IosSecondary,
                        )
                    }
                } else {
                    visibleHeads.forEachIndexed { idx, (key, head) ->
                        if (idx > 0) HairlineDivider()
                        PatternConfidenceRow(key = key, head = head)
                    }
                }

                if (heads.size > visibleHeads.size || showAllPatterns) {
                    HairlineDivider()
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clickable { showAllPatterns = !showAllPatterns }
                            .padding(horizontal = 14.dp, vertical = 12.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            text = if (showAllPatterns) "Show Less" else "All ${heads.size} scores",
                            style = MaterialTheme.typography.bodyMedium,
                            color = IosBlue,
                            fontWeight = FontWeight.Medium,
                        )
                        Icon(
                            imageVector = if (showAllPatterns) Icons.Default.KeyboardArrowUp else Icons.Default.KeyboardArrowDown,
                            contentDescription = null,
                            tint = IosBlue,
                            modifier = Modifier.size(18.dp),
                        )
                    }
                }
            }
        }

        Spacer(Modifier.height(4.dp))
        Button(
            onClick = { controller.goHome() },
            shape = ButtonShape,
            colors = ButtonDefaults.buttonColors(containerColor = IosBlue, contentColor = Color.White),
            modifier = Modifier
                .fillMaxWidth()
                .height(48.dp),
        ) {
            Text("Done", style = MaterialTheme.typography.labelLarge)
        }
        Spacer(Modifier.height(12.dp))
    }
}

@Composable
private fun MetricsTab(controller: AppController, result: ScreenResponseDto) {
    val cardiacMode = result.mode == "cardiac"
    val quietLimit = if (cardiacMode) -40.0 else -45.0
    val noiseLimit = if (cardiacMode) -20.0 else -35.0
    val snrLimit = if (cardiacMode) 5.0 else 8.0
    val heads = result.stage2?.entries?.sortedByDescending { it.value.score } ?: emptyList()
    var showValidation by remember { mutableStateOf(false) }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .navigationBarsPadding()
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        result.source?.let { source ->
            Text(if (source == "device") "Checked on this phone" else "Checked on the laptop",
                style = MaterialTheme.typography.bodySmall, color = IosSecondary)
        }
        result.quality?.let { q ->
            SectionLabel("Audio quality")
            GroupedPanel {
                GroupedValueRow("Duration", "${q.durationSec} s", if (q.durationSec >= 5) IosGreen else IosOrange)
                HairlineDivider()
                GroupedValueRow("Loudness", "${q.loudnessDb} dB", if (q.loudnessDb < quietLimit) IosOrange else IosGreen)
                HairlineDivider()
                GroupedValueRow("Noise floor", "${q.noiseFloorDb} dB", if (q.noiseFloorDb > noiseLimit) IosOrange else IosGreen)
                HairlineDivider()
                GroupedValueRow("SNR", "${q.snrDb} dB", if (q.snrDb < snrLimit) IosOrange else IosGreen)
                HairlineDivider()
                GroupedValueRow(
                    "Clipping",
                    "${(q.clippingRatio * 1000).roundToInt() / 10.0} %",
                    if (q.clippingRatio > 0.002) IosRed else IosGreen,
                )
                if (!q.issues.isNullOrEmpty() && !q.advice.isNullOrEmpty()) {
                    HairlineDivider()
                    Text(
                        text = q.advice!!.joinToString(" · "),
                        style = MaterialTheme.typography.bodySmall,
                        color = IosOrange,
                        modifier = Modifier.padding(14.dp),
                    )
                }
            }
        }

        result.biomarkers?.takeUnless { cardiacMode }?.let { b ->
            SectionLabel("Voice measurements")
            GroupedPanel {
                GroupedValueRow("Pitch median", "${fmt(b["pitch_median_hz"])} Hz")
                HairlineDivider()
                GroupedValueRow("Pitch range", "${fmt(b["pitch_range_hz"])} Hz")
                HairlineDivider()
                GroupedValueRow("Jitter", "${fmt(b["jitter_pct"])} %")
                HairlineDivider()
                GroupedValueRow("Shimmer", "${fmt(b["shimmer_pct"])} %")
                HairlineDivider()
                GroupedValueRow("HNR", "${fmt(b["hnr_db"])} dB")
                HairlineDivider()
                GroupedValueRow("Acoustic onsets", "${fmt(b["speech_rate_sps"])} /s")
                HairlineDivider()
                GroupedValueRow("Pauses", fmt(b["pause_count"]))
                HairlineDivider()
                GroupedValueRow("Voiced ratio", fmt(b["voiced_ratio"]))
            }
        }

        if (!controller.demo && result.quality?.passed == true && controller.baseline.isNotEmpty()) {
            SectionLabel("30-Day Baseline")
            GroupedPanel {
                controller.baseline.forEachIndexed { idx, metric ->
                    if (idx > 0) HairlineDivider()
                    BaselineMetricRow(metric)
                }
                HairlineDivider()
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable { controller.screen = AppScreen.History }
                        .padding(horizontal = 14.dp, vertical = 12.dp),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = "View history",
                        style = MaterialTheme.typography.bodyMedium,
                        color = IosBlue,
                        fontWeight = FontWeight.Medium,
                    )
                }
            }
        }

        if (heads.isNotEmpty()) {
            SectionLabel("About these scores")
            GroupedPanel {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable { showValidation = !showValidation }
                        .padding(horizontal = 14.dp, vertical = 12.dp),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = "Model test results",
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurface,
                    )
                    Icon(
                        imageVector = if (showValidation) Icons.Default.KeyboardArrowUp else Icons.Default.KeyboardArrowDown,
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.size(18.dp),
                    )
                }
                AnimatedVisibility(visible = showValidation) {
                    Column {
                        Text("AUC measures how well the model separated groups in testing. It is not your score. These models have no independent clinical validation.",
                            modifier = Modifier.padding(14.dp), style = MaterialTheme.typography.bodySmall, color = IosSecondary)
                        heads.forEach { (key, head) ->
                            HairlineDivider()
                            GroupedValueRow(
                                label = diseaseName(key, head),
                                value = "AUC ${head.evidence?.valAuc?.let { fmt(it) } ?: "—"}",
                                valueColor = IosSecondary,
                            )
                        }
                    }
                }
            }
        }

        Spacer(Modifier.height(12.dp))
    }
}

@Composable
private fun PatternConfidenceRow(key: String, head: HeadResultDto) {
    val pct = (head.score * 100).roundToInt()
    var expanded by remember(key) { mutableStateOf(false) }
    val color = scoreColor(head.score)
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clickable(enabled = !head.info?.summary.isNullOrBlank(),
                onClickLabel = if (expanded) "Hide description" else "Show description") { expanded = !expanded }
            .padding(horizontal = 14.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = diseaseName(key, head),
                style = MaterialTheme.typography.bodyMedium,
                fontWeight = FontWeight.Medium,
                color = MaterialTheme.colorScheme.onSurface,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.weight(1f).padding(end = 8.dp),
            )
            Text(
                text = "$pct/100",
                style = MaterialTheme.typography.bodyMedium.copy(fontFeatureSettings = "tnum"),
                fontWeight = FontWeight.SemiBold,
                color = color,
            )
            if (!head.info?.summary.isNullOrBlank()) {
                Icon(if (expanded) Icons.Default.KeyboardArrowUp else Icons.Default.KeyboardArrowDown,
                    contentDescription = null, tint = IosSecondary, modifier = Modifier.size(18.dp))
            }
        }
        ScoreBar(head.score)
        if (expanded) head.info?.summary?.let {
            Text(
                text = it,
                style = MaterialTheme.typography.bodySmall,
                color = IosSecondary,
            )
        }
    }
}

@Composable
private fun BaselineMetricRow(metric: BaselineMetric) {
    val color = when {
        metric.persistentShift -> IosOrange
        abs(metric.deltaPct) > 15 -> IosOrange
        else -> IosGreen
    }
    val valueText = if (metric.samples < 3) {
        "Collecting (${metric.samples})"
    } else {
        val flag = if (metric.persistentShift) " · Shift" else ""
        "${signed(metric.deltaPct)}%$flag"
    }
    GroupedValueRow(label = metric.label, value = valueText, valueColor = color)
}

private fun diseaseName(key: String, head: HeadResultDto): String =
    head.info?.name ?: key.replace("_", " ").replaceFirstChar { it.uppercase() }

private fun levelLabel(level: String?): String = when (level?.lowercase()) {
    "urgent" -> "Urgent Care"
    "elevated" -> "Elevated"
    "moderate" -> "Monitor"
    "retake" -> "Retake"
    "low" -> "Low signal"
    else -> "Unavailable"
}

private fun fmt(value: Double?): String =
    if (value == null) "-" else if (value == value.toInt().toDouble()) value.toInt().toString()
    else ((value * 100).roundToInt() / 100.0).toString()

private fun signed(value: Double): String {
    val rounded = (value * 10).roundToInt() / 10.0
    return if (rounded > 0) "+$rounded" else rounded.toString()
}
