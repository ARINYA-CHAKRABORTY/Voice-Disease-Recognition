package com.unscripted.voicevital.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.KeyboardArrowRight
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Search
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.SwipeToDismissBox
import androidx.compose.material3.SwipeToDismissBoxValue
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberSwipeToDismissBoxState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.unscripted.voicevital.AppController
import com.unscripted.voicevital.data.RecordingEntity
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.roundToInt

@Composable
fun HistoryScreen(controller: AppController) {
    val records = controller.history
    var searchQuery by remember { mutableStateOf("") }
    var filterIndex by remember { mutableIntStateOf(0) }
    var confirmClearAll by remember { mutableStateOf(false) }
    var pendingDeleteItem by remember { mutableStateOf<RecordingEntity?>(null) }

    val filtered = remember(records, searchQuery, filterIndex) {
        val q = searchQuery.trim().lowercase()
        records.filter { item ->
            val modeMatch = when (filterIndex) {
                1 -> item.mode != "cardiac"
                2 -> item.mode == "cardiac"
                else -> true
            }
            if (!modeMatch) return@filter false
            if (q.isEmpty()) return@filter true
            val dateText = SimpleDateFormat("d MMM yyyy HH:mm", Locale.getDefault())
                .format(Date(item.createdAt)).lowercase()
            val cond = (item.topCondition ?: "").replace("_", " ").lowercase()
            val headline = item.triageHeadline.lowercase()
            val level = item.triageLevel.lowercase()
            cond.contains(q) || headline.contains(q) || level.contains(q) || dateText.contains(q)
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(MaterialTheme.colorScheme.background),
    ) {
        ScreenBar(
            title = "History",
            actions = {
                if (records.isNotEmpty()) {
                    TextButton(onClick = { confirmClearAll = true }) {
                        Text("Clear", style = MaterialTheme.typography.bodyLarge, color = IosRed)
                    }
                }
            },
        )

        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .navigationBarsPadding()
                .padding(start = 16.dp, end = 16.dp, top = 12.dp, bottom = 55.dp + 20.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            if (records.isEmpty()) {
                GroupedPanel {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 20.dp, vertical = 32.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                    ) {
                        IconBadge(icon = AppleIcons.HistoryClock, container = IosBlue)
                        Spacer(Modifier.height(12.dp))
                        Text(
                            text = "No results yet",
                            style = MaterialTheme.typography.titleMedium,
                            color = MaterialTheme.colorScheme.onSurface,
                        )
                        Spacer(Modifier.height(4.dp))
                        Text(
                            text = "Your saved results will appear here.",
                            style = MaterialTheme.typography.bodySmall,
                            color = IosSecondary,
                            textAlign = TextAlign.Center,
                        )
                    }
                }
            } else {
                AppleSearchField(
                    query = searchQuery,
                    onQueryChange = { searchQuery = it },
                )

                SectionPicker(
                    options = listOf("All", "Voice", "Heart"),
                    selected = filterIndex,
                    onSelect = { filterIndex = it },
                    inTopChrome = false,
                )

                val scored = remember(filtered) {
                    filtered.filter { it.qualityPassed }.sortedBy { it.createdAt }
                }
                for ((mode, series) in scored.groupBy { it.mode }) {
                    SectionLabel(if (mode == "cardiac") "Heart model scores" else "Voice model scores")
                    TrendScrubberPanel(
                        ordered = series,
                        onOpen = { controller.openRecord(it) },
                    )
                }

                SectionLabel("Recent results")
                if (filtered.isEmpty()) {
                    GroupedPanel {
                        Text(
                            text = "No matching recordings",
                            style = MaterialTheme.typography.bodyMedium,
                            color = IosSecondary,
                            modifier = Modifier.padding(16.dp),
                        )
                    }
                } else {
                    GroupedPanel {
                        filtered.forEachIndexed { idx, entity ->
                            if (idx > 0) IndentedHairlineDivider()
                            SwipeableRecordRow(
                                entity = entity,
                                onOpen = { controller.openRecord(entity) },
                                onRequestDelete = { pendingDeleteItem = entity },
                            )
                        }
                    }
                }
            }
        }
    }

    if (confirmClearAll) {
        IosAlertDialog(
            title = "Clear All History?",
            message = "This permanently removes all saved screenings and your 30-day baseline.",
            confirmLabel = "Delete All",
            confirmDestructive = true,
            onConfirm = {
                confirmClearAll = false
                controller.deleteHistory()
            },
            onDismiss = { confirmClearAll = false },
        )
    }

    pendingDeleteItem?.let { item ->
        val dateText = SimpleDateFormat("d MMM, HH:mm", Locale.getDefault()).format(Date(item.createdAt))
        IosAlertDialog(
            title = "Delete result?",
            message = "Remove the result from $dateText?",
            confirmLabel = "Delete",
            confirmDestructive = true,
            onConfirm = {
                pendingDeleteItem = null
                controller.deleteRecord(item.id)
            },
            onDismiss = { pendingDeleteItem = null },
        )
    }
}

@Composable
private fun AppleSearchField(query: String, onQueryChange: (String) -> Unit) {
    Surface(
        shape = PanelShape,
        color = MaterialTheme.colorScheme.surfaceContainerHigh,
        modifier = Modifier
            .fillMaxWidth()
            .height(38.dp),
    ) {
        Row(
            modifier = Modifier
                .fillMaxSize()
                .padding(horizontal = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Icon(
                imageVector = Icons.Default.Search,
                contentDescription = "Search",
                tint = IosSecondary,
                modifier = Modifier.size(18.dp),
            )
            Box(Modifier.weight(1f), contentAlignment = Alignment.CenterStart) {
                if (query.isEmpty()) {
                    Text(
                        text = "Search results",
                        style = MaterialTheme.typography.bodyMedium,
                        color = IosSecondary,
                    )
                }
                BasicTextField(
                    value = query,
                    onValueChange = onQueryChange,
                    singleLine = true,
                    textStyle = MaterialTheme.typography.bodyMedium.copy(
                        color = MaterialTheme.colorScheme.onSurface,
                    ),
                    cursorBrush = SolidColor(IosBlue),
                    modifier = Modifier.fillMaxWidth(),
                )
            }
            if (query.isNotEmpty()) {
                IconButton(
                    onClick = { onQueryChange("") },
                    modifier = Modifier.size(24.dp),
                ) {
                    Icon(
                        imageVector = Icons.Default.Close,
                        contentDescription = "Clear search",
                        tint = IosSecondary,
                        modifier = Modifier.size(16.dp),
                    )
                }
            }
        }
    }
}

@Composable
private fun TrendScrubberPanel(
    ordered: List<RecordingEntity>,
    onOpen: (RecordingEntity) -> Unit,
) {
    var selectedIdx by remember(ordered.size) { mutableIntStateOf(ordered.lastIndex.coerceAtLeast(0)) }
    val clampedIdx = selectedIdx.coerceIn(0, ordered.lastIndex)
    val selected = ordered[clampedIdx]
    val dateLabel = SimpleDateFormat("d MMM, HH:mm", Locale.getDefault()).format(Date(selected.createdAt))
    val lineColor = IosBlue
    val thresholdColor = MaterialTheme.colorScheme.outlineVariant
    val pointColors = ordered.map { levelColor(it.triageLevel) }

    GroupedPanel {
        Column(Modifier.padding(14.dp)) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clickable { onOpen(selected) },
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column {
                    Text(
                        text = dateLabel,
                        style = MaterialTheme.typography.titleSmall,
                        color = MaterialTheme.colorScheme.onSurface,
                    )
                    Text(
                        text = selected.topCondition?.takeIf { selected.topScore >= .35 && selected.triageLevel != "urgent" }?.let(::prettyConditionName)
                            ?: selected.triageHeadline,
                        style = MaterialTheme.typography.bodySmall,
                        color = IosSecondary,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                AppleStatusPill(
                    text = "${(selected.topScore * 100).roundToInt()}/100",
                    color = levelColor(selected.triageLevel),
                )
            }

            Spacer(Modifier.height(12.dp))

            Canvas(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(96.dp)
                    .padding(horizontal = 4.dp),
            ) {
                val thresholdY = size.height - 0.35f * size.height
                drawLine(
                    color = thresholdColor,
                    start = Offset(0f, thresholdY),
                    end = Offset(size.width, thresholdY),
                    strokeWidth = 1.5f,
                    pathEffect = PathEffect.dashPathEffect(floatArrayOf(8f, 8f)),
                )
                val stepX = if (ordered.size > 1) size.width / (ordered.size - 1) else size.width
                var previous: Offset? = null
                ordered.forEachIndexed { index, entity ->
                    val x = if (ordered.size > 1) index * stepX else size.width / 2f
                    val y = size.height - entity.topScore.coerceIn(0.0, 1.0).toFloat() * size.height
                    val pt = Offset(x, y)
                    previous?.let { prev ->
                        drawLine(
                            color = lineColor,
                            start = prev,
                            end = pt,
                            strokeWidth = 4f,
                            cap = StrokeCap.Round,
                        )
                    }
                    val radius = if (index == clampedIdx) 9f else 5.5f
                    drawCircle(color = pointColors[index], radius = radius, center = pt)
                    previous = pt
                }
            }

            if (ordered.size > 1) {
                Spacer(Modifier.height(4.dp))
                Slider(
                    value = clampedIdx.toFloat(),
                    onValueChange = { selectedIdx = it.roundToInt().coerceIn(0, ordered.lastIndex) },
                    valueRange = 0f..ordered.lastIndex.toFloat(),
                    steps = (ordered.size - 2).coerceAtLeast(0),
                    colors = SliderDefaults.colors(
                        thumbColor = IosBlue,
                        activeTrackColor = IosBlue,
                        inactiveTrackColor = MaterialTheme.colorScheme.surfaceContainerHighest,
                    ),
                    modifier = Modifier.fillMaxWidth(),
                )
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun SwipeableRecordRow(
    entity: RecordingEntity,
    onOpen: () -> Unit,
    onRequestDelete: () -> Unit,
) {
    val dismissState = rememberSwipeToDismissBoxState(
        confirmValueChange = { value ->
            if (value == SwipeToDismissBoxValue.EndToStart) {
                onRequestDelete()
            }
            false
        },
    )

    SwipeToDismissBox(
        state = dismissState,
        enableDismissFromStartToEnd = false,
        backgroundContent = {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(IosRed)
                    .padding(horizontal = 18.dp),
                contentAlignment = Alignment.CenterEnd,
            ) {
                Icon(
                    imageVector = Icons.Default.Delete,
                    contentDescription = "Delete",
                    tint = Color.White,
                    modifier = Modifier.size(20.dp),
                )
            }
        },
    ) {
        val isCardiac = entity.mode == "cardiac"
        val dateText = SimpleDateFormat("d MMM, HH:mm", Locale.getDefault()).format(Date(entity.createdAt))
        val title = entity.topCondition?.takeIf { entity.topScore >= .35 && entity.triageLevel != "urgent" }?.let(::prettyConditionName)
            ?: entity.triageHeadline.ifBlank { "Voice Screening" }
        val pct = (entity.topScore * 100).roundToInt()

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .background(MaterialTheme.colorScheme.surfaceContainer)
                .clickable(onClick = onOpen)
                .heightIn(min = 52.dp)
                .padding(horizontal = 14.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            IconBadge(
                icon = if (isCardiac) AppleIcons.HeartPulse else AppleIcons.Waveform,
                container = if (isCardiac) IosPink else IosTeal,
            )
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(1.dp)) {
                Text(
                    text = title,
                    style = MaterialTheme.typography.titleMedium.copy(fontSize = 15.sp, fontWeight = FontWeight.Normal),
                    color = MaterialTheme.colorScheme.onSurface,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                Text(
                    text = "$dateText · ${if (isCardiac) "Heart" else "Voice"} · ${if (entity.qualityPassed) "$pct/100" else "Unscored"}",
                    style = MaterialTheme.typography.bodySmall,
                    color = IosSecondary,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            AppleStatusPill(
                text = shortLevel(entity.triageLevel),
                color = levelColor(entity.triageLevel),
            )
            Icon(
                imageVector = Icons.AutoMirrored.Outlined.KeyboardArrowRight,
                contentDescription = null,
                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.size(18.dp),
            )
        }
    }
}

private fun shortLevel(level: String): String = when (level.lowercase()) {
    "urgent" -> "Urgent"
    "elevated" -> "Elevated"
    "moderate" -> "Monitor"
    "retake" -> "Retake"
    "low" -> "Low signal"
    else -> "Unavailable"
}

private fun prettyConditionName(key: String): String = when (key.lowercase()) {
    "covid19" -> "COVID-19"
    "parkinsons" -> "Parkinson's"
    "cld" -> "Chronic Lung Disease"
    "dysarthria" -> "Dysarthria"
    "depression" -> "Depression"
    "stuttering" -> "Stuttering"
    "asthma" -> "Asthma"
    "pneumonia" -> "Pneumonia"
    "chronic_bronchitis" -> "Chronic Bronchitis"
    "emphysema" -> "Emphysema"
    "aortic_stenosis" -> "Aortic Stenosis"
    "aortic_regurgitation" -> "Aortic Regurgitation"
    "mitral_regurgitation" -> "Mitral Regurgitation"
    "mitral_stenosis" -> "Mitral Stenosis"
    "multi_valvular" -> "Multi-Valvular"
    else -> key.replace("_", " ").replaceFirstChar { it.uppercase() }
}
