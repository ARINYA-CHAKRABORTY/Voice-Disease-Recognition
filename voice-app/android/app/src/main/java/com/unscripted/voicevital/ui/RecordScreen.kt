package com.unscripted.voicevital.ui

import android.Manifest
import android.content.pm.PackageManager
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.scale
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import com.unscripted.voicevital.AppController
import com.unscripted.voicevital.RecordingMode
import com.unscripted.voicevital.audio.LevelUpdate
import com.unscripted.voicevital.audio.WavRecorder
import com.unscripted.voicevital.audio.WavUtils
import java.io.File
import java.util.Locale
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.withContext

private data class RecordingPrompt(val title: String, val hint: String, val seconds: Int)

private val voicePrompts = listOf(
    RecordingPrompt("Sustained vowel", "Say a steady \"aaaa\"", 10),
    RecordingPrompt("Counting", "Count slowly 1 to 20", 10),
    RecordingPrompt("Deep breath", "Deep breath, then one cough", 10),
)

private val cardiacPrompts = listOf(
    RecordingPrompt("Heart sounds", "Hold stethoscope steady on chest", 20),
)

private const val WAVEFORM_BARS = 46

@Composable
fun LiveRecorderCard(
    controller: AppController,
    onBusyChange: (Boolean) -> Unit = {},
) {
    val context = LocalContext.current
    val recordingsDir = remember(context) {
        File(context.filesDir, "recordings").apply { mkdirs() }
    }
    val prompts = if (controller.mode == RecordingMode.Voice) voicePrompts else cardiacPrompts
    val totalSeconds = prompts.sumOf { it.seconds }

    var running by remember { mutableStateOf(false) }
    var cancelled by remember { mutableStateOf(false) }
    var submitAfterStop by remember { mutableStateOf(false) }
    var elapsed by remember { mutableStateOf(0.0) }
    var levelDb by remember { mutableStateOf(-90f) }
    var noiseDb by remember { mutableStateOf(-90f) }
    var clipping by remember { mutableStateOf(false) }
    var localError by remember { mutableStateOf<String?>(null) }
    var recordedFile by remember { mutableStateOf<File?>(null) }
    var recordedDuration by remember { mutableStateOf(0.0) }

    val bars = remember {
        mutableStateListOf<Float>().apply { repeat(WAVEFORM_BARS) { add(0.06f) } }
    }
    val recorder = remember { WavRecorder() }
    val levels = remember { MutableStateFlow(LevelUpdate(0.0, -90f, -90f, -90f, false)) }

    DisposableEffect(Unit) {
        onDispose {
            cancelled = true
            recorder.stop()
            recordedFile?.delete()
            recordedFile = null
        }
    }

    // Clear any unsubmitted clip if the user switches Voice <-> Heart mode
    LaunchedEffect(controller.mode) {
        if (!running) {
            recordedFile?.delete()
            recordedFile = null
            recordedDuration = 0.0
            elapsed = 0.0
            for (i in bars.indices) bars[i] = 0.06f
        }
    }

    LaunchedEffect(running) {
        onBusyChange(running)
    }

    LaunchedEffect(Unit) {
        withContext(Dispatchers.IO) {
            val cutoff = System.currentTimeMillis() - 5 * 60 * 1000L
            recordingsDir.listFiles()?.forEach { f ->
                if (f.isFile && f.name.endsWith(".wav") && f.lastModified() < cutoff) {
                    f.delete()
                }
            }
        }
        levels.collect { u ->
            elapsed = u.elapsedSec
            levelDb = u.levelDb
            noiseDb = u.noiseFloorDb
            clipping = u.clipping
            val amp = ((u.levelDb + 62f) / 56f).coerceIn(0.07f, 1.0f)
            if (bars.size >= WAVEFORM_BARS) bars.removeAt(0)
            bars.add(amp)
        }
    }

    val permissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            recordedFile?.delete()
            recordedFile = null
            recordedDuration = 0.0
            cancelled = false
            submitAfterStop = false
            running = true
        } else {
            localError = "Microphone permission is required."
        }
    }

    val startRecording: () -> Unit = {
        if (!running && !controller.busy) {
            val granted = ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) ==
                PackageManager.PERMISSION_GRANTED
            if (!granted) {
                permissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
            } else {
                recordedFile?.delete()
                recordedFile = null
                recordedDuration = 0.0
                cancelled = false
                submitAfterStop = false
                running = true
            }
        }
    }

    LaunchedEffect(running) {
        if (!running) return@LaunchedEffect
        localError = null
        elapsed = 0.0
        for (i in bars.indices) bars[i] = 0.06f
        recordingsDir.mkdirs()
        val file = File(recordingsDir, "screen_${System.currentTimeMillis()}.wav")
        val stats = try {
            withContext(Dispatchers.IO) {
                recorder.record(file, totalSeconds) { update -> levels.value = update }
            }
        } catch (e: Exception) {
            if (e is kotlinx.coroutines.CancellationException) {
                file.delete()
                throw e
            }
            android.util.Log.e("VoiceVital", "Recording failed", e)
            running = false
            submitAfterStop = false
            file.delete()
            if (!cancelled) {
                localError = e.message ?: "Recording failed."
            }
            return@LaunchedEffect
        }
        running = false
        if (cancelled) {
            file.delete()
            submitAfterStop = false
            return@LaunchedEffect
        }
        if (stats.durationSec < 1.0) {
            localError = "Record for at least one second."
            file.delete()
            submitAfterStop = false
            return@LaunchedEffect
        }
        if (!file.exists() || file.length() <= WavUtils.HEADER_BYTES) {
            file.delete()
            localError = "The recording saved no audio samples. Please try again."
            submitAfterStop = false
            return@LaunchedEffect
        }
        if (submitAfterStop) {
            submitAfterStop = false
            recordedFile = null
            recordedDuration = 0.0
            controller.submit(file)
        } else {
            recordedFile = file
            recordedDuration = stats.durationSec
            elapsed = stats.durationSec
        }
    }

    val promptIndex = run {
        var acc = 0
        for ((i, p) in prompts.withIndex()) {
            acc += p.seconds
            if (elapsed < acc) return@run i
        }
        prompts.lastIndex
    }
    val prompt = prompts[promptIndex]

    val cardiac = controller.mode == RecordingMode.Cardiac
    val noisy = noiseDb > if (cardiac) -20f else -35f
    val tooQuiet = levelDb < if (cardiac) -40f else -45f

    val qualityHint: Pair<String, Color> = when {
        running && clipping -> "Clipping" to IosRed
        running && noisy -> "Too noisy" to IosOrange
        running && tooQuiet -> "Too quiet" to IosOrange
        running -> "Good level" to IosGreen
        recordedFile != null -> "Ready (${formatTimer(recordedDuration)})" to IosGreen
        else -> "Find a quiet room" to IosSecondary
    }

    GroupedPanel {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 16.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            // Top prompt & mic-quality hint row
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = if (running) "${promptIndex + 1}/${prompts.size} · ${prompt.hint}"
                    else if (recordedFile != null) "Recording captured"
                    else prompt.hint,
                    style = MaterialTheme.typography.bodySmall,
                    fontWeight = FontWeight.Medium,
                    color = if (running) MaterialTheme.colorScheme.onSurface else IosSecondary,
                    modifier = Modifier.weight(1f).padding(end = 8.dp),
                )
                AppleStatusPill(
                    text = qualityHint.first,
                    color = qualityHint.second,
                )
            }

            Spacer(Modifier.height(18.dp))

            // Apple Voice Memos live waveform
            AppleWaveformCanvas(
                bars = bars,
                active = running,
                clipping = clipping,
                hasClip = recordedFile != null,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(84.dp),
            )

            Spacer(Modifier.height(14.dp))

            // Tabular MM:SS.d timer
            val displaySec = if (running) elapsed else if (recordedFile != null) recordedDuration else 0.0
            Row(
                verticalAlignment = Alignment.Bottom,
                horizontalArrangement = Arrangement.Center,
            ) {
                Text(
                    text = formatTimer(displaySec),
                    style = MaterialTheme.typography.headlineLarge.copy(
                        fontSize = 36.sp,
                        fontWeight = FontWeight.SemiBold,
                        fontFeatureSettings = "tnum",
                        letterSpacing = (-0.5).sp,
                    ),
                    color = MaterialTheme.colorScheme.onSurface,
                )
                Spacer(Modifier.width(6.dp))
                Text(
                    text = "/ ${formatWholeTimer(totalSeconds)}",
                    style = MaterialTheme.typography.bodySmall.copy(fontFeatureSettings = "tnum"),
                    color = IosSecondary,
                    modifier = Modifier.padding(bottom = 5.dp),
                )
            }

            Spacer(Modifier.height(18.dp))

            // Crisp #FF3B30 / #FF375F Apple Record button with scale & pulse
            AppleRecordButton(
                recording = running,
                enabled = !controller.busy,
                onClick = {
                    if (running) {
                        submitAfterStop = false
                        recorder.stop()
                    } else {
                        startRecording()
                    }
                },
            )

            if (recordedFile != null && !running) {
                Spacer(Modifier.height(6.dp))
                TextButton(
                    onClick = {
                        recordedFile?.delete()
                        recordedFile = null
                        recordedDuration = 0.0
                        elapsed = 0.0
                        for (i in bars.indices) bars[i] = 0.06f
                    },
                ) {
                    Text("Retake", style = MaterialTheme.typography.bodySmall, color = IosSecondary)
                }
            } else {
                Spacer(Modifier.height(14.dp))
            }

            if (localError != null) {
                Text(
                    text = localError!!,
                    style = MaterialTheme.typography.bodySmall,
                    color = IosRed,
                    textAlign = TextAlign.Center,
                    modifier = Modifier.padding(bottom = 10.dp),
                )
            }

            // Primary 8.dp-rounded #0A84FF / #007AFF button
            val canAnalyze = (recordedFile != null && !running && !controller.busy) ||
                (running && elapsed >= 1.2 && !controller.busy)
            Button(
                onClick = {
                    if (running) {
                        submitAfterStop = true
                        recorder.stop()
                    } else {
                        val file = recordedFile
                        if (file != null && file.exists() && file.length() > WavUtils.HEADER_BYTES) {
                            recordedFile = null
                            recordedDuration = 0.0
                            controller.submit(file)
                        }
                    }
                },
                enabled = canAnalyze,
                shape = ButtonShape,
                colors = ButtonDefaults.buttonColors(
                    containerColor = IosBlue,
                    contentColor = Color.White,
                    disabledContainerColor = MaterialTheme.colorScheme.surfaceContainerHighest,
                    disabledContentColor = IosSecondary,
                ),
                modifier = Modifier
                    .fillMaxWidth()
                    .height(48.dp),
            ) {
                Text(
                    text = if (running) "Stop & Analyze" else "Analyze Recording",
                    style = MaterialTheme.typography.labelLarge,
                )
            }
        }
    }
}

@Composable
private fun AppleWaveformCanvas(
    bars: List<Float>,
    active: Boolean,
    clipping: Boolean,
    hasClip: Boolean,
    modifier: Modifier = Modifier,
) {
    val activeColor = when {
        active && clipping -> IosRed
        active -> IosPink
        hasClip -> IosTeal
        else -> MaterialTheme.colorScheme.outline.copy(alpha = 0.45f)
    }
    val axisColor = MaterialTheme.colorScheme.outlineVariant

    Canvas(modifier = modifier) {
        val midY = size.height / 2f
        drawLine(
            color = axisColor,
            start = Offset(0f, midY),
            end = Offset(size.width, midY),
            strokeWidth = 1f,
        )
        val count = bars.size.coerceAtLeast(1)
        val step = size.width / count
        val barWidth = (step * 0.56f).coerceIn(2.5f, 8f)
        bars.forEachIndexed { index, amp ->
            val h = (amp * size.height * 0.88f).coerceAtLeast(4f)
            val x = index * step + (step - barWidth) / 2f
            val y = (size.height - h) / 2f
            drawRoundRect(
                color = activeColor,
                topLeft = Offset(x, y),
                size = Size(barWidth, h),
                cornerRadius = CornerRadius(barWidth / 2f, barWidth / 2f),
            )
        }
    }
}

@Composable
private fun AppleRecordButton(
    recording: Boolean,
    enabled: Boolean,
    onClick: () -> Unit,
) {
    val recordColor = if (LocalIsDarkTheme.current) Color(0xFFFF375F) else Color(0xFFFF3B30)
    val ringColor = MaterialTheme.colorScheme.outline.copy(alpha = 0.6f)
    val innerSize by animateDpAsState(
        targetValue = if (recording) 24.dp else 54.dp,
        animationSpec = spring(dampingRatio = Spring.DampingRatioNoBouncy, stiffness = 460f),
        label = "RecordInnerSize",
    )
    val innerCorner by animateDpAsState(
        targetValue = if (recording) 6.dp else 27.dp,
        animationSpec = spring(dampingRatio = Spring.DampingRatioNoBouncy, stiffness = 460f),
        label = "RecordInnerCorner",
    )
    val buttonScale by animateFloatAsState(
        targetValue = if (recording) 1.05f else 1f,
        animationSpec = spring(dampingRatio = Spring.DampingRatioNoBouncy, stiffness = 420f),
        label = "RecordButtonScale",
    )

    val pulseTransition = rememberInfiniteTransition(label = "RecordPulse")
    val pulseScale by pulseTransition.animateFloat(
        initialValue = 1f,
        targetValue = 1.32f,
        animationSpec = infiniteRepeatable(
            animation = tween(1100, easing = LinearEasing),
            repeatMode = RepeatMode.Restart,
        ),
        label = "PulseScale",
    )
    val pulseAlpha by pulseTransition.animateFloat(
        initialValue = 0.35f,
        targetValue = 0f,
        animationSpec = infiniteRepeatable(
            animation = tween(1100, easing = LinearEasing),
            repeatMode = RepeatMode.Restart,
        ),
        label = "PulseAlpha",
    )

    val interaction = remember { MutableInteractionSource() }
    Box(
        contentAlignment = Alignment.Center,
        modifier = Modifier
            .size(84.dp)
            .clickable(
                interactionSource = interaction,
                indication = null,
                enabled = enabled,
                onClick = onClick,
            ),
    ) {
        if (recording) {
            Box(
                modifier = Modifier
                    .size(66.dp)
                    .scale(pulseScale)
                    .clip(CircleShape)
                    .background(recordColor.copy(alpha = pulseAlpha)),
            )
        }
        Surface(
            modifier = Modifier
                .size(68.dp)
                .scale(buttonScale),
            shape = CircleShape,
            color = Color.Transparent,
            border = BorderStroke(2.5.dp, if (recording) recordColor.copy(alpha = 0.45f) else ringColor),
        ) {
            Box(contentAlignment = Alignment.Center) {
                Box(
                    modifier = Modifier
                        .size(innerSize)
                        .clip(RoundedCornerShape(innerCorner))
                        .background(if (enabled) recordColor else recordColor.copy(alpha = 0.4f)),
                )
            }
        }
    }
}

private fun formatTimer(seconds: Double): String {
    val safe = seconds.coerceAtLeast(0.0)
    val totalTenths = (safe * 10.0).toInt()
    val tenths = totalTenths % 10
    val totalSecs = totalTenths / 10
    val mins = totalSecs / 60
    val secs = totalSecs % 60
    return String.format(Locale.US, "%02d:%02d.%d", mins, secs, tenths)
}

private fun formatWholeTimer(totalSeconds: Int): String {
    val mins = totalSeconds / 60
    val secs = totalSeconds % 60
    return String.format(Locale.US, "%02d:%02d", mins, secs)
}

@Composable
fun RecordScreen(controller: AppController) {
    BackHandler(enabled = !controller.busy) {
        controller.goHome()
    }
    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(MaterialTheme.colorScheme.background),
    ) {
        ScreenBar(
            title = if (controller.mode == RecordingMode.Voice) "Voice Check" else "Heart Check",
            onBack = { if (!controller.busy) controller.goHome() },
        )
        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .navigationBarsPadding()
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            LiveRecorderCard(controller = controller)
        }
    }
}
