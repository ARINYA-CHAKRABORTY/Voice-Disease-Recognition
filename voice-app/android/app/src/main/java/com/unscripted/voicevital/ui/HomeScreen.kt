package com.unscripted.voicevital.ui

import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedContent
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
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
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Check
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
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.unscripted.voicevital.AppController
import com.unscripted.voicevital.AppScreen
import com.unscripted.voicevital.RecordingMode
import com.unscripted.voicevital.audio.AudioImporter
import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

@Composable
fun HomeScreen(controller: AppController) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var selectedSegment by rememberSaveable { mutableIntStateOf(0) }
    var recording by remember { mutableStateOf(false) }
    var confirmHeart by remember { mutableStateOf(false) }
    if (confirmHeart) IosAlertDialog(
        title = "Stethoscope required",
        message = "Use a heart sound file or a connected stethoscope. Speech and ordinary phone recordings are unsupported.",
        confirmLabel = "I have heart sounds",
        onConfirm = { confirmHeart = false; controller.selectMode(RecordingMode.Cardiac) },
        onDismiss = { confirmHeart = false }
    )
    var importError by remember { mutableStateOf<String?>(null) }

    val picker = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
        if (uri == null) return@rememberLauncherForActivityResult
        controller.busy = true
        controller.busyLabel = "Preparing audio..."
        scope.launch {
            val out = File(context.cacheDir, "import_${System.currentTimeMillis()}.wav")
            try {
                importError = null
                withContext(Dispatchers.IO) { AudioImporter.import(context, uri, out) }
                controller.busy = false
                controller.submit(out)
            } catch (e: Exception) {
                out.delete()
                controller.busy = false
                importError = e.message ?: "Could not read this audio file."
            }
        }
    }

    val statusLabel: String
    val statusColor: Color
    when {
        !controller.offline -> {
            statusLabel = "Server"
            statusColor = IosBlue
        }
        controller.modelLoaded -> {
            statusLabel = "Offline ready"
            statusColor = IosGreen
        }
        controller.securingModel -> {
            statusLabel = "Checking model"
            statusColor = IosBlue
        }
        controller.modelReady -> {
            statusLabel = "Offline"
            statusColor = IosGreen
        }
        else -> {
            statusLabel = "Model Missing"
            statusColor = IosOrange
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(MaterialTheme.colorScheme.background),
    ) {
        ScreenBar(
            title = "Voice Check",
            actions = {
                AppleStatusPill(
                    text = statusLabel,
                    color = statusColor,
                    modifier = Modifier
                        .padding(end = 8.dp)
                        .clickable {
                            if (controller.offline && controller.modelReady && !controller.modelLoaded && !controller.busy) {
                                controller.warmUpModel()
                            } else {
                                controller.screen = AppScreen.Settings
                            }
                        },
                )
            },
        )

        SectionPicker(
            options = listOf("Live Record", "Upload Audio"),
            selected = selectedSegment,
            onSelect = { if (!recording) selectedSegment = it },
        )

        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .navigationBarsPadding()
                .padding(start = 16.dp, end = 16.dp, top = 16.dp, bottom = 55.dp + 20.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            AnimatedContent(
                targetState = selectedSegment,
                transitionSpec = { appleSegmentTransition(targetState > initialState) },
                label = "VoiceCheckSegment",
            ) { segment ->
                if (segment == 0) {
                    LiveRecorderCard(controller = controller, onBusyChange = { recording = it })
                } else {
                    UploadAudioCard(
                        enabled = !controller.busy,
                        error = importError,
                        onPick = { picker.launch("audio/*") },
                    )
                }
            }

            SectionLabel("Recording type")
            GroupedPanel {
                ModeSelectRow(
                    icon = AppleIcons.Waveform,
                    badgeColor = IosTeal,
                    title = "Voice Screening",
                    subtitle = "Speak into the microphone",
                    selected = controller.mode == RecordingMode.Voice,
                    onClick = { if (!recording) controller.selectMode(RecordingMode.Voice) },
                )
                IndentedHairlineDivider()
                ModeSelectRow(
                    icon = AppleIcons.HeartPulse,
                    badgeColor = IosPink,
                    title = "Heart Sound",
                    subtitle = "Requires a stethoscope",
                    selected = controller.mode == RecordingMode.Cardiac,
                    onClick = { if (!recording) confirmHeart = true },
                )
            }

            SectionLabel("Symptoms (Optional)")
            GroupedPanel {
                GroupedToggleRow(
                    icon = AppleIcons.ShieldAlert,
                    badgeColor = IosOrange,
                    title = "Fever",
                    checked = controller.symptoms.fever,
                    onCheckedChange = { controller.symptoms = controller.symptoms.copy(fever = it) },
                )
                IndentedHairlineDivider()
                GroupedToggleRow(
                    icon = AppleIcons.Waveform,
                    badgeColor = IosOrange,
                    title = "Cough > 2 weeks",
                    checked = controller.symptoms.persistentCough,
                    onCheckedChange = { controller.symptoms = controller.symptoms.copy(persistentCough = it) },
                )
                IndentedHairlineDivider()
                GroupedToggleRow(
                    icon = AppleIcons.HeartPulse,
                    badgeColor = IosRed,
                    title = "Shortness of breath",
                    checked = controller.symptoms.shortnessOfBreath,
                    onCheckedChange = { controller.symptoms = controller.symptoms.copy(shortnessOfBreath = it) },
                )
                IndentedHairlineDivider()
                GroupedToggleRow(
                    icon = AppleIcons.HeartPulse,
                    badgeColor = IosRed,
                    title = "Chest pain",
                    checked = controller.symptoms.chestPain,
                    onCheckedChange = { controller.symptoms = controller.symptoms.copy(chestPain = it) },
                )
                IndentedHairlineDivider()
                GroupedToggleRow(
                    icon = AppleIcons.Mic,
                    badgeColor = IosRed,
                    title = "Sudden slurred speech",
                    checked = controller.symptoms.suddenSlurring,
                    onCheckedChange = { controller.symptoms = controller.symptoms.copy(suddenSlurring = it) },
                )
            }

            if (controller.symptoms.hasRedFlag) {
                Surface(
                    color = IosRed.copy(alpha = 0.14f),
                    shape = PanelShape,
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text(
                        text = "Red-flag symptom selected. Seek urgent medical care immediately.",
                        style = MaterialTheme.typography.bodySmall,
                        fontWeight = FontWeight.SemiBold,
                        color = IosSoftRed,
                        modifier = Modifier.padding(14.dp),
                    )
                }
            }

            Text(
                text = "Research screening aid · Not a medical diagnosis",
                style = MaterialTheme.typography.labelSmall,
                color = IosSecondary,
                textAlign = TextAlign.Center,
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(top = 4.dp),
            )
        }
    }
}

@Composable
private fun UploadAudioCard(
    enabled: Boolean,
    error: String?,
    onPick: () -> Unit,
) {
    GroupedPanel {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 22.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            IconBadge(icon = AppleIcons.UploadAudio, container = IosBlue)
            Spacer(Modifier.height(12.dp))
            Text(
                text = "Choose an audio file",
                style = MaterialTheme.typography.titleMedium,
                color = MaterialTheme.colorScheme.onSurface,
            )
            Spacer(Modifier.height(4.dp))
            Text(
                text = "WAV, M4A or MP3 · First 30 seconds",
                style = MaterialTheme.typography.bodySmall,
                color = IosSecondary,
                textAlign = TextAlign.Center,
            )
            if (error != null) {
                Spacer(Modifier.height(10.dp))
                Text(
                    text = error,
                    style = MaterialTheme.typography.bodySmall,
                    color = IosRed,
                    textAlign = TextAlign.Center,
                )
            }
            Spacer(Modifier.height(18.dp))
            Button(
                onClick = onPick,
                enabled = enabled,
                shape = ButtonShape,
                colors = ButtonDefaults.buttonColors(
                    containerColor = IosBlue,
                    contentColor = Color.White,
                ),
                modifier = Modifier
                    .fillMaxWidth()
                    .height(48.dp),
            ) {
                Text("Choose Audio File", style = MaterialTheme.typography.labelLarge)
            }
        }
    }
}

@Composable
private fun ModeSelectRow(
    icon: ImageVector,
    badgeColor: Color,
    title: String,
    subtitle: String,
    selected: Boolean,
    onClick: () -> Unit,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clickable(onClick = onClick)
            .heightIn(min = 46.dp)
            .padding(horizontal = 14.dp, vertical = 10.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        IconBadge(icon = icon, container = badgeColor)
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(1.dp)) {
            Text(
                text = title,
                style = MaterialTheme.typography.titleMedium.copy(fontSize = 15.sp, fontWeight = FontWeight.Normal),
                color = MaterialTheme.colorScheme.onSurface,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
            Text(
                text = subtitle,
                style = MaterialTheme.typography.bodySmall,
                color = IosSecondary,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
        }
        if (selected) {
            Icon(
                imageVector = Icons.Default.Check,
                contentDescription = "Selected",
                tint = IosBlue,
                modifier = Modifier.size(18.dp),
            )
        }
    }
}
