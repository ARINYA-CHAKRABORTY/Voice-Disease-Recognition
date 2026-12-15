package com.unscripted.voicevital.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.KeyboardArrowRight
import androidx.compose.material.icons.filled.Check
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.unscripted.voicevital.AppController

@Composable
fun SettingsScreen(controller: AppController) {
    var url by remember { mutableStateOf(controller.baseUrl) }
    var confirmServer by remember { mutableStateOf(false) }
    if (confirmServer) IosAlertDialog(
        title = "Send recordings to your laptop?",
        message = "Server mode sends audio and selected symptoms to the saved address. HTTP is unencrypted. Only use a trusted connection. Gemini only gets a fixed setup question.",
        confirmLabel = "Use server",
        onConfirm = { confirmServer = false; controller.chooseScoringMode("server") },
        onDismiss = { confirmServer = false }
    )
    var appearanceMenuOpen by remember { mutableStateOf(false) }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(MaterialTheme.colorScheme.background),
    ) {
        ScreenBar(title = "Settings")

        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .navigationBarsPadding()
                .padding(start = 16.dp, end = 16.dp, top = 16.dp, bottom = 55.dp + 20.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            SectionLabel("Appearance")
            GroupedPanel {
                Box(Modifier.fillMaxWidth()) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clickable { appearanceMenuOpen = true }
                            .heightIn(min = 46.dp)
                            .padding(horizontal = 14.dp, vertical = 10.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(12.dp),
                    ) {
                        IconBadge(icon = AppleIcons.AppearanceSunMoon, container = IosPink)
                        Text(
                            text = "Theme",
                            style = MaterialTheme.typography.titleMedium.copy(fontSize = 15.sp, fontWeight = FontWeight.Normal),
                            color = MaterialTheme.colorScheme.onSurface,
                            modifier = Modifier.weight(1f),
                        )
                        Text(
                            text = controller.appearance.label,
                            style = MaterialTheme.typography.bodyMedium,
                            color = IosSecondary,
                        )
                        Icon(
                            imageVector = Icons.AutoMirrored.Outlined.KeyboardArrowRight,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.size(18.dp),
                        )
                    }

                    DropdownMenu(
                        expanded = appearanceMenuOpen,
                        onDismissRequest = { appearanceMenuOpen = false },
                        shape = DropdownShape,
                        containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
                    ) {
                        Appearance.entries.forEach { option ->
                            val selected = controller.appearance == option
                            DropdownMenuItem(
                                text = {
                                    Text(
                                        text = option.label,
                                        style = MaterialTheme.typography.bodyMedium,
                                        fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal,
                                        color = if (selected) IosBlue else MaterialTheme.colorScheme.onSurface,
                                    )
                                },
                                trailingIcon = {
                                    if (selected) {
                                        Icon(
                                            imageVector = Icons.Default.Check,
                                            contentDescription = "Selected",
                                            tint = IosBlue,
                                            modifier = Modifier.size(18.dp),
                                        )
                                    }
                                },
                                onClick = {
                                    appearanceMenuOpen = false
                                    controller.chooseAppearance(option)
                                },
                            )
                        }
                    }
                }
            }

            SectionLabel("Where to analyze audio")
            GroupedPanel {
                GroupedToggleRow(
                    icon = AppleIcons.Chip,
                    badgeColor = IosGreen,
                    title = "On-Device Inference",
                    detail = if (controller.offline) "Offline on this phone" else "Audio and symptoms sent to laptop",
                    checked = controller.offline,
                    onCheckedChange = { offline ->
                        if (offline) controller.chooseScoringMode("ondevice") else confirmServer = true
                    },
                )

                if (controller.offline) {
                    IndentedHairlineDivider()
                    val modelStatus = when {
                        controller.modelLoaded -> "Loaded" to IosGreen
                        controller.securingModel -> "Checking" to IosBlue
                        controller.modelReady -> "Ready" to IosGreen
                        else -> "Missing" to IosOrange
                    }
                    GroupedActionRow(
                        icon = AppleIcons.Waveform,
                        badgeColor = IosTeal,
                        title = "Offline model",
                        detail = if (controller.modelReady) "Private app storage" else "Separate offline model required",
                        trailingText = modelStatus.first,
                        trailingColor = modelStatus.second,
                        showChevron = controller.modelReady && !controller.modelLoaded,
                        onClick = {
                            controller.refreshModel()
                            if (controller.modelReady && !controller.modelLoaded && !controller.busy) {
                                controller.warmUpModel()
                            }
                        },
                    )
                    if (controller.modelReady && !controller.modelLoaded) {
                        IndentedHairlineDivider()
                        GroupedActionRow(
                            icon = AppleIcons.Chip,
                            badgeColor = IosBlue,
                            title = "Load model now",
                            detail = "Speed up your first check",
                            onClick = { if (!controller.busy) controller.warmUpModel() },
                        )
                    }
                    IndentedHairlineDivider()
                    GroupedActionRow(
                        icon = AppleIcons.Mic,
                        badgeColor = IosOrange,
                        title = "Run Self-Test",
                        detail = "Try a sample without saving it",
                        onClick = {
                            if ((controller.modelReady || !controller.offline) && !controller.busy) {
                                controller.runSelfTest()
                            }
                        },
                    )
                } else {
                    IndentedHairlineDivider()
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 14.dp, vertical = 12.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Text(
                            text = "Server URL",
                            style = MaterialTheme.typography.bodySmall,
                            color = IosSecondary,
                        )
                        OutlinedTextField(
                            value = url,
                            onValueChange = { url = it },
                            placeholder = { Text("http://192.168.1.20:8000/", style = MaterialTheme.typography.bodyMedium) },
                            singleLine = true,
                            shape = ButtonShape,
                            textStyle = MaterialTheme.typography.bodyMedium,
                            colors = OutlinedTextFieldDefaults.colors(
                                focusedBorderColor = IosBlue,
                                unfocusedBorderColor = MaterialTheme.colorScheme.outlineVariant,
                                focusedContainerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
                                unfocusedContainerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
                            ),
                            modifier = Modifier.fillMaxWidth(),
                        )
                    }
                    HairlineDivider()
                    GroupedActionRow(
                        icon = AppleIcons.ServerCloud,
                        badgeColor = IosBlue,
                        title = "Save & Test Connection",
                        detail = controller.connection,
                        onClick = {
                            controller.saveBaseUrl(url)
                            url = controller.baseUrl
                            controller.testConnection()
                        },
                    )
                }
            }

            SectionLabel("Setup help")
            GroupedPanel {
                GroupedActionRow(
                    icon = AppleIcons.ServerCloud, badgeColor = IosBlue,
                    title = "Gemini setup guide",
                    detail = if (controller.offline) "Saved offline · No data sent" else "Via laptop · No audio or results sent to Gemini",
                    onClick = { controller.setupHelp() }
                )
                controller.helpText?.let { guide ->
                    HairlineDivider()
                    Text(guide, modifier = Modifier.padding(14.dp), style = MaterialTheme.typography.bodyMedium)
                }
            }
            SectionLabel("About")
            GroupedPanel {
                GroupedValueRow("Voice Models", "10 patterns")
                HairlineDivider()
                GroupedValueRow("Heart Models", "5 patterns")
                HairlineDivider()
                GroupedValueRow("Purpose", "Research only")
            }
        }
    }
}
