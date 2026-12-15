package com.unscripted.voicevital

import android.app.Activity
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.core.view.WindowCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import com.unscripted.voicevital.ui.AppleBottomTabBar
import com.unscripted.voicevital.ui.AppleEaseOut
import com.unscripted.voicevital.ui.AppleModalScaleEnter
import com.unscripted.voicevital.ui.AppleModalScaleExit
import com.unscripted.voicevital.ui.AppleVoiceTheme
import com.unscripted.voicevital.ui.DialogShape
import com.unscripted.voicevital.ui.HistoryScreen
import com.unscripted.voicevital.ui.HomeScreen
import com.unscripted.voicevital.ui.IosAlertDialog
import com.unscripted.voicevital.ui.IosBlue
import com.unscripted.voicevital.ui.LocalIsDarkTheme
import com.unscripted.voicevital.ui.RecordScreen
import com.unscripted.voicevital.ui.ResultScreen
import com.unscripted.voicevital.ui.SettingsScreen
import com.unscripted.voicevital.ui.applePopTransition
import com.unscripted.voicevital.ui.applePushTransition
import com.unscripted.voicevital.ui.appleTabTransition
import com.unscripted.voicevital.ui.panelBorder

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.auto(android.graphics.Color.TRANSPARENT, android.graphics.Color.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.auto(android.graphics.Color.TRANSPARENT, android.graphics.Color.TRANSPARENT),
        )
        // adb shell am start -n com.unscripted.voicevital/.MainActivity --es action selftest
        val selfTest = intent?.getStringExtra("action") == "selftest"
        setContent {
            val context = LocalContext.current
            val controller = remember { AppController(context.applicationContext) }
            AppleVoiceTheme(appearance = controller.appearance) {
                ApplySystemBarAppearance()
                Surface(modifier = Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
                    AppRoot(controller, selfTest, lifecycle)
                }
            }
        }
    }
}

@Composable
private fun ApplySystemBarAppearance() {
    val view = LocalView.current
    val dark = LocalIsDarkTheme.current
    if (!view.isInEditMode) {
        SideEffect {
            val window = (view.context as? Activity)?.window ?: return@SideEffect
            val insetsController = WindowCompat.getInsetsController(window, view)
            insetsController.isAppearanceLightStatusBars = !dark
            insetsController.isAppearanceLightNavigationBars = !dark
        }
    }
}

private fun AppScreen.isRootTab(): Boolean =
    this == AppScreen.Home || this == AppScreen.History || this == AppScreen.Settings

@Composable
private fun AppRoot(controller: AppController, selfTest: Boolean, lifecycle: Lifecycle) {
    DisposableEffect(lifecycle, controller) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_RESUME) {
                controller.refreshModelAsync()
            }
        }
        lifecycle.addObserver(observer)
        onDispose { lifecycle.removeObserver(observer) }
    }

    LaunchedEffect(Unit) {
        if (selfTest) controller.runSelfTest()
    }

    BackHandler(enabled = controller.screen != AppScreen.Home && controller.screen != AppScreen.Record) {
        if (!controller.busy) {
            if (controller.screen == AppScreen.Result) {
                controller.goBackFromDetail()
            } else {
                controller.goHome()
            }
        }
    }

    Box(Modifier.fillMaxSize().background(MaterialTheme.colorScheme.background)) {
        AnimatedContent(
            targetState = controller.screen,
            transitionSpec = {
                val fromRoot = initialState.isRootTab()
                val toRoot = targetState.isRootTab()
                when {
                    fromRoot && toRoot -> appleTabTransition()
                    fromRoot && !toRoot -> applePushTransition(targetZIndex = 1f)
                    !fromRoot && toRoot -> applePopTransition(targetZIndex = -1f)
                    else -> applePushTransition(targetZIndex = 1f)
                }
            },
            label = "AppleNavigation",
        ) { target ->
            Box(
                Modifier
                    .fillMaxSize()
                    .background(MaterialTheme.colorScheme.background)
            ) {
                when (target) {
                    AppScreen.Home -> HomeScreen(controller)
                    AppScreen.Record -> RecordScreen(controller)
                    AppScreen.Result -> ResultScreen(controller)
                    AppScreen.History -> HistoryScreen(controller)
                    AppScreen.Settings -> SettingsScreen(controller)
                }
            }
        }

        // Floating Bottom Tab Bar rendered outside any Scaffold so root-to-detail transitions stay jank-free
        AnimatedVisibility(
            visible = controller.screen.isRootTab(),
            enter = fadeIn(tween(180, easing = AppleEaseOut)),
            exit = fadeOut(tween(140, easing = AppleEaseOut)),
            modifier = Modifier.align(Alignment.BottomCenter),
        ) {
            AppleBottomTabBar(
                currentScreen = controller.screen,
                enabled = !controller.busy,
                onSelect = { tab ->
                    if (controller.screen != tab) {
                        controller.screen = tab
                    }
                },
            )
        }

        controller.error?.let { message ->
            IosAlertDialog(
                title = "Screening Problem",
                message = message,
                confirmLabel = "OK",
                dismissLabel = null,
                onConfirm = { controller.dismissError() },
                onDismiss = { controller.dismissError() },
            )
        }

        AnimatedVisibility(
            visible = controller.busy,
            enter = AppleModalScaleEnter,
            exit = AppleModalScaleExit,
        ) {
            val interactionSource = remember { MutableInteractionSource() }
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(Color.Black.copy(alpha = 0.35f))
                    .clickable(
                        interactionSource = interactionSource,
                        indication = null,
                        onClick = {},
                    ),
                contentAlignment = Alignment.Center,
            ) {
                Surface(
                    shape = DialogShape,
                    color = MaterialTheme.colorScheme.surfaceContainerHigh,
                    border = panelBorder(),
                    modifier = Modifier
                        .padding(horizontal = 32.dp)
                        .widthIn(max = 280.dp),
                ) {
                    Column(
                        modifier = Modifier.padding(horizontal = 24.dp, vertical = 22.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.Center,
                    ) {
                        CircularProgressIndicator(
                            modifier = Modifier.size(30.dp),
                            color = IosBlue,
                            strokeWidth = 2.8.dp,
                        )
                        Spacer(Modifier.height(14.dp))
                        Text(
                            text = controller.busyLabel.ifBlank { "Analyzing..." },
                            style = MaterialTheme.typography.bodyMedium,
                            color = MaterialTheme.colorScheme.onSurface,
                            textAlign = TextAlign.Center,
                        )
                    }
                }
            }
        }
    }
}
