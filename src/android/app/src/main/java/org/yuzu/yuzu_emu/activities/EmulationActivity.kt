// SPDX-FileCopyrightText: Copyright 2026 suyu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

package org.yuzu.yuzu_emu.activities

import android.annotation.SuppressLint
import android.app.Activity
import android.app.PendingIntent
import android.app.PictureInPictureParams
import android.app.RemoteAction
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.res.Configuration
import android.graphics.Rect
import android.graphics.drawable.Icon
import android.hardware.input.InputManager
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.nfc.NfcAdapter
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.SystemClock
import androidx.navigation.NavOptions
import org.yuzu.yuzu_emu.fragments.EmulationFragment
import org.yuzu.yuzu_emu.utils.CrashReporter
import org.yuzu.yuzu_emu.utils.CustomSettingsHandler
import android.util.Rational
import android.view.InputDevice
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.Surface
import android.view.View
import android.view.inputmethod.InputMethodManager
import android.widget.Toast
import androidx.activity.viewModels
import androidx.appcompat.app.AppCompatActivity
import org.yuzu.yuzu_emu.ui.theme.SakuraActivity

import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.navigation.fragment.NavHostFragment
import androidx.preference.PreferenceManager
import org.yuzu.yuzu_emu.NativeLibrary
import org.yuzu.yuzu_emu.R
import org.yuzu.yuzu_emu.YuzuApplication
import org.yuzu.yuzu_emu.databinding.ActivityEmulationBinding
import org.yuzu.yuzu_emu.dialogs.NetPlayDialog
import org.yuzu.yuzu_emu.features.input.NativeInput
import org.yuzu.yuzu_emu.features.settings.model.BooleanSetting
import org.yuzu.yuzu_emu.features.settings.model.IntSetting
import org.yuzu.yuzu_emu.features.settings.model.Settings
import org.yuzu.yuzu_emu.features.stats.PlaytimeStore
import org.yuzu.yuzu_emu.model.EmulationViewModel
import org.yuzu.yuzu_emu.model.Game
import org.yuzu.yuzu_emu.network.DiscordPresence
import org.yuzu.yuzu_emu.network.NetPlayManager
import org.yuzu.yuzu_emu.utils.InputHandler
import org.yuzu.yuzu_emu.utils.Log
import org.yuzu.yuzu_emu.utils.MemoryPressure
import org.yuzu.yuzu_emu.utils.MemoryUtil
import org.yuzu.yuzu_emu.utils.NativeConfig
import org.yuzu.yuzu_emu.utils.NfcReader
import org.yuzu.yuzu_emu.utils.ParamPackage
import org.yuzu.yuzu_emu.utils.SuyuMotion
import java.text.NumberFormat
import kotlin.math.roundToInt
import org.yuzu.yuzu_emu.utils.ForegroundService
import androidx.core.os.BundleCompat

class EmulationActivity : SakuraActivity(),
    SensorEventListener, InputManager.InputDeviceListener {
    /** A running game must never be torn down to recolour chrome. */
    override val recreateOnThemeChange = false
    private lateinit var binding: ActivityEmulationBinding

    var isActivityRecreated = false
    private lateinit var nfcReader: NfcReader
    private lateinit var inputManager: InputManager

    private val gyro = FloatArray(3)
    private val accel = FloatArray(3)
    private var motionTimestamp: Long = 0
    private var flipMotionOrientation: Boolean = false

    // Sensor callbacks run here instead of on the main looper that dispatches touch and draws.
    private val motionThread = HandlerThread("Motion").apply { start() }
    private val motionHandler = Handler(motionThread.looper)

    private val actionPause = "ACTION_EMULATOR_PAUSE"
    private val actionPlay = "ACTION_EMULATOR_PLAY"
    private val actionMute = "ACTION_EMULATOR_MUTE"
    private val actionUnmute = "ACTION_EMULATOR_UNMUTE"

    private val emulationViewModel: EmulationViewModel by viewModels()

    private var foregroundService: Intent? = null
    private val mainHandler = Handler(Looper.getMainLooper())
    private var pendingRomSwapIntent: Intent? = null
    private var isWaitingForRomSwapStop = false
    private var romSwapNativeStopped = false
    private var romSwapThreadStopped = false
    private var romSwapGeneration = 0
    private var hasEmulationSession = processHasEmulationSession
    private val romSwapStopTimeoutRunnable = Runnable { onRomSwapStopTimeout() }

    // Playtime segments use the monotonic clock so wall-clock changes never inflate stats.
    private var playtimeGameKey: String? = null
    private var playtimeSegmentStart = 0L
    private var playtimePendingMillis = 0L
    private var playtimeSessionStarted = false

    private fun onRomSwapStopTimeout() {
        if (!isWaitingForRomSwapStop) {
            return
        }
        Log.warning("[EmulationActivity] ROM swap stop timed out; retrying native stop and continuing to wait")
        NativeLibrary.stopEmulation()
        scheduleRomSwapStopTimeout()
    }

    private fun scheduleRomSwapStopTimeout() {
        mainHandler.removeCallbacks(romSwapStopTimeoutRunnable)
        mainHandler.postDelayed(romSwapStopTimeoutRunnable, ROM_SWAP_STOP_TIMEOUT_MS)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        Log.gameLaunched = true

        super.onCreate(savedInstanceState)

        playtimeGameKey = resolvePlaytimeKey(intent)
        playtimeSessionStarted = playtimeGameKey != null &&
            processPlaytimeGameKey == playtimeGameKey

        NativeConfig.reloadGlobalConfig()

        // If the process dies during emulation (native crash in the core), the marker lets the
        // next launch capture the logcat tail as the crash report.
        CrashReporter.markEmulationStart(this)

        InputHandler.updateControllerData()
        val players = NativeConfig.getInputSettings(true)
        var hasConfiguredControllers = false
        players.forEach {
            if (it.hasMapping()) {
                hasConfiguredControllers = true
            }
        }
        if (!hasConfiguredControllers && InputHandler.androidControllers.isNotEmpty()) {
            var params: ParamPackage? = null
            for (controller in InputHandler.registeredControllers) {
                if (controller.get("port", -1) == 0) {
                    params = controller
                    break
                }
            }

            if (params != null) {
                NativeInput.updateMappingsWithDefault(
                    0,
                    params,
                    params.get("display", getString(R.string.unknown))
                )
                NativeConfig.saveGlobalConfig()
            }
        }

        binding = ActivityEmulationBinding.inflate(layoutInflater)
        setContentView(binding.root)

        // Launch is a fade-through: the game surface grows out of the library and the library
        // recedes behind it, instead of the window appearing in a single frame.
        // With the optional springy launch the window cross-fade is bare and the emulation
        // content itself settles in with a real spring (bounce follows the motion setting).
        if (savedInstanceState == null && SuyuMotion.launchSpringEnabled()) {
            binding.root.post { SuyuMotion.springIn(binding.root, fromScale = 0.9f) }
        }
        SuyuMotion.applyEnterTransition(this)

        val launchIntent = Intent(intent)
        val shouldDeferLaunchForSwap = hasEmulationSession && isSwapIntent(launchIntent)
        if (shouldDeferLaunchForSwap) {
            Log.info("[EmulationActivity] onCreate detected existing session; deferring new game setup for swap")
            emulationViewModel.setIsEmulationStopping(true)
            emulationViewModel.setEmulationStopped(false)
        }

        val navHostFragment =
            supportFragmentManager.findFragmentById(R.id.fragment_container) as NavHostFragment
        val initialArgs = if (shouldDeferLaunchForSwap) {
            Bundle(intent.extras ?: Bundle()).apply {
                processSessionGame?.let { putParcelable("game", it) }
            }
        } else {
            intent.extras
        }
        navHostFragment.navController.setGraph(R.navigation.emulation_navigation, initialArgs)
        if (shouldDeferLaunchForSwap) {
            mainHandler.post {
                handleSwapIntent(launchIntent)
            }
        }

        isActivityRecreated = savedInstanceState != null

        // Set these options now so that the SurfaceView the game renders into is the right size.
        enableFullscreenImmersive()

        window.decorView.setBackgroundColor(getColor(android.R.color.black))

        nfcReader = NfcReader(this)
        nfcReader.initialize()

        inputManager = getSystemService(INPUT_SERVICE) as InputManager
        inputManager.registerInputDeviceListener(this, null)

        foregroundService = Intent(this, ForegroundService::class.java)
        startForegroundService(foregroundService)

        val preferences = PreferenceManager.getDefaultSharedPreferences(YuzuApplication.appContext)
        if (!preferences.getBoolean(Settings.PREF_MEMORY_WARNING_SHOWN, false)) {
            if (MemoryUtil.isLessThan(MemoryUtil.REQUIRED_MEMORY, MemoryUtil.totalMemory)) {
                Toast.makeText(
                    this,
                    getString(
                        R.string.device_memory_inadequate,
                        MemoryUtil.getDeviceRAM(),
                        getString(
                            R.string.memory_formatted,
                            NumberFormat.getInstance().format(MemoryUtil.REQUIRED_MEMORY),
                            getString(R.string.memory_gigabyte)
                        )
                    ),
                    Toast.LENGTH_LONG
                ).show()
                preferences.edit()
                    .putBoolean(Settings.PREF_MEMORY_WARNING_SHOWN, true)
                    .apply()
            }
        }
    }

    override fun onKeyDown(keyCode: Int, event: KeyEvent): Boolean {
        if (event.action == KeyEvent.ACTION_DOWN) {
            if (keyCode == KeyEvent.KEYCODE_ENTER) {
                // Special case, we do not support multiline input, dismiss the keyboard.
                val overlayView: View =
                    this.findViewById(R.id.surface_input_overlay)
                val im =
                    overlayView.context.getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager
                im.hideSoftInputFromWindow(overlayView.windowToken, 0)
            } else {
                val textChar = event.unicodeChar
                if (textChar == 0) {
                    // No text, button input.
                    NativeLibrary.submitInlineKeyboardInput(keyCode)
                } else {
                    // Text submitted.
                    NativeLibrary.submitInlineKeyboardText(textChar.toChar().toString())
                }
            }
        }
        return super.onKeyDown(keyCode, event)
    }

    override fun onResume() {
        super.onResume()
        if (playtimeSessionStarted && NativeLibrary.isRunning() && !NativeLibrary.isPaused()) {
            startPlaytimeSegment()
        }
        nfcReader.startScanning()
        startMotionSensorListener()
        InputHandler.updateControllerData()
        notifyPhysicalControllerState()

        buildPictureInPictureParams()
    }

    override fun onPause() {
        flushPlaytimeSegment()
        nfcReader.stopScanning()
        stopMotionSensorListener()
        super.onPause()
    }

    /**
     * The library and its caches are still alive in this process while a game runs. Hand back
     * anything soft when Android asks, so the reclaim does not land in the middle of a frame.
     */
    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        MemoryPressure.trim(level)
    }

    override fun onDestroy() {
        mainHandler.removeCallbacks(romSwapStopTimeoutRunnable)
        flushPlaytimeSegment()
        CrashReporter.clearEmulationMarker(this)
        super.onDestroy()
        inputManager.unregisterInputDeviceListener(this)
        motionThread.quitSafely()
        // Starting a foreground service from onDestroy can race backgrounding
        // (ForegroundServiceStartNotAllowedException); never let it crash teardown.
        runCatching { stopForegroundService(this) }
            .onFailure { Log.error("[EmulationActivity] Failed to stop foreground service: ${it.message}") }
        NativeLibrary.playTimeManagerStop()
    }

    override fun onUserLeaveHint() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) {
            if (BooleanSetting.PICTURE_IN_PICTURE.getBoolean() && !isInPictureInPictureMode) {
                val pictureInPictureParamsBuilder = PictureInPictureParams.Builder()
                    .getPictureInPictureActionsBuilder().getPictureInPictureAspectBuilder()
                enterPictureInPictureMode(pictureInPictureParamsBuilder.build())
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        // Only a real swap to a different game ends the old segment. NFC taps, overlay toggles and
        // custom-config reloads reuse the same game and must not split or drop its playtime.
        if (isSwapIntent(intent)) {
            resolvePlaytimeKey(intent)?.takeIf { it != playtimeGameKey }?.let { key ->
                flushPlaytimeSegment()
                playtimeGameKey = key
                playtimePendingMillis = 0L
                playtimeSessionStarted = false
                processPlaytimeGameKey = null
            }
        }
        handleSwapIntent(intent)
        nfcReader.onNewIntent(intent)
        InputHandler.updateControllerData()
    }

    private fun resolvePlaytimeKey(from: Intent): String? =
        from.extras?.let { BundleCompat.getParcelable(it, EXTRA_SELECTED_GAME, Game::class.java) }?.path
            ?: from.data?.toString()

    private fun flushPlaytimeSegment() {
        val key = playtimeGameKey ?: return
        if (playtimeSegmentStart == 0L) return
        val now = SystemClock.elapsedRealtime()
        playtimePendingMillis += (now - playtimeSegmentStart).coerceAtLeast(0L)
        playtimeSegmentStart = 0L
        val seconds = playtimePendingMillis / 1000
        playtimePendingMillis %= 1000
        if (seconds > 0) {
            recordPlaytime(key, seconds)
        }
    }

    private fun recordPlaytime(key: String, seconds: Long, newSession: Boolean = false) {
        runCatching { PlaytimeStore.record(key, seconds, newSession) }
            .onFailure { Log.error("[Playtime] Failed to save session time: ${it.message}") }
    }

    private fun startPlaytimeSegment() {
        if (playtimeGameKey == null || playtimeSegmentStart != 0L ||
            !NativeLibrary.isRunning() || NativeLibrary.isPaused()) return
        playtimeSegmentStart = SystemClock.elapsedRealtime()
    }

    fun onEmulationPaused() {
        flushPlaytimeSegment()
    }

    fun onEmulationResumed() {
        if (playtimeSessionStarted) startPlaytimeSegment()
    }

    private fun isSwapIntent(intent: Intent): Boolean {
        return when {
            // An Amiibo/tag tap carries a URI in data but is not a game; treating it as a swap
            // used to relaunch emulation and reset the playtime session.
            isNfcIntent(intent) -> false
            intent.getBooleanExtra(EXTRA_OVERLAY_GAMELESS_EDIT_MODE, false) -> false
            intent.action == CustomSettingsHandler.CUSTOM_CONFIG_ACTION -> true
            intent.data != null -> true
            else -> {
                val extras = intent.extras
                extras != null &&
                    BundleCompat.getParcelable(extras, EXTRA_SELECTED_GAME, Game::class.java) != null
            }
        }
    }

    private fun isNfcIntent(intent: Intent): Boolean =
        intent.action == NfcAdapter.ACTION_TAG_DISCOVERED ||
            intent.action == NfcAdapter.ACTION_TECH_DISCOVERED ||
            intent.action == NfcAdapter.ACTION_NDEF_DISCOVERED

    private fun handleSwapIntent(intent: Intent) {
        if (!isSwapIntent(intent)) {
            return
        }

            pendingRomSwapIntent = Intent(intent)

            if (!isWaitingForRomSwapStop) {
                Log.info("[EmulationActivity] Begin ROM swap: data=${intent.data}")
                isWaitingForRomSwapStop = true
                romSwapNativeStopped = false
                romSwapThreadStopped = false
                romSwapGeneration += 1
                val thisSwapGeneration = romSwapGeneration
                emulationViewModel.setIsEmulationStopping(true)
                emulationViewModel.setEmulationStopped(false)
                val navHostFragment =
                    supportFragmentManager.findFragmentById(R.id.fragment_container) as? NavHostFragment
                val childFragmentManager = navHostFragment?.childFragmentManager
                val stoppingFragmentForSwap =
                    (childFragmentManager?.primaryNavigationFragment as? EmulationFragment) ?:
                    childFragmentManager
                        ?.fragments
                        ?.asReversed()
                        ?.firstOrNull {
                            it is EmulationFragment &&
                                it.isAdded &&
                            it.view != null &&
                            !it.isRemoving
                        } as? EmulationFragment

                val hasSessionForSwap = hasEmulationSession || stoppingFragmentForSwap != null

                if (!hasSessionForSwap) {
                    romSwapNativeStopped = true
                    romSwapThreadStopped = true
                } else {
                    if (stoppingFragmentForSwap != null) {
                        stoppingFragmentForSwap.stopForRomSwap()
                        stoppingFragmentForSwap.notifyWhenEmulationThreadStops {
                            if (!isWaitingForRomSwapStop || romSwapGeneration != thisSwapGeneration) {
                                return@notifyWhenEmulationThreadStops
                            }
                            romSwapThreadStopped = true
                            Log.info("[EmulationActivity] ROM swap thread stop acknowledged")
                            launchPendingRomSwap(force = false)
                        }
                    } else {
                        Log.warning("[EmulationActivity] ROM swap stop target fragment not found; requesting native stop")
                        romSwapThreadStopped = true
                        NativeLibrary.stopEmulation()
                    }

                    scheduleRomSwapStopTimeout()
                }
            }

            launchPendingRomSwap(force = false)
    }

    private fun launchPendingRomSwap(force: Boolean) {
        if (!isWaitingForRomSwapStop) {
            return
        }
        if (!force && (!romSwapNativeStopped || !romSwapThreadStopped)) {
            return
        }
        val swapIntent = pendingRomSwapIntent ?: return
        Log.info("[EmulationActivity] Launching pending ROM swap: data=${swapIntent.data}")
        pendingRomSwapIntent = null
        isWaitingForRomSwapStop = false
        romSwapNativeStopped = false
        romSwapThreadStopped = false
        mainHandler.removeCallbacks(romSwapStopTimeoutRunnable)
        applyGameLaunchIntent(swapIntent)
    }

    private fun applyGameLaunchIntent(intent: Intent) {
        hasEmulationSession = true
        processHasEmulationSession = true
        emulationViewModel.setIsEmulationStopping(false)
        emulationViewModel.setEmulationStopped(false)
        setIntent(Intent(intent))
        val navHostFragment =
            supportFragmentManager.findFragmentById(R.id.fragment_container) as NavHostFragment
        val navController = navHostFragment.navController
        val startArgs = intent.extras?.let { Bundle(it) } ?: Bundle()
        val navOptions = NavOptions.Builder()
            .setPopUpTo(R.id.emulationFragment, true)
            .build()

        runCatching {
            navController.navigate(R.id.emulationFragment, startArgs, navOptions)
        }.onFailure {
            Log.warning("[EmulationActivity] ROM swap navigate fallback to setGraph: ${it.message}")
            navController.setGraph(R.navigation.emulation_navigation, startArgs)
        }
    }

    override fun dispatchKeyEvent(event: KeyEvent): Boolean {

        if (event.keyCode == KeyEvent.KEYCODE_VOLUME_UP ||
            event.keyCode == KeyEvent.KEYCODE_VOLUME_DOWN) {
            return super.dispatchKeyEvent(event)
        }

        val isPhysicalKeyboard = event.source and InputDevice.SOURCE_KEYBOARD == InputDevice.SOURCE_KEYBOARD &&
                                event.device?.isVirtual == false

        val isControllerInput = InputHandler.isPhysicalGameController(event.device)

        if (!isControllerInput &&
            event.source and InputDevice.SOURCE_MOUSE != InputDevice.SOURCE_MOUSE &&
            !isPhysicalKeyboard
        ) {
            return super.dispatchKeyEvent(event)
        }

        if (emulationViewModel.drawerOpen.value) {
            return super.dispatchKeyEvent(event)
        }

        if (isControllerInput && event.action == KeyEvent.ACTION_DOWN) {
            notifyControllerInput()
        }

        return InputHandler.dispatchKeyEvent(event)
    }

    override fun dispatchGenericMotionEvent(event: MotionEvent): Boolean {
        val isControllerInput = InputHandler.isPhysicalGameController(event.device)

        if (!isControllerInput &&
            event.source and InputDevice.SOURCE_KEYBOARD != InputDevice.SOURCE_KEYBOARD &&
            event.source and InputDevice.SOURCE_MOUSE != InputDevice.SOURCE_MOUSE
        ) {
            return super.dispatchGenericMotionEvent(event)
        }

        if (emulationViewModel.drawerOpen.value) {
            return super.dispatchGenericMotionEvent(event)
        }

        // Don't attempt to do anything if we are disconnecting a device.
        if (event.actionMasked == MotionEvent.ACTION_CANCEL) {
            return true
        }

        if (isControllerInput) {
            notifyControllerInput()
        }

        return InputHandler.dispatchGenericMotionEvent(event)
    }

    // Cached so per-event input dispatch (60–120 Hz for axis streams) doesn't
    // walk the fragment manager each time; invalidated whenever it can change.
    private var cachedEmulationFragment: org.yuzu.yuzu_emu.fragments.EmulationFragment? = null

    private fun findEmulationFragment(): org.yuzu.yuzu_emu.fragments.EmulationFragment? {
        cachedEmulationFragment?.let { if (it.isAdded) return it }
        val navHostFragment =
            supportFragmentManager.findFragmentById(R.id.fragment_container) as? NavHostFragment
        val emulationFragment =
            navHostFragment?.childFragmentManager?.fragments?.firstOrNull() as? org.yuzu.yuzu_emu.fragments.EmulationFragment
        cachedEmulationFragment = emulationFragment
        return emulationFragment
    }

    private fun notifyControllerInput() {
        findEmulationFragment()?.onControllerInputDetected()
    }

    private fun isGameController(deviceId: Int): Boolean {
        return InputHandler.isPhysicalGameController(InputDevice.getDevice(deviceId))
    }

    override fun onInputDeviceAdded(deviceId: Int) {
        if (isGameController(deviceId)) {
            InputHandler.updateControllerData()
            notifyPhysicalControllerState()
        }
    }

    override fun onInputDeviceRemoved(deviceId: Int) {
        InputHandler.clearControllerCache()
        InputHandler.updateControllerData()
        notifyPhysicalControllerState()
    }

    override fun onInputDeviceChanged(deviceId: Int) {
        InputHandler.clearControllerCache()
        if (isGameController(deviceId)) {
            InputHandler.updateControllerData()
            notifyPhysicalControllerState()
        }
    }

    private fun notifyPhysicalControllerState() {
        findEmulationFragment()?.onPhysicalControllerStateChanged(InputHandler.androidControllers.isNotEmpty())
    }

    override fun onSensorChanged(event: SensorEvent) {
        if (!NativeLibrary.isRunning() || NativeLibrary.isPaused()) {
            return
        }

        val rotation = this.display?.rotation
        if (rotation == Surface.ROTATION_90) {
            flipMotionOrientation = true
        }
        if (rotation == Surface.ROTATION_270) {
            flipMotionOrientation = false
        }

        if (event.sensor.type == Sensor.TYPE_ACCELEROMETER) {
            if (flipMotionOrientation) {
                accel[0] = event.values[1] / SensorManager.GRAVITY_EARTH
                accel[1] = -event.values[0] / SensorManager.GRAVITY_EARTH
            } else {
                accel[0] = -event.values[1] / SensorManager.GRAVITY_EARTH
                accel[1] = event.values[0] / SensorManager.GRAVITY_EARTH
            }
            accel[2] = -event.values[2] / SensorManager.GRAVITY_EARTH
        }
        if (event.sensor.type == Sensor.TYPE_GYROSCOPE) {
            // Investigate why sensor value is off by 6x
            if (flipMotionOrientation) {
                gyro[0] = -event.values[1] / 6.0f
                gyro[1] = event.values[0] / 6.0f
            } else {
                gyro[0] = event.values[1] / 6.0f
                gyro[1] = -event.values[0] / 6.0f
            }
            gyro[2] = event.values[2] / 6.0f
        }

        // Only update state on accelerometer data
        if (event.sensor.type != Sensor.TYPE_ACCELEROMETER) {
            return
        }
        val deltaTimestamp = (event.timestamp - motionTimestamp) / 1000
        motionTimestamp = event.timestamp
        NativeInput.onDeviceMotionEvent(
            NativeInput.Player1Device,
            deltaTimestamp,
            gyro[0],
            gyro[1],
            gyro[2],
            accel[0],
            accel[1],
            accel[2]
        )
        NativeInput.onDeviceMotionEvent(
            NativeInput.ConsoleDevice,
            deltaTimestamp,
            gyro[0],
            gyro[1],
            gyro[2],
            accel[0],
            accel[1],
            accel[2]
        )
    }

    override fun onAccuracyChanged(sensor: Sensor, i: Int) {}

    private fun enableFullscreenImmersive() {
        WindowCompat.setDecorFitsSystemWindows(window, false)

        WindowInsetsControllerCompat(window, window.decorView).let { controller ->
            controller.hide(WindowInsetsCompat.Type.systemBars())
            controller.systemBarsBehavior =
                WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
        }
    }

    private fun PictureInPictureParams.Builder.getPictureInPictureAspectBuilder():
        PictureInPictureParams.Builder {
        val aspectRatio = when (IntSetting.RENDERER_ASPECT_RATIO.getInt()) {
            0 -> Rational(16, 9)
            1 -> Rational(4, 3)
            2 -> Rational(21, 9)
            3 -> Rational(16, 10)
            else -> null // Best fit
        }
        return this.apply { aspectRatio?.let { setAspectRatio(it) } }
    }

    private fun PictureInPictureParams.Builder.getPictureInPictureActionsBuilder():
        PictureInPictureParams.Builder {
        val pictureInPictureActions: MutableList<RemoteAction> = mutableListOf()
        val pendingFlags = PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE

        if (NativeLibrary.isPaused()) {
            val playIcon = Icon.createWithResource(this@EmulationActivity, R.drawable.ic_pip_play)
            val playPendingIntent = PendingIntent.getBroadcast(
                this@EmulationActivity,
                R.drawable.ic_pip_play,
                Intent(actionPlay),
                pendingFlags
            )
            val playRemoteAction = RemoteAction(
                playIcon,
                getString(R.string.play),
                getString(R.string.play),
                playPendingIntent
            )
            pictureInPictureActions.add(playRemoteAction)
        } else {
            val pauseIcon = Icon.createWithResource(this@EmulationActivity, R.drawable.ic_pip_pause)
            val pausePendingIntent = PendingIntent.getBroadcast(
                this@EmulationActivity,
                R.drawable.ic_pip_pause,
                Intent(actionPause),
                pendingFlags
            )
            val pauseRemoteAction = RemoteAction(
                pauseIcon,
                getString(R.string.pause),
                getString(R.string.pause),
                pausePendingIntent
            )
            pictureInPictureActions.add(pauseRemoteAction)
        }

        if (BooleanSetting.AUDIO_MUTED.getBoolean()) {
            val unmuteIcon = Icon.createWithResource(
                this@EmulationActivity,
                R.drawable.ic_pip_unmute
            )
            val unmutePendingIntent = PendingIntent.getBroadcast(
                this@EmulationActivity,
                R.drawable.ic_pip_unmute,
                Intent(actionUnmute),
                pendingFlags
            )
            val unmuteRemoteAction = RemoteAction(
                unmuteIcon,
                getString(R.string.unmute),
                getString(R.string.unmute),
                unmutePendingIntent
            )
            pictureInPictureActions.add(unmuteRemoteAction)
        } else {
            val muteIcon = Icon.createWithResource(this@EmulationActivity, R.drawable.ic_pip_mute)
            val mutePendingIntent = PendingIntent.getBroadcast(
                this@EmulationActivity,
                R.drawable.ic_pip_mute,
                Intent(actionMute),
                pendingFlags
            )
            val muteRemoteAction = RemoteAction(
                muteIcon,
                getString(R.string.mute),
                getString(R.string.mute),
                mutePendingIntent
            )
            pictureInPictureActions.add(muteRemoteAction)
        }

        return this.apply { setActions(pictureInPictureActions) }
    }

    fun buildPictureInPictureParams() {
        val pictureInPictureParamsBuilder = PictureInPictureParams.Builder()
            .getPictureInPictureActionsBuilder().getPictureInPictureAspectBuilder()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            val isEmulationActive = emulationViewModel.emulationStarted.value &&
                !emulationViewModel.isEmulationStopping.value
            pictureInPictureParamsBuilder.setAutoEnterEnabled(
                BooleanSetting.PICTURE_IN_PICTURE.getBoolean() && isEmulationActive
            )
        }
        setPictureInPictureParams(pictureInPictureParamsBuilder.build())
    }

    fun displayMultiplayerDialog() {
        val dialog = NetPlayDialog(this)
        dialog.show()
    }

    fun addNetPlayMessages(type: Int, msg: String) {
        NetPlayManager.addNetPlayMessage(type, msg)
    }

    private var pictureInPictureReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent) {
            if (intent.action == actionPlay) {
                if (NativeLibrary.isPaused()) {
                    NativeLibrary.unpauseEmulation()
                    NativeLibrary.playTimeManagerStart()
                    onEmulationResumed()
                }
            } else if (intent.action == actionPause) {
                if (!NativeLibrary.isPaused()) {
                    NativeLibrary.pauseEmulation()
                    NativeLibrary.playTimeManagerStop()
                    onEmulationPaused()
                }
            }
            if (intent.action == actionUnmute) {
                if (BooleanSetting.AUDIO_MUTED.getBoolean()) {
                    BooleanSetting.AUDIO_MUTED.setBoolean(false)
                }
            } else if (intent.action == actionMute) {
                if (!BooleanSetting.AUDIO_MUTED.getBoolean()) {
                    BooleanSetting.AUDIO_MUTED.setBoolean(true)
                }
            }
            buildPictureInPictureParams()
        }
    }

    @SuppressLint("UnspecifiedRegisterReceiverFlag")
    private var pipReceiverRegistered = false

    @SuppressLint("UnspecifiedRegisterReceiverFlag")
    override fun onPictureInPictureModeChanged(
        isInPictureInPictureMode: Boolean,
        newConfig: Configuration
    ) {
        super.onPictureInPictureModeChanged(isInPictureInPictureMode, newConfig)
        if (isInPictureInPictureMode) {
            // The callback can fire again (e.g. on configuration changes); only register once.
            if (!pipReceiverRegistered) {
                pipReceiverRegistered = true
                IntentFilter().apply {
                    addAction(actionPause)
                    addAction(actionPlay)
                    addAction(actionMute)
                    addAction(actionUnmute)
                }.also {
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                        registerReceiver(pictureInPictureReceiver, it, RECEIVER_EXPORTED)
                    } else {
                        registerReceiver(pictureInPictureReceiver, it)
                    }
                }
            }
        } else {
            if (pipReceiverRegistered) {
                pipReceiverRegistered = false
                try {
                    unregisterReceiver(pictureInPictureReceiver)
                } catch (ignored: Exception) {
                }
            }
            // Always resume audio, since there is no UI button
            if (BooleanSetting.AUDIO_MUTED.getBoolean()) {
                BooleanSetting.AUDIO_MUTED.setBoolean(false)
            }
        }
    }

    override fun dispatchTouchEvent(event: MotionEvent): Boolean {
        // Taps (UP/CANCEL) are handled once, by the input overlay's touchEventListener.
        if (event.actionMasked == MotionEvent.ACTION_DOWN && !emulationViewModel.drawerOpen.value) {
            findEmulationFragment()?.let { fragment ->
                // show overlay immediately on touch and cancel timer when only auto-hide is enabled
                if (fragment.overlayAutoHideEnabled && !fragment.hideOverlayOnControllerInput) {
                    // Only cancel the auto-hide timer; wiping every pending message on the
                    // fragment handler breaks unrelated callbacks.
                    fragment.cancelOverlayAutoHide()
                    fragment.toggleOverlay(true)
                }
            }
        }

        return super.dispatchTouchEvent(event)
    }

    fun onEmulationStarted() {
        if (Looper.myLooper() != Looper.getMainLooper()) {
            mainHandler.post { onEmulationStarted() }
            return
        }
        hasEmulationSession = true
        processHasEmulationSession = true
        emulationViewModel.setEmulationStarted(true)
        emulationViewModel.setIsEmulationStopping(false)
        emulationViewModel.setEmulationStopped(false)
        NativeLibrary.playTimeManagerStart()
        playtimeGameKey?.let { key ->
            if (!playtimeSessionStarted) {
                recordPlaytime(key, 0, newSession = true)
                playtimeSessionStarted = true
                processPlaytimeGameKey = key
            }
            startPlaytimeSegment()
        }

    }

    fun onEmulationStopped(status: Int) {
        if (Looper.myLooper() != Looper.getMainLooper()) {
            mainHandler.post { onEmulationStopped(status) }
            return
        }
        hasEmulationSession = false
        processHasEmulationSession = false
        flushPlaytimeSegment()
        playtimeSessionStarted = false
        playtimePendingMillis = 0L
        processPlaytimeGameKey = null
        if (isWaitingForRomSwapStop) {
            romSwapNativeStopped = true
            Log.info("[EmulationActivity] ROM swap native stop acknowledged")
            launchPendingRomSwap(force = false)
        } else if (status == 0 && emulationViewModel.programChanged.value == -1) {
            updateSessionGame(null)
            finish()
        } else if (!isWaitingForRomSwapStop) {
            updateSessionGame(null)
        }
        emulationViewModel.setEmulationStopped(true)
    }

    fun updateSessionGame(game: Game?) {
        processSessionGame = game
        // Presence follows the session, not the activity: it has to survive an activity restart
        // and it has to stop the moment the emulated game is torn down.
        DiscordPresence.onSessionGameChanged(game?.title, game?.programIdHex, game?.path)
    }

    fun onProgramChanged(programIndex: Int) {
        if (Looper.myLooper() != Looper.getMainLooper()) {
            mainHandler.post { onProgramChanged(programIndex) }
            return
        }
        emulationViewModel.setProgramChanged(programIndex)
    }

    private fun startMotionSensorListener() {
        val sensorManager = this.getSystemService(Context.SENSOR_SERVICE) as SensorManager
        val gyroSensor = sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
        val accelSensor = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
        // Low-spec devices and emulators often lack a gyro/accel: a null Sensor passed to
        // registerListener aborts the resume (Unable to resume activity).
        if (gyroSensor != null) {
            sensorManager.registerListener(
                this,
                gyroSensor,
                SensorManager.SENSOR_DELAY_GAME,
                motionHandler
            )
        }
        if (accelSensor != null) {
            sensorManager.registerListener(
                this,
                accelSensor,
                SensorManager.SENSOR_DELAY_GAME,
                motionHandler
            )
        }
    }

    private fun stopMotionSensorListener() {
        val sensorManager = this.getSystemService(Context.SENSOR_SERVICE) as SensorManager
        val gyroSensor = sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
        val accelSensor = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)

        sensorManager.unregisterListener(this, gyroSensor)
        sensorManager.unregisterListener(this, accelSensor)
    }

    companion object {
        const val EXTRA_SELECTED_GAME = "SelectedGame"
        const val EXTRA_OVERLAY_GAMELESS_EDIT_MODE = "overlayGamelessEditMode"
        private const val ROM_SWAP_STOP_TIMEOUT_MS = 5000L
        @Volatile
        private var processHasEmulationSession = false
        @Volatile
        private var processSessionGame: Game? = null
        @Volatile
        private var processPlaytimeGameKey: String? = null

        fun stopForegroundService(activity: Activity) {
            val startIntent = Intent(activity, ForegroundService::class.java)
            startIntent.action = ForegroundService.ACTION_STOP
            activity.startForegroundService(startIntent)
        }

        fun launch(activity: AppCompatActivity, game: Game) {
            val launcher = Intent(activity, EmulationActivity::class.java)
            launcher.putExtra(EXTRA_SELECTED_GAME, game)
            activity.startActivity(launcher)
        }

        fun launchForOverlayEdit(context: Context): Intent {
            return Intent(context, EmulationActivity::class.java).apply {
                putExtra(EXTRA_OVERLAY_GAMELESS_EDIT_MODE, true)
            }
        }

        private fun areCoordinatesOutside(view: View?, x: Float, y: Float): Boolean {
            if (view == null) {
                return true
            }
            val viewBounds = Rect()
            view.getGlobalVisibleRect(viewBounds)
            return !viewBounds.contains(x.roundToInt(), y.roundToInt())
        }
    }
}
