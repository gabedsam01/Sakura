// SPDX-FileCopyrightText: Copyright 2026 suyu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

package org.yuzu.yuzu_emu.model

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.yuzu.yuzu_emu.R
import org.yuzu.yuzu_emu.YuzuApplication
import org.yuzu.yuzu_emu.features.settings.model.BooleanSetting
import org.yuzu.yuzu_emu.features.settings.model.StringSetting
import org.yuzu.yuzu_emu.features.settings.utils.SettingsFile
import org.yuzu.yuzu_emu.model.Driver.Companion.toDriver
import org.yuzu.yuzu_emu.utils.CrashReporter
import org.yuzu.yuzu_emu.utils.DriverTestMode
import org.yuzu.yuzu_emu.utils.GpuDriverHelper
import org.yuzu.yuzu_emu.utils.Log
import org.yuzu.yuzu_emu.NativeLibrary
import org.yuzu.yuzu_emu.utils.GpuDriverMetadata
import org.yuzu.yuzu_emu.utils.NativeConfig
import java.io.File

class DriverViewModel : ViewModel() {
    private val _areDriversLoading = MutableStateFlow(false)
    private val _isDriverReady = MutableStateFlow(true)
    private val _isDeletingDrivers = MutableStateFlow(false)

    val isInteractionAllowed: StateFlow<Boolean> =
        combine(
            _areDriversLoading,
            _isDriverReady,
            _isDeletingDrivers
        ) { loading, ready, deleting ->
            !loading && ready && !deleting
        }.stateIn(viewModelScope, SharingStarted.WhileSubscribed(), initialValue = true)

    var driverData = GpuDriverHelper.getDrivers()

    private val _driverList = MutableStateFlow(emptyList<Driver>())
    val driverList: StateFlow<List<Driver>> get() = _driverList

    // Used for showing which driver is currently installed within the driver manager card
    private val _selectedDriverTitle = MutableStateFlow("")
    val selectedDriverTitle: StateFlow<String> get() = _selectedDriverTitle

    private val _selectedDriverVersion = MutableStateFlow("")
    val selectedDriverVersion: StateFlow<String> get() = _selectedDriverVersion

    private val _showClearButton = MutableStateFlow(false)
    val showClearButton = _showClearButton.asStateFlow()

    private val driversToDelete = mutableListOf<String>()

    private var previousDriverPath: String = ""
    private var activeGame: Game? = null

    private val _shouldShowDriverShaderDialog = MutableStateFlow(false)
    val shouldShowDriverShaderDialog: StateFlow<Boolean> get() = _shouldShowDriverShaderDialog

    /**
     * One-shot banner for the driver manager screen: a driver is being tested and will be
     * reverted on crash, or a tested driver already crashed and was reverted. Null = no banner.
     */
    data class TestBanner(val messageRes: Int, val driverName: String)

    private val _driverTestBanner = MutableStateFlow<TestBanner?>(null)
    val driverTestBanner: StateFlow<TestBanner?> get() = _driverTestBanner

    init {
        updateDriverList()
        updateDriverNameForGame(null)
        previousDriverPath = StringSetting.DRIVER_PATH.getString()
        evaluateDriverTestState()
    }

    /**
     * Test & Keep / Auto-Revert: at app start, decide what happened to the driver that was set
     * for testing. A crash report newer than the test record reverts the driver; a launch that
     * survived keeps it; anything else keeps the record and shows the "testing" banner.
     */
    private fun evaluateDriverTestState() {
        val pending = DriverTestMode.pending() ?: return
        val crashTime = CrashReporter.peekCrashTime(YuzuApplication.appContext)
        // Small slack: the report's second-level timestamp may precede the record by a moment.
        val crashedDuringTest = crashTime != null && crashTime >= pending.sinceMs - 5_000

        if (crashedDuringTest) {
            // Revert to whatever was active before the test driver — usually the stock driver.
            Log.warning(
                "[DriverViewModel] Crash detected while testing driver '${pending.name}'; " +
                    "reverting to the previous driver"
            )
            StringSetting.DRIVER_PATH.setString(pending.previousPath)
            NativeConfig.saveGlobalConfig()
            previousDriverPath = pending.previousPath
            updateDriverList()
            updateName()
            _driverTestBanner.value = TestBanner(R.string.driver_test_banner_reverted, pending.name)
            DriverTestMode.clear()
            return
        }

        if (pending.launchedSinceTest) {
            // The app survived a full session with this driver: keep it, silently.
            DriverTestMode.clear()
            return
        }

        _driverTestBanner.value = TestBanner(R.string.driver_test_banner_pending, pending.name)
    }

    fun reloadDriverData() {
        _areDriversLoading.value = true
        driverData = GpuDriverHelper.getDrivers()
            .filterNot { driversToDelete.contains(it.first) }
            .toMutableList()
        updateDriverList()
        _areDriversLoading.value = false
        // A driver installed from the fetcher screen changes DRIVER_PATH behind this list.
        updateName()
    }

    fun updateDriverList() {
        val selectedDriver = GpuDriverHelper.customDriverSettingData
        val systemDriverTitle = YuzuApplication.appContext.getString(R.string.system_gpu_driver)
        // Do NOT call GpuDriverHelper.getSystemDriverInfo() here: it creates a full Vulkan
        // instance and device through the adrenotools hook, so with a custom driver installed
        // every list refresh could crash the app natively. The Vulkan version query used below
        // is guarded and catches its own failures.
        val newDriverList = mutableListOf(
            Driver(
                selectedDriver == GpuDriverMetadata(),
                systemDriverTitle,
                NativeLibrary.getVulkanDriverVersion().takeIf { !it.isNullOrEmpty() } ?: systemDriverTitle,
                ""
            )
        )
        driverData.forEach {
            newDriverList.add(it.second.toDriver(it.second == selectedDriver))
        }
        _driverList.value = newDriverList
        previousDriverPath = StringSetting.DRIVER_PATH.getString()
    }

    fun onOpenDriverManager(game: Game?) {
        activeGame = game
        if (game != null) {
            SettingsFile.loadCustomConfig(game)
        }
        updateDriverList()
    }

    fun showClearButton(value: Boolean) {
        _showClearButton.value = value
    }

    fun onDriverSelected(position: Int, skipShaderWipe: Boolean = false) {
        // A recycled row can be clicked after its position was invalidated. Falling back to the
        // system entry is safer than indexing past the end of the list.
        val safePosition = position.coerceIn(0, driverData.size)
        val newDriverPath = if (safePosition == 0) {
            ""
        } else {
            driverData[safePosition - 1].first
        }

        if (!skipShaderWipe && newDriverPath != previousDriverPath) {
            activeGame?.let {
                wipeGameShaders(it)

                if (!BooleanSetting.DONT_SHOW_DRIVER_SHADER_WARNING.getBoolean(needsGlobal = true)) {
                    _shouldShowDriverShaderDialog.value = true
                }
            }
        }

        if (safePosition == 0) {
            StringSetting.DRIVER_PATH.setString("")
        } else {
            StringSetting.DRIVER_PATH.setString(driverData[safePosition - 1].first)
        }
        // Test & Keep: remember the newly activated custom driver so a crash at the next launch
        // can be reverted automatically. Only global selections are tracked; per-game overrides
        // would otherwise be reverted into the global config. Captured before previousDriverPath
        // is updated below.
        val pathBeforeSelection = previousDriverPath
        previousDriverPath = newDriverPath
        if (!NativeConfig.isPerGameConfigLoaded()) {
            val pendingTest = DriverTestMode.pending()
            when {
                // Selecting the stock driver resolves the test: keep it, clear the record.
                newDriverPath.isEmpty() -> DriverTestMode.clear()
                // Re-record only when the tested driver actually changed.
                newDriverPath != pathBeforeSelection &&
                    newDriverPath != pendingTest?.path ->
                    DriverTestMode.record(
                        newDriverPath,
                        driverNameForPath(newDriverPath),
                        pathBeforeSelection
                    )
            }
        }
        // Header card: the name/version flow is the one the next launch will actually load.
        updateName()
    }

    private fun driverNameForPath(path: String): String =
        driverData.firstOrNull { it.first == path }?.second?.name
            ?: File(path).nameWithoutExtension

    /**
     * Drops the per-game driver override and keeps the header in sync with the global driver.
     */
    fun onUseGlobalDriver() {
        StringSetting.DRIVER_PATH.global = true
        updateDriverList()
        updateName()
    }

    fun onDriverShaderDialogDismissed(dontShowAgain: Boolean) {
        if (dontShowAgain) {
            BooleanSetting.DONT_SHOW_DRIVER_SHADER_WARNING.setBoolean(true)
            NativeConfig.saveGlobalConfig()
        }
        _shouldShowDriverShaderDialog.value = false
    }

    private fun wipeGameShaders(game: Game) {
        viewModelScope.launch {
            withContext(Dispatchers.IO) {
                val externalFilesDir = YuzuApplication.appContext.getExternalFilesDir(null)
                    ?: return@withContext
                val shaderDir = File(
                    externalFilesDir.absolutePath +
                    "/shader/" + game.settingsName.lowercase()
                )
                if (shaderDir.exists()) {
                    shaderDir.deleteRecursively()
                }
            }
        }
    }

    fun onDriverRemoved(removedPosition: Int, selectedPosition: Int) {
        val driverIndex = removedPosition - 1
        if (driverIndex !in driverData.indices) {
            updateDriverList()
            return
        }

        driversToDelete.add(driverData[driverIndex].first)
        driverData.removeAt(driverIndex)
        val safeSelectedPosition = selectedPosition.coerceIn(0, driverData.size)
        onDriverSelected(safeSelectedPosition)
    }

    fun onDriverAdded(driver: Pair<String, GpuDriverMetadata>) {
        if (driversToDelete.contains(driver.first)) {
            driversToDelete.remove(driver.first)
        }

        val existingDriverIndex = driverData.indexOfFirst {
            it.first == driver.first || it.second == driver.second
        }
        if (existingDriverIndex != -1) {
            onDriverSelected(existingDriverIndex + 1)
            return
        }
        driverData.add(driver)
        onDriverSelected(driverData.size)
    }

    fun onCloseDriverManager(game: Game?) {
        _isDeletingDrivers.value = true
        try {
            updateDriverNameForGame(game)
            if (game == null) {
                NativeConfig.saveGlobalConfig()
            } else {
                NativeConfig.savePerGameConfig()
                NativeConfig.unloadPerGameConfig()
                NativeConfig.reloadGlobalConfig()
            }

            driversToDelete.forEach {
                val driver = File(it)
                if (driver.exists()) {
                    driver.delete()
                }
            }
            driversToDelete.clear()
        } finally {
            activeGame = null
            _isDeletingDrivers.value = false
        }
    }

    // It is the Emulation Fragment's responsibility to load per-game settings so that this function
    // knows what driver to load.
    fun onLaunchGame() {
        _isDriverReady.value = false

        val selectedDriverFile = File(StringSetting.DRIVER_PATH.getString())
        // A launch with the tested driver is under way: if the app survives it, the driver is
        // kept; if the process dies, the crash report at the next start reverts it.
        if (selectedDriverFile.path.isNotEmpty()) {
            DriverTestMode.markLaunched(selectedDriverFile.path)
        }
        val selectedDriverMetadata = GpuDriverHelper.customDriverSettingData
        if (GpuDriverHelper.installedCustomDriverData == selectedDriverMetadata) {
            setDriverReady()
            return
        }

        viewModelScope.launch {
            withContext(Dispatchers.IO) {
                if (selectedDriverMetadata.name == null) {
                    GpuDriverHelper.installDefaultDriver()
                    setDriverReady()
                    return@withContext
                }

                // An Adreno-only package (Turnip/Freedreno etc.) on a Mali device extracts and
                // hooks fine but crashes natively the first time a Vulkan instance is created.
                // Reverting to the system driver during the launch flow is visible instead of a
                // silent crash after the loading screen.
                if (!GpuDriverHelper.isDriverCompatibleWithDevice(selectedDriverMetadata)) {
                    Log.error(
                        "[DriverViewModel] Driver '${selectedDriverMetadata.name}' is not " +
                            "compatible with this GPU; using the system driver"
                    )
                    StringSetting.DRIVER_PATH.setString("")
                    GpuDriverHelper.installDefaultDriver()
                    setDriverReady()
                    return@withContext
                }

                if (selectedDriverFile.exists()) {
                    GpuDriverHelper.installCustomDriver(selectedDriverFile)
                } else {
                    GpuDriverHelper.installDefaultDriver()
                }
                setDriverReady()
            }
        }
    }

    fun updateDriverNameForGame(game: Game?) {
        if (!GpuDriverHelper.supportsCustomDriver()) {
            return
        }

        if (game == null || NativeConfig.isPerGameConfigLoaded()) {
            updateName()
        } else {
            SettingsFile.loadCustomConfig(game)
            updateName()
            NativeConfig.unloadPerGameConfig()
            NativeConfig.reloadGlobalConfig()
        }
    }

    private fun updateName() {
        val systemDriverTitle = YuzuApplication.appContext.getString(R.string.system_gpu_driver)
        //val systemDriverVersion = GpuDriverHelper.getSystemDriverInfo()?.get(0) ?: systemDriverTitle //title as fallback just in case
        val systemDriverVersion = NativeLibrary.getVulkanDriverVersion().takeIf { !it.isNullOrEmpty() } ?: systemDriverTitle
        val customDriver = GpuDriverHelper.customDriverSettingData

        _selectedDriverTitle.value = customDriver.name
            ?: systemDriverTitle
        _selectedDriverVersion.value = customDriver.version
            ?: systemDriverVersion
    }

    private fun setDriverReady() {
        _isDriverReady.value = true
        updateName()
    }
}
