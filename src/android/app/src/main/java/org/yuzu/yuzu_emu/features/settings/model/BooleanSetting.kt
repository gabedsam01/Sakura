// SPDX-FileCopyrightText: Copyright 2026 suyu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

package org.yuzu.yuzu_emu.features.settings.model

import org.yuzu.yuzu_emu.utils.NativeConfig

enum class BooleanSetting(override val key: String) : AbstractBooleanSetting {
    AUDIO_MUTED("audio_muted"),
    FAST_AUDIO_DSP("fast_audio_dsp"),
    FASTMEM("cpuopt_fastmem"),
    FASTMEM_EXCLUSIVES("cpuopt_fastmem_exclusives"),
    CORE_SYNC_CORE_SPEED("sync_core_speed"),
    RENDERER_USE_SPEED_LIMIT("use_speed_limit"),
    HLE_PERFORMANCE_PRESET("hle_performance_preset"),
    FAKE_SYSTEM_APPLETS("fake_system_applets"),
    USE_CUSTOM_CPU_TICKS("use_custom_cpu_ticks"),
    SKIP_CPU_INNER_INVALIDATION("skip_cpu_inner_invalidation"),
    FIX_BLOOM_EFFECTS("fix_bloom_effects"),
    EMULATE_BGR565("emulate_bgr565"),
    RESCALE_HACK("rescale_hack"),
    CPUOPT_UNSAFE_HOST_MMU("cpuopt_unsafe_host_mmu"),
    USE_DOCKED_MODE("use_docked_mode"),
    USE_AUTO_STUB("use_auto_stub"),
    RENDERER_USE_DISK_SHADER_CACHE("use_disk_shader_cache"),
    RENDERER_FORCE_MAX_CLOCK("force_max_clock"),
    RENDERER_ASYNCHRONOUS_GPU_EMULATION("use_asynchronous_gpu_emulation"),
    NATIVE_GPU_MODE("native_gpu_mode"),
    NO_WELL("no_well"),
    SHADOW_COMPARE_BYPASS("shadow_compare_bypass"),
    SHADOW_COMPARE_MANUAL_FLIP("shadow_compare_manual_flip"),
    FORCE_STATIC_VERTEX_INPUT("force_static_vertex_input"),
    RENDERER_MAXWELL_BYPASS("renderer_maxwell_bypass_v2"),
    RENDERER_CLEAR_LOADOP("renderer_clear_loadop"),
    RENDERER_CLEAR_LOADOP_PARTIAL("renderer_clear_loadop_partial"),
    RENDERER_DRS("renderer_drs"),
    RENDERER_TILEFLOW_COUNTERS("renderer_tileflow_counters"),
    RENDERER_STORE_ELISION("renderer_store_elision"),
    RENDERER_RELAXED_PRECISION("renderer_relaxed_precision"),
    RENDERER_MALI_FAST_MATH("renderer_mali_fast_math"),
    RENDERER_NONUNIFORM_GATING("renderer_nonuniform_gating"),
    RENDERER_UMA_ZERO_COPY("renderer_uma_zero_copy"),
    RENDERER_DESCRIPTOR_CACHE("renderer_descriptor_cache"),
    RENDERER_FAST_TLB("renderer_fast_tlb"),
    FORCE_IMPLICIT_LOD_EXPLICIT("force_implicit_lod_explicit"),
    RENDERER_NO_GEOMETRY_STREAMS("renderer_no_geometry_streams"),
    RENDERER_NO_ASTC_DECODE_MODE("renderer_no_astc_decode_mode"),
    RENDERER_NO_TEXTURE_RESCALE("renderer_no_texture_rescale"),
    RENDERER_NO_VERTEX_COMPACTION("renderer_no_vertex_compaction"),
    RENDERER_NO_GPU_ROBUST_ACCESS("renderer_no_gpu_robust_access"),
    RENDERER_UINT_TEXEL_BUFFERS("renderer_uint_texel_buffers"),
    RENDERER_BCN_TO_ASTC("renderer_bcn_to_astc"),
    RENDERER_AFBC_LAYOUTS("renderer_afbc_layouts"),
    RENDERER_OPTIMAL_ATTACHMENTS("renderer_optimal_attachments"),
    RENDERER_FEEDBACK_LOOP_LAYOUT("renderer_feedback_loop_layout"),
    RENDERER_NARROW_PASS_BARRIERS("renderer_narrow_pass_barriers"),
    SKIP_CPU_READBACK("skip_cpu_readback"),
    APPROX_OCCLUSION_QUERIES("approx_occlusion_queries"),
    RENDERER_DRAW_STATE_CACHE("renderer_draw_state_cache"),
    RENDERER_DRAW_BURST("renderer_draw_burst"),
    RENDERER_FLUSH_GOVERNOR("renderer_flush_governor"),
    RENDERER_STATIC_FRAME_SKIP("renderer_static_frame_skip"),
    RENDERER_CORE_PINNING("renderer_core_pinning"),
    RENDERER_ASYNC_PRESENTATION("async_presentation"),
    RENDERER_ASYNC_DIRECT_PRESENT("async_direct_present"),
    HIDE_GAME_TITLES("hide_game_titles"),
    WALLPAPER_RECENT_GAMES("wallpaper_recent_games"),
    LIBRARY_AURORA("library_aurora"),
    LIBRARY_PARALLAX("library_parallax"),
    DISCORD_RICH_PRESENCE("discord_rich_presence"),
    RENDERER_ASYNCHRONOUS_SHADERS("use_asynchronous_shaders"),
    RENDERER_REACTIVE_FLUSHING("use_reactive_flushing"),
    MALI_AFRC("mali_afrc"),
    FRAME_GEN("frame_gen"),
    ASR_JITTER("asr_jitter"),
    ASR_MV_REUSE("asr_mv_reuse"),
    ENABLE_BUFFER_HISTORY("enable_buffer_history"),
    USE_OPTIMIZED_VERTEX_BUFFERS("use_optimized_vertex_buffers"),
    ENABLE_GPU_BUFFER_READBACK("enable_gpu_buffer_readback"),
    SYNC_MEMORY_OPERATIONS("sync_memory_operations"),
    BUFFER_REORDER_DISABLE("disable_buffer_reorder"),
    RENDERER_DEBUG("debug"),
    RENDERER_PATCH_OLD_QCOM_DRIVERS("patch_old_qcom_drivers"),
    RENDERER_VERTEX_INPUT_DYNAMIC_STATE("vertex_input_dynamic_state"),
    GPU_UNSWIZZLE_ENABLED("gpu_unswizzle_enabled"),
    PICTURE_IN_PICTURE("picture_in_picture"),
    USE_CUSTOM_RTC("custom_rtc_enabled"),
    BLACK_BACKGROUNDS("black_backgrounds"),
    INVERT_CONFIRM_BACK_CONTROLLER_BUTTONS("invert_confirm_back_controller_buttons"),

    ENABLE_FOLDER_BUTTON("enable_folder_button"),
    ENABLE_QLAUNCH_BUTTON("enable_qlaunch_button"),

    ENABLE_UPDATE_CHECKS("enable_update_checks"),
    SHOW_UPDATE_BUTTON("show_update_button"),
    UI_PRESS_FEEDBACK("ui_press_feedback"),
    UI_HAPTIC_FEEDBACK("ui_haptic_feedback"),
    UI_SOUND_FEEDBACK("ui_sound_feedback"),
    UI_ENTRANCE_ANIMATION("ui_entrance_animation"),
    UI_TRANSITION_ANIMATION("ui_transition_animation"),
    UI_LAUNCH_SPRING("ui_launch_spring"),
    JOYSTICK_REL_CENTER("joystick_rel_center"),
    DPAD_SLIDE("dpad_slide"),
    HAPTIC_FEEDBACK("haptic_feedback"),
    SHOW_INPUT_OVERLAY("show_input_overlay"),
    OVERLAY_SNAP_TO_GRID("overlay_snap_to_grid"),
    TOUCHSCREEN("touchscreen"),
    AIRPLANE_MODE("airplane_mode"),

    SHOW_SOC_OVERLAY("show_soc_overlay"),
    SHOW_BUILD_ID("show_build_id"),
    SHOW_DRIVER_VERSION("show_driver_version"),
    SHOW_DEVICE_MODEL("show_device_model"),
    SHOW_GPU_MODEL("show_gpu_model"),
    SHOW_SOC_MODEL("show_soc_model"),
    SHOW_FW_VERSION("show_firmware_version"),

    SOC_OVERLAY_BACKGROUND("soc_overlay_background"),
    ENABLE_INPUT_OVERLAY_AUTO_HIDE("enable_input_overlay_auto_hide"),
    HIDE_OVERLAY_ON_CONTROLLER_INPUT("hide_overlay_on_controller_input"),

    PERF_OVERLAY_BACKGROUND("perf_overlay_background"),
    SHOW_PERFORMANCE_OVERLAY("show_performance_overlay"),

    SHOW_FPS("show_fps"),
    SHOW_FRAMETIME("show_frame_time"),
    SHOW_APP_RAM_USAGE("show_app_ram_usage"),
    SHOW_SYSTEM_RAM_USAGE("show_system_ram_usage"),
    SHOW_BAT_TEMPERATURE("show_bat_temperature"),
    SHOW_POWER_INFO("show_power_info"),
    SHOW_SHADERS_BUILDING("show_shaders_building"),
    SHOW_SKIP_STATS("show_skip_stats"),

    DEBUG_FLUSH_BY_LINE("flush_line"),
    DONT_SHOW_DRIVER_SHADER_WARNING("dont_show_driver_shader_warning"),
    ENABLE_OVERLAY("enable_overlay"),

    // GPU Logging
    GPU_LOG_VULKAN_CALLS("gpu_log_vulkan_calls"),
    GPU_LOG_SHADER_DUMPS("gpu_log_shader_dumps"),
    DUMP_GUEST_SHADERS("dump_guest_shaders"),
    DUMP_MACROS("dump_macros"),
    GPU_LOG_MEMORY_TRACKING("gpu_log_memory_tracking"),
    GPU_LOG_DRIVER_DEBUG("gpu_log_driver_debug"),

    ENABLE_QUICK_SETTINGS("enable_quick_settings");

//  external fun isFrameSkippingEnabled(): Boolean
    external fun isFrameInterpolationEnabled(): Boolean

    override fun getBoolean(needsGlobal: Boolean): Boolean =
        // use_docked_mode is a SwitchableSetting<ConsoleMode> in C++; read it through the typed
        // accessor rather than the generic bool bridge, which type-puns the enum value.
        if (this == USE_DOCKED_MODE) {
            NativeConfig.getUseDockedMode(needsGlobal)
        } else {
            NativeConfig.getBoolean(key, needsGlobal)
        }

    override fun setBoolean(value: Boolean) {
        if (NativeConfig.isPerGameConfigLoaded()) {
            global = false
        }
        if (this == USE_DOCKED_MODE) {
            NativeConfig.setUseDockedMode(value)
        } else {
            NativeConfig.setBoolean(key, value)
        }
    }

    override val defaultValue: Boolean by lazy { NativeConfig.getDefaultToString(key).toBoolean() }

    override fun getValueAsString(needsGlobal: Boolean): String = getBoolean(needsGlobal).toString()

    override fun reset() = NativeConfig.setBoolean(key, defaultValue)
}
