// SPDX-FileCopyrightText: Copyright 2026 suyu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <fmt/ranges.h>

#include "common/logging.h"
#include <ranges>
#include "common/scope_exit.h"
#include "common/adpf.h"
#include "common/settings.h"
#include "core/core_timing.h"
#include "core/frontend/graphics_context.h"
#include "video_core/capture.h"
#include "video_core/gpu.h"
#include "video_core/present.h"
#include "video_core/renderer_vulkan/present/util.h"
#include "video_core/renderer_vulkan/renderer_vulkan.h"
#include "video_core/renderer_vulkan/vk_blit_screen.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_state_tracker.h"
#include "video_core/renderer_vulkan/vk_swapchain.h"
#include "video_core/textures/decoders.h"
#include "video_core/vulkan_common/vulkan_debug_callback.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_instance.h"
#include "video_core/vulkan_common/vulkan_library.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_surface.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#ifdef __ANDROID__
#include <jni.h>
#endif
namespace Vulkan {
namespace {

constexpr VkExtent2D CaptureImageSize{
    .width = VideoCore::Capture::LinearWidth,
    .height = VideoCore::Capture::LinearHeight,
};

constexpr VkExtent3D CaptureImageExtent{
    .width = VideoCore::Capture::LinearWidth,
    .height = VideoCore::Capture::LinearHeight,
    .depth = VideoCore::Capture::LinearDepth,
};

constexpr VkFormat CaptureFormat = VK_FORMAT_A8B8G8R8_UNORM_PACK32;

std::string GetReadableVersion(u32 version) {
    return fmt::format("{}.{}.{}", VK_VERSION_MAJOR(version), VK_VERSION_MINOR(version),
                       VK_VERSION_PATCH(version));
}

std::string GetDriverVersion(const Device& device) {
    // Extracted from
    // https://github.com/SaschaWillems/vulkan.gpuinfo.org/blob/5dddea46ea1120b0df14eef8f15ff8e318e35462/functions.php#L308-L314
    const u32 version = device.GetDriverVersion();

    if (device.GetDriverID() == VK_DRIVER_ID_NVIDIA_PROPRIETARY) {
        const u32 major = (version >> 22) & 0x3ff;
        const u32 minor = (version >> 14) & 0x0ff;
        const u32 secondary = (version >> 6) & 0x0ff;
        const u32 tertiary = version & 0x003f;
        return fmt::format("{}.{}.{}.{}", major, minor, secondary, tertiary);
    }
    if (device.GetDriverID() == VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS) {
        const u32 major = version >> 14;
        const u32 minor = version & 0x3fff;
        return fmt::format("{}.{}", major, minor);
    }
    return GetReadableVersion(version);
}

std::string BuildCommaSeparatedExtensions(
    const std::set<std::string, std::less<>>& available_extensions) {
    return fmt::format("{}", fmt::join(available_extensions, ","));
}

} // Anonymous namespace

Device CreateDevice(const vk::Instance& instance, const vk::InstanceDispatch& dld, VkSurfaceKHR surface) {
    const std::vector<VkPhysicalDevice> devices = instance.EnumeratePhysicalDevices();
    const u32 device_index = Settings::values.vulkan_device.GetValue();
    if (device_index >= u32(devices.size())) {
        LOG_ERROR(Render_Vulkan, "Invalid device index {}!", device_index);
        throw vk::Exception(VK_ERROR_INITIALIZATION_FAILED);
    }
    const vk::PhysicalDevice physical_device(devices[device_index], dld);
    return Device(*instance, physical_device, surface, dld);
}

RendererVulkan::RendererVulkan(Core::Frontend::EmuWindow& emu_window,
                               Tegra::MaxwellDeviceMemoryManager& device_memory_,
                               Tegra::GPU& gpu_,
                               std::unique_ptr<Core::Frontend::GraphicsContext> context_)
try
    : RendererBase(emu_window, std::move(context_))
    , device_memory(device_memory_)
    , gpu(gpu_)
    , library(OpenLibrary(context.get()))
    , dld()
    // Create raw Vulkan instance first
    , instance(CreateInstance(*library,
                            dld,
                            VK_API_VERSION_1_1,
                            render_window.GetWindowInfo().type,
                            Settings::values.renderer_debug.GetValue()))
    // Create debug messenger if debug is enabled
    , debug_messenger(Settings::values.renderer_debug ? CreateDebugUtilsCallback(instance)
                                                    : vk::DebugUtilsMessenger{})
    // Create surface
    , surface(CreateSurface(instance, render_window.GetWindowInfo()))
    , device(CreateDevice(instance, dld, *surface))
    , memory_allocator(device)
    , state_tracker()
    , scheduler(device, state_tracker)
    , frame_gen{memory_allocator, scheduler}
    , swapchain(*surface,
                device,
                scheduler,
               render_window.GetFramebufferLayout().width,
               render_window.GetFramebufferLayout().height)
    , present_manager(instance,
                      render_window,
                      device,
                      memory_allocator,
                      scheduler,
                      swapchain,
                      surface)
    , blit_swapchain(device_memory,
                   device,
                   memory_allocator,
                   present_manager,
                   scheduler,
                   PresentFiltersForDisplay)
    , blit_capture(device_memory,
                   device,
                   memory_allocator,
                   present_manager,
                   scheduler,
                   PresentFiltersForDisplay)
    , blit_applet(device_memory,
                  device,
                  memory_allocator,
                  present_manager,
                  scheduler,
                  PresentFiltersForAppletCapture)
    , rasterizer(render_window, gpu, device_memory, device, memory_allocator, state_tracker, scheduler) {

    is_headless = (render_window.GetWindowInfo().type == Core::Frontend::WindowSystemType::Headless);

    applied_resolution_setup = static_cast<u32>(Settings::values.resolution_setup.GetValue());

#ifndef __ANDROID__
    // TurboMode only exists to submit a periodic compute dispatch on desktop. Its loop is compiled
    // out on Android, so registering it would wake a thread on every submission for nothing.
    if (Settings::values.renderer_force_max_clock.GetValue() && device.ShouldBoostClocks()) {
        turbo_mode.emplace(instance, dld);
        scheduler.RegisterOnSubmit([this] { turbo_mode->QueueSubmitted(); });
    }
#endif

    Report();
} catch (const vk::Exception& exception) {
    LOG_ERROR(Render_Vulkan, "Vulkan initialization failed with error: {}", exception.what());
    throw std::runtime_error{fmt::format("Vulkan initialization error {}", exception.what())};
}

RendererVulkan::~RendererVulkan() {
    scheduler.RegisterOnSubmit([] {});
    void(device.GetLogical().WaitIdle());
}

void RendererVulkan::Composite(std::span<const Tegra::FramebufferConfig> framebuffers) {
    // DRS is stepped first so a level change this frame is applied by the rescale below.
    TickDynamicResolution();
    ApplyPendingResolutionChange();

    SCOPE_EXIT {
        render_window.OnFrameDisplayed();
    };

    // Keep the layer list for the on-demand applet capture. Compositing a second 1280x720 pass
    // here cost ~28% of the display's pixel count on every frame, for an image that only the
    // guest's capture request (SharedBufferManager) ever reads.
    applet_layers.assign(framebuffers.begin(), framebuffers.end());

    if (is_headless) {
        static unsigned headless_composite_count = 0;
        ++headless_composite_count;
        if (headless_composite_count <= 5 || (headless_composite_count % 60) == 0) {
            LOG_INFO(Render_Vulkan, "Headless Composite #{}, {} framebuffer layers",
                     headless_composite_count, framebuffers.size());
            fprintf(stderr, "[suyu-vulkan] Headless Composite #%u, %zu layers\n",
                    headless_composite_count, framebuffers.size());
            fflush(stderr);
        }

        RenderScreenshot(framebuffers);

        if (!framebuffers.empty()) {
            const Layout::FramebufferLayout layout{render_window.GetFramebufferLayout()};
            headless_width = layout.width;
            headless_height = layout.height;
            const VkDeviceSize buffer_size = headless_width * headless_height * 4;

            auto dst_buffer = RenderToBuffer(framebuffers, layout,
                                             VK_FORMAT_B8G8R8A8_UNORM, buffer_size);
            headless_frame_data.resize(buffer_size);
            std::memcpy(headless_frame_data.data(), dst_buffer.Mapped().data(), buffer_size);
        }

        gpu.RendererFrameEndNotify();
        rasterizer.TickFrame();
        return;
    }

    if (!render_window.IsShown()) {
        return;
    }

    RenderScreenshot(framebuffers);

    // Static frame elision: the composition pass would read the guest layer and write the same
    // pixels back into a freshly acquired swapchain image. When the guest recorded no draw since
    // the last presented frame and the layer layout is unchanged, nothing about the displayed
    // image can differ, so the pass is skipped and the presentation engine keeps the frame it
    // already has. That removes a full-screen read plus write for the frame at zero quality cost.
    if (CanSkipStaticFrame(framebuffers)) {
        gpu.RendererFrameEndNotify();
        rasterizer.TickFrame();
        return;
    }

    Frame* frame = present_manager.GetRenderFrame();

    scheduler.RequestOutsideRenderPassOperationContext();
    blit_swapchain.DrawToFrame(device, rasterizer, frame, framebuffers,
                               render_window.GetFramebufferLayout(), swapchain.GetImageCount(),
                               swapchain.GetImageViewFormat());
    // Direct present renders into an image acquired from the WSI, so the composition submission
    // must wait for the acquire semaphore before the render pass performs its UNDEFINED ->
    // PRESENT_SRC_KHR transition. The fallback path returns VK_NULL_HANDLE and is unaffected.
    scheduler.Flush(*frame->render_ready, present_manager.GetPresentWaitSemaphore());

    // Lemon FG (ported from Lemon-Project): analyse the composed frame, then present the
    // interpolated frames between it and the next real one.
    frame_gen.Process(device, frame, swapchain.GetImageFormat());
    const size_t generated_frames = frame_gen.GeneratedFrameCount();
    for (size_t generation = 0; generation < generated_frames; ++generation) {
        Frame* generated = present_manager.GetRenderFrame();
        frame_gen.GenerateInto(device, generated, generation);
        scheduler.Flush(*generated->render_ready);
        present_manager.Present(generated);
    }

    present_manager.Present(frame);
    RememberCompositedFrame(framebuffers);

    gpu.RendererFrameEndNotify();
    rasterizer.TickFrame();
}

bool RendererVulkan::CanSkipStaticFrame(
    std::span<const Tegra::FramebufferConfig> framebuffers) const {
    if (!Settings::values.renderer_static_frame_skip.GetValue() || is_headless) {
        return false;
    }
    // Frame generation is not part of use_direct_present (see vk_present_manager.cpp), and the
    // skip path below returns before frame_gen.Process runs, so it must never be taken while
    // interpolation is enabled or the generated frames would stall.
    if (Settings::values.frame_gen.GetValue()) {
        return false;
    }
    // Only the Mali profile composites straight into the acquired swapchain image; the copy path
    // re-presents an intermediate image and keeps its own ownership rules.
    if (!device.IsMalikanMode() || !has_composited_frame) {
        return false;
    }
    // A resize, a resolution change or a lost surface has to go through the normal path so the
    // swapchain is recreated at the new extent and the new scale is used by the next composition.
    const Layout::FramebufferLayout& layout = render_window.GetFramebufferLayout();
    if (swapchain.NeedsRecreation() || applied_resolution_setup != composited_resolution_setup ||
        layout.width != composited_layout.width ||
        layout.height != composited_layout.height || layout.is_srgb != composited_layout.is_srgb ||
        layout.screen.left != composited_layout.screen.left ||
        layout.screen.top != composited_layout.screen.top ||
        layout.screen.right != composited_layout.screen.right ||
        layout.screen.bottom != composited_layout.screen.bottom) {
        return false;
    }
    // Any draw recorded since the last presented frame means the guest produced new pixels.
    if (rasterizer.TotalDraws() != composited_draw_count) {
        return false;
    }
    // The guest can also hand over a different surface without drawing, for example on a flip.
    if (framebuffers.size() != composited_layers.size()) {
        return false;
    }
    for (size_t i = 0; i < framebuffers.size(); ++i) {
        const Tegra::FramebufferConfig& current = framebuffers[i];
        const Tegra::FramebufferConfig& previous = composited_layers[i];
        if (current.address != previous.address || current.offset != previous.offset ||
            current.width != previous.width || current.height != previous.height ||
            current.stride != previous.stride || current.pixel_format != previous.pixel_format ||
            current.transform_flags != previous.transform_flags ||
            current.blending != previous.blending ||
            current.crop_rect.left != previous.crop_rect.left ||
            current.crop_rect.top != previous.crop_rect.top ||
            current.crop_rect.right != previous.crop_rect.right ||
            current.crop_rect.bottom != previous.crop_rect.bottom) {
            return false;
        }
    }
    return true;
}

void RendererVulkan::RememberCompositedFrame(
    std::span<const Tegra::FramebufferConfig> framebuffers) {
    composited_layers.assign(framebuffers.begin(), framebuffers.end());
    composited_layout = render_window.GetFramebufferLayout();
    composited_draw_count = rasterizer.TotalDraws();
    composited_resolution_setup = applied_resolution_setup;
    has_composited_frame = true;
}

void RendererVulkan::ApplyPendingResolutionChange() {
    // The renderer owns this translation on purpose. Writing Settings::values.resolution_info from
    // the UI thread while the GPU thread read it for a draw was a data race, and it could make the
    // render targets switch size one frame before their rescaled copies were reallocated.
    const u32 user_setup = static_cast<u32>(Settings::values.resolution_setup.GetValue());
    // Fold the DRS offset in: while the policy holds the resolution down, the effective pick is
    // drs_offset ladder steps below the user's setting, never above it and never below Res1_4X.
    // drs_offset is written from this (GPU) thread only, so no lock is needed.
    const u32 setup = static_cast<u32>(std::clamp(
        static_cast<int>(user_setup) - drs_offset,
        static_cast<int>(Settings::ResolutionSetup::Res1_4X), static_cast<int>(user_setup)));
    if (setup == applied_resolution_setup) {
        return;
    }
    applied_resolution_setup = setup;

    // The frame the guest just finished was recorded with the old factor, and it may still sit in
    // an open render pass. Close it and idle the device, then release the rescaled allocations:
    // each one is sized for the factor that is no longer selected, so none of them can be reused.
    // The next draw rebuilds them and render_targets.size follows the new factor.
    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Finish();

    // Dropping must happen while resolution_info still describes the old factor: the texture cache
    // charges each copy with GetScaledImageSizeBytes() at the time ScaleUp() created it, so refunding
    // with the new factor would leave total_used_memory skewed (underflow if the factor grew).
    rasterizer.GetTextureCache().InvalidateRescaledImages();
    // Under DRS the effective pick differs from the setting itself, so translate the folded value
    // instead of letting UpdateRescalingInfo re-read the user's setting.
    Settings::TranslateResolutionInfo(static_cast<Settings::ResolutionSetup>(setup),
                                      Settings::values.resolution_info);

    LOG_INFO(Render_Vulkan, "[Rescale] Internal resolution applied live: {}",
             Settings::values.resolution_info.up_factor);
}

void RendererVulkan::TickDynamicResolution() {
    const u32 user_setup = static_cast<u32>(Settings::values.resolution_setup.GetValue());
    const bool enabled = Settings::values.renderer_drs.GetValue();
    // The policy walks the Res* ladder only: ResTarget* picks derive their scale from a target
    // height and have no position on the ladder, so DRS stays inert for those (and for picks at
    // Res1_4X..Res3_4X by construction of the bounds below).
    const bool usable = user_setup >= static_cast<u32>(Settings::ResolutionSetup::Res1X) &&
                        user_setup <= static_cast<u32>(Settings::ResolutionSetup::Res8X);
    if (!enabled || !usable) {
        if (drs_active) {
            LOG_INFO(Render_Vulkan,
                     "[DRS] deactivated; internal resolution returns to the user's pick");
        }
        drs_active = false;
        drs_offset = 0;
        drs_enabled_prev = enabled;
        drs_user_setup = user_setup;
        return;
    }
    // Rebase whenever the enable state or the user's pick changes: the policy's range is
    // [Res3_4X .. user pick], so a new pick needs a fresh Reset to keep level and range in sync.
    if (!drs_enabled_prev || drs_user_setup != user_setup) {
        drs_enabled_prev = true;
        drs_user_setup = user_setup;
        drs_policy.Reset(static_cast<int>(user_setup) - drs_offset,
                         static_cast<int>(Settings::ResolutionSetup::Res3_4X),
                         static_cast<int>(user_setup));
    }
    const std::int64_t present_ns = present_manager.LastPresentNs();
    if (present_ns <= 0) {
        // No present has been measured yet this session; the policy keeps its current level.
        return;
    }
    drs_policy.SetTarget(FramePacingTargetNs());
    const int level = drs_policy.Tick(present_ns, Common::ThermalHeadroom());
    const int offset = static_cast<int>(user_setup) - level;
    if (offset != drs_offset) {
        drs_offset = offset;
        drs_active = offset > 0;
        LOG_INFO(Render_Vulkan, "[DRS] level {} -> internal setup index {} (user setup {})", level,
                 level, user_setup);
    }
}

void RendererVulkan::Report() const {
    using namespace Common::Literals;
    const std::string vendor_name{device.GetVendorName()};
    const std::string model_name{device.GetModelName()};
    const std::string driver_version = GetDriverVersion(device);
    const std::string driver_name = fmt::format("{} {}", vendor_name, driver_version);

    const std::string api_version = GetReadableVersion(device.ApiVersion());

    const std::string extensions = BuildCommaSeparatedExtensions(device.GetAvailableExtensions());

    const auto available_vram = static_cast<f64>(device.GetDeviceLocalMemory()) / f64{1_GiB};

    LOG_INFO(Render_Vulkan, "Driver: {}", driver_name);
    LOG_INFO(Render_Vulkan, "Device: {}", model_name);
    LOG_INFO(Render_Vulkan, "Vulkan: {}", api_version);
    LOG_INFO(Render_Vulkan, "Available VRAM: {:.2f} GiB", available_vram);
}

vk::Buffer RendererVulkan::RenderToBuffer(std::span<const Tegra::FramebufferConfig> framebuffers,
                                          const Layout::FramebufferLayout& layout, VkFormat format,
                                          VkDeviceSize buffer_size) {
    auto frame = [&]() {
        Frame f{};
        f.image =
            CreateWrappedImage(memory_allocator, VkExtent2D{layout.width, layout.height}, format);
        f.image_view = CreateWrappedImageView(device, f.image, format);
        f.framebuffer = blit_capture.CreateFramebuffer(device, layout, *f.image_view, format);
        return f;
    }();

    auto dst_buffer = CreateWrappedBuffer(memory_allocator, buffer_size, MemoryUsage::Download);
    blit_capture.DrawToFrame(device, rasterizer, &frame, framebuffers, layout, 1, format);

    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([&](vk::CommandBuffer cmdbuf) {
        DownloadColorImage(cmdbuf, *frame.image, *dst_buffer,
                           VkExtent3D{layout.width, layout.height, 1});
    });

    // Ensure the copy is fully completed before saving the capture
    scheduler.Finish();

    // Copy backing image data to the capture buffer
    dst_buffer.Invalidate(0, dst_buffer.Mapped().size_bytes());
    return dst_buffer;
}

void RendererVulkan::RenderScreenshot(std::span<const Tegra::FramebufferConfig> framebuffers) {
    if (!renderer_settings.screenshot_requested) {
        return;
    }

    const auto& layout{renderer_settings.screenshot_framebuffer_layout};
    const auto dst_buffer = RenderToBuffer(framebuffers, layout, VK_FORMAT_B8G8R8A8_UNORM,
                                           layout.width * layout.height * 4);

    std::memcpy(renderer_settings.screenshot_bits, dst_buffer.Mapped().data(),
                dst_buffer.Mapped().size());
    renderer_settings.screenshot_complete_callback(false);
    renderer_settings.screenshot_requested = false;
}

std::vector<u8> RendererVulkan::GetAppletCaptureBuffer() {
    using namespace VideoCore::Capture;

    std::vector<u8> out(VideoCore::Capture::TiledSize);

    // Render the applet layer here instead of in Composite(). This runs on the GPU thread through
    // RequestSyncOperation, so it composes exactly the frame the guest is asking about and costs
    // nothing on frames nobody asks for.
    if (!applet_layers.empty()) {
        RenderAppletCaptureLayer(applet_layers);
    }

    if (!applet_frame.image) {
        return out;
    }

    const auto dst_buffer =
        CreateWrappedBuffer(memory_allocator, VideoCore::Capture::TiledSize, MemoryUsage::Download);

    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([&](vk::CommandBuffer cmdbuf) {
        DownloadColorImage(cmdbuf, *applet_frame.image, *dst_buffer, CaptureImageExtent);
    });

    // Ensure the copy is fully completed before writing the capture
    scheduler.Finish();

    // Swizzle image data to the capture buffer
    dst_buffer.Invalidate(0, dst_buffer.Mapped().size_bytes());
    Tegra::Texture::SwizzleTexture(out, dst_buffer.Mapped(), BytesPerPixel, LinearWidth,
                                   LinearHeight, LinearDepth, BlockHeight, BlockDepth);

    return out;
}

void RendererVulkan::RenderAppletCaptureLayer(
    std::span<const Tegra::FramebufferConfig> framebuffers) {
    if (!applet_frame.image) {
        applet_frame.image = CreateWrappedImage(memory_allocator, CaptureImageSize, CaptureFormat);
        applet_frame.image_view = CreateWrappedImageView(device, applet_frame.image, CaptureFormat);
        applet_frame.framebuffer = blit_applet.CreateFramebuffer(device,
            VideoCore::Capture::Layout, *applet_frame.image_view, CaptureFormat);
    }

    scheduler.RequestOutsideRenderPassOperationContext();
    blit_applet.DrawToFrame(device, rasterizer, &applet_frame, framebuffers, VideoCore::Capture::Layout, 1,
                            CaptureFormat);
}

} // namespace Vulkan
