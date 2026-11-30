// SPDX-FileCopyrightText: Copyright 2026 suyu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <array>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <system_error>
#include <thread>
#include <string>
#include <utility>
#include <vector>
#include <numeric>
#ifdef __ANDROID__
#include <cstdio>
#include <unistd.h>
#endif
#include "common/memory_budget.h"
#include "common/cityhash.h"
#include "common/fs/fs.h"
#include "common/fs/path_util.h"
#include "common/thread_worker.h"
#include "core/core.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/maxwell/control_flow.h"
#include "shader_recompiler/frontend/maxwell/translate_program.h"
#include "shader_recompiler/program_header.h"
#include "shader_recompiler/shader_info_serialize.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/memory_manager.h"
#include "video_core/renderer_vulkan/fixed_pipeline_state.h"
#include "video_core/renderer_vulkan/maxwell_to_vk.h"
#include "video_core/renderer_vulkan/pipeline_helper.h"
#include "video_core/renderer_vulkan/pipeline_statistics.h"
#include "video_core/renderer_vulkan/vk_compute_pipeline.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include "video_core/renderer_vulkan/vk_state_tracker.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/dirty_flags.h"
#include "video_core/shader_cache.h"
#include "video_core/shader_environment.h"
#include "video_core/shader_notify.h"
#include "video_core/surface.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "common/settings.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#include "video_core/gpu_logging/gpu_logging.h"

#ifdef __ANDROID__
#include "../../android/app/src/main/jni/android_settings.h"
#endif

namespace Vulkan {

namespace {
using Shader::Backend::SPIRV::EmitSPIRV;
using Shader::Maxwell::ConvertLegacyToGeneric;
using Shader::Maxwell::GenerateGeometryPassthrough;
using Shader::Maxwell::MergeDualVertexPrograms;
using Shader::Maxwell::TranslateProgram;
using VideoCommon::ComputeEnvironment;
using VideoCommon::FileEnvironment;
using VideoCommon::GenericEnvironment;
using VideoCommon::GraphicsEnvironment;

constexpr u32 CACHE_VERSION = 22; // bumped with SPIRV_CACHE_VERSION for shadow_compare_bypass
constexpr std::array<char, 8> VULKAN_CACHE_MAGIC_NUMBER{'y', 'u', 'z', 'u', 'v', 'k', 'c', 'h'};

constexpr u32 SPIRV_CACHE_MAGIC = 0x43565053; // "SPVC"
constexpr u32 SPIRV_CACHE_VERSION = 7; // bumped: shadow bypass defaults to constant 1.0 (manual compare gated on shadow_compare_manual_flip); gather dref uses Texture() sampled image
constexpr size_t MAX_CACHED_STAGES = 5;
constexpr size_t MAX_CACHED_SPIRV_WORDS = 16 * 1024 * 1024 / sizeof(u32);
constexpr size_t MAX_CACHED_PAYLOAD_SIZE = 64 * 1024 * 1024;

// Upper bound for the device-wide (cross-title) driver pipeline cache. It is shared by every
// game booted on this device/driver, so it is allowed to grow much larger than a per-title
// cache, but it must not grow without bound: it is read in full on every boot.
constexpr size_t MAX_GLOBAL_PIPELINE_CACHE_SIZE = 64 * 1024 * 1024;
constexpr u32 CHECKPOINT_PIPELINE_THRESHOLD = 16;

struct CachedStage {
    u32 stage_index{};
    std::vector<u32> spirv;
    Shader::Info info;
};

// Five-word placeholder serialized in place of a passthrough geometry shader that was elided
// because the driver lacks SPV_NV_geometry_shader_passthrough. It passes the SPIR-V header
// sanity checks in DeserializeCachedStages but is never handed to vkCreateShaderModule: the
// consumer treats a stage whose cached SPIR-V equals this marker as absent.
constexpr std::array<u32, 5> kElidedGeometryStageMarker{
    0x07230203U, // magic
    0x00010000U, // version 1.0
    0U,
    1U, // generator id bound must be non-zero
    0U,
};

bool IsElidedGeometryStageMarker(const std::vector<u32>& spirv) {
    return spirv.size() == kElidedGeometryStageMarker.size() &&
           std::equal(spirv.begin(), spirv.end(), kElidedGeometryStageMarker.begin());
}

std::vector<u8> SerializeCachedStages(std::span<const CachedStage> stages, u64 salt) {
    std::vector<u8> out;
    Shader::Serialize::AppendU32(out, SPIRV_CACHE_MAGIC);
    Shader::Serialize::AppendU32(out, SPIRV_CACHE_VERSION);
    Shader::Serialize::AppendU64(out, salt);
    Shader::Serialize::AppendU32(out, static_cast<u32>(stages.size()));
    for (const CachedStage& stage : stages) {
        Shader::Serialize::AppendU32(out, stage.stage_index);
        Shader::Serialize::AppendU32(out, static_cast<u32>(stage.spirv.size()));
        for (const u32 word : stage.spirv) {
            Shader::Serialize::AppendU32(out, word);
        }
        std::vector<u8> info_bytes;
        Shader::Serialize::AppendInfo(info_bytes, stage.info);
        Shader::Serialize::AppendU32(out, static_cast<u32>(info_bytes.size()));
        out.insert(out.end(), info_bytes.begin(), info_bytes.end());
    }
    return out;
}

bool DeserializeCachedStages(std::span<const u8> payload, u64 salt,
                             std::array<std::optional<CachedStage>, MAX_CACHED_STAGES>& stages) {
    Shader::Serialize::Reader reader{payload};
    u32 magic{};
    u32 version{};
    u64 cached_salt{};
    u32 count{};
    if (!reader.ReadU32(magic) || magic != SPIRV_CACHE_MAGIC) {
        return false;
    }
    if (!reader.ReadU32(version) || version != SPIRV_CACHE_VERSION) {
        return false;
    }
    if (!reader.ReadU64(cached_salt) || cached_salt != salt) {
        return false;
    }
    if (!reader.ReadU32(count) || count == 0 || count > MAX_CACHED_STAGES) {
        return false;
    }
    for (u32 i = 0; i < count; ++i) {
        u32 stage_index{};
        u32 word_count{};
        if (!reader.ReadU32(stage_index) || stage_index >= MAX_CACHED_STAGES) {
            return false;
        }
        if (stages[stage_index]) {
            return false;
        }
        // Bound the allocation by what the entry can actually contain, not just by the global
        // limit: a corrupt count must not be able to reserve 16 MiB per stage.
        if (!reader.ReadU32(word_count) || word_count < 5 ||
            word_count > MAX_CACHED_SPIRV_WORDS ||
            static_cast<size_t>(word_count) * sizeof(u32) > reader.Remaining()) {
            return false;
        }
        CachedStage stage;
        stage.stage_index = stage_index;
        stage.spirv.resize(word_count);
        for (u32& word : stage.spirv) {
            if (!reader.ReadU32(word)) {
                return false;
            }
        }
        // Magic, version 1.x and a non-zero id bound. Anything else is corrupt and must not be
        // handed to vkCreateShaderModule.
        if (stage.spirv[0] != 0x07230203U || (stage.spirv[1] & 0xFFFF0000U) != 0x00010000U ||
            stage.spirv[3] == 0) {
            return false;
        }
        u32 info_size{};
        if (!reader.ReadU32(info_size) || info_size > reader.Remaining()) {
            return false;
        }
        std::vector<u8> info_bytes(info_size);
        if (!reader.ReadBytes(info_bytes)) {
            return false;
        }
        Shader::Serialize::Reader info_reader{info_bytes};
        if (!Shader::Serialize::ReadInfo(info_reader, stage.info) ||
            info_reader.Remaining() != 0) {
            return false;
        }
        stages[stage_index] = std::move(stage);
    }
    return reader.Remaining() == 0;
}

std::vector<u8> ReadCachedPayload(std::ifstream& file) {
    u32 magic{};
    u32 size{};
    u64 expected_checksum{};
    file.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    file.read(reinterpret_cast<char*>(&size), sizeof(size));
    file.read(reinterpret_cast<char*>(&expected_checksum), sizeof(expected_checksum));
    if (magic != VideoCommon::PIPELINE_EXTRA_DATA_MAGIC || size == 0 ||
        size > MAX_CACHED_PAYLOAD_SIZE) {
        file.setstate(std::ios::failbit);
        return {};
    }
    std::vector<u8> payload(size);
    file.read(reinterpret_cast<char*>(payload.data()), size);

    // A truncated or partially-written entry must never reach the driver: the payload is SPIR-V
    // plus shader reflection data, and building a pipeline from garbage is a hard crash.
    u64 checksum{1469598103934665603ULL};
    for (const u8 byte : payload) {
        checksum = (checksum ^ byte) * 1099511628211ULL;
    }
    if (checksum != expected_checksum) {
        file.setstate(std::ios::failbit);
        return {};
    }
    return payload;
}

template <typename Container>
auto MakeSpan(Container& container) {
    return std::span(container.data(), container.size());
}

Shader::OutputTopology MaxwellToOutputTopology(Maxwell::PrimitiveTopology topology) {
    switch (topology) {
    case Maxwell::PrimitiveTopology::Points:
        return Shader::OutputTopology::PointList;
    case Maxwell::PrimitiveTopology::LineStrip:
        return Shader::OutputTopology::LineStrip;
    default:
        return Shader::OutputTopology::TriangleStrip;
    }
}

Shader::CompareFunction MaxwellToCompareFunction(Maxwell::ComparisonOp comparison) {
    switch (comparison) {
    case Maxwell::ComparisonOp::Never_D3D:
    case Maxwell::ComparisonOp::Never_GL:
        return Shader::CompareFunction::Never;
    case Maxwell::ComparisonOp::Less_D3D:
    case Maxwell::ComparisonOp::Less_GL:
        return Shader::CompareFunction::Less;
    case Maxwell::ComparisonOp::Equal_D3D:
    case Maxwell::ComparisonOp::Equal_GL:
        return Shader::CompareFunction::Equal;
    case Maxwell::ComparisonOp::LessEqual_D3D:
    case Maxwell::ComparisonOp::LessEqual_GL:
        return Shader::CompareFunction::LessThanEqual;
    case Maxwell::ComparisonOp::Greater_D3D:
    case Maxwell::ComparisonOp::Greater_GL:
        return Shader::CompareFunction::Greater;
    case Maxwell::ComparisonOp::NotEqual_D3D:
    case Maxwell::ComparisonOp::NotEqual_GL:
        return Shader::CompareFunction::NotEqual;
    case Maxwell::ComparisonOp::GreaterEqual_D3D:
    case Maxwell::ComparisonOp::GreaterEqual_GL:
        return Shader::CompareFunction::GreaterThanEqual;
    case Maxwell::ComparisonOp::Always_D3D:
    case Maxwell::ComparisonOp::Always_GL:
        return Shader::CompareFunction::Always;
    }
    UNIMPLEMENTED_MSG("Unimplemented comparison op={}", comparison);
    return {};
}

Shader::AttributeType CastAttributeType(const FixedPipelineState::VertexAttribute& attr) {
    if (attr.enabled == 0) {
        return Shader::AttributeType::Disabled;
    }
    switch (attr.Type()) {
    case Maxwell::VertexAttribute::Type::UnusedEnumDoNotUseBecauseItWillGoAway:
        ASSERT_MSG(false, "Invalid vertex attribute type!");
        return Shader::AttributeType::Disabled;
    case Maxwell::VertexAttribute::Type::SNorm:
    case Maxwell::VertexAttribute::Type::UNorm:
    case Maxwell::VertexAttribute::Type::Float:
        return Shader::AttributeType::Float;
    case Maxwell::VertexAttribute::Type::SInt:
        return Shader::AttributeType::SignedInt;
    case Maxwell::VertexAttribute::Type::UInt:
        return Shader::AttributeType::UnsignedInt;
    case Maxwell::VertexAttribute::Type::UScaled:
        return Shader::AttributeType::UnsignedScaled;
    case Maxwell::VertexAttribute::Type::SScaled:
        return Shader::AttributeType::SignedScaled;
    }
    return Shader::AttributeType::Float;
}

Shader::AttributeType AttributeType(const FixedPipelineState& state, size_t index) {
    switch (state.DynamicAttributeType(index)) {
    case 0:
        return Shader::AttributeType::Disabled;
    case 1:
        return Shader::AttributeType::Float;
    case 2:
        return Shader::AttributeType::SignedInt;
    case 3:
        return Shader::AttributeType::UnsignedInt;
    }
    return Shader::AttributeType::Disabled;
}

Shader::RuntimeInfo MakeRuntimeInfo(std::span<const Shader::IR::Program> programs,
                                    const GraphicsPipelineCacheKey& key,
                                    const Shader::IR::Program& program,
                                    const Shader::IR::Program* previous_program,
                                    const Vulkan::Device& device) {
    Shader::RuntimeInfo info;
    if (previous_program) {
        info.previous_stage_stores = previous_program->info.stores;
        info.previous_stage_legacy_stores_mapping = previous_program->info.legacy_stores_mapping;
        if (previous_program->is_geometry_passthrough) {
            info.previous_stage_stores.mask |= previous_program->info.passthrough.mask;
        }
    } else {
        info.previous_stage_stores.mask.set();
    }
    const Shader::Stage stage{program.stage};
    const bool has_geometry{key.unique_hashes[4] != 0 && !programs[4].is_geometry_passthrough};
    const bool gl_ndc{key.state.ndc_minus_one_to_one != 0};
    const float point_size{std::bit_cast<float>(key.state.point_size)};
    switch (stage) {
    case Shader::Stage::VertexB:
        if (!has_geometry) {
            if (key.state.topology == Maxwell::PrimitiveTopology::Points) {
                info.fixed_state_point_size = point_size;
            }
            if (key.state.xfb_enabled) {
                if (device.IsExtTransformFeedbackSupported()) {
                    auto [varyings, count] =
                        VideoCommon::MakeTransformFeedbackVaryings(key.state.xfb_state);
                    info.xfb_varyings = varyings;
                    info.xfb_count = count;
                } else {
                    LOG_WARNING(Render_Vulkan, "XFB requested in pipeline key but device lacks VK_EXT_transform_feedback; ignoring XFB decorations");
                }
            }
            info.convert_depth_mode = gl_ndc;
        }
        if (key.state.dynamic_vertex_input) {
            for (size_t index = 0; index < Maxwell::NumVertexAttributes; ++index) {
                info.generic_input_types[index] = AttributeType(key.state, index);
            }
        } else {
            std::ranges::transform(key.state.attributes, info.generic_input_types.begin(),
                                   &CastAttributeType);
        }
        break;
    case Shader::Stage::TessellationEval:
        info.tess_clockwise = key.state.tessellation_clockwise != 0;
        info.tess_primitive = [&key] {
            const u32 raw{key.state.tessellation_primitive.Value()};
            switch (static_cast<Maxwell::Tessellation::DomainType>(raw)) {
            case Maxwell::Tessellation::DomainType::Isolines:
                return Shader::TessPrimitive::Isolines;
            case Maxwell::Tessellation::DomainType::Triangles:
                return Shader::TessPrimitive::Triangles;
            case Maxwell::Tessellation::DomainType::Quads:
                return Shader::TessPrimitive::Quads;
            }
            ASSERT(false);
            return Shader::TessPrimitive::Triangles;
        }();
        info.tess_spacing = [&] {
            const u32 raw{key.state.tessellation_spacing};
            switch (static_cast<Maxwell::Tessellation::Spacing>(raw)) {
            case Maxwell::Tessellation::Spacing::Integer:
                return Shader::TessSpacing::Equal;
            case Maxwell::Tessellation::Spacing::FractionalOdd:
                return Shader::TessSpacing::FractionalOdd;
            case Maxwell::Tessellation::Spacing::FractionalEven:
                return Shader::TessSpacing::FractionalEven;
            }
            ASSERT(false);
            return Shader::TessSpacing::Equal;
        }();
        break;
    case Shader::Stage::Geometry:
        if (program.output_topology == Shader::OutputTopology::PointList) {
            info.fixed_state_point_size = point_size;
        }
        if (key.state.xfb_enabled != 0) {
            if (device.IsExtTransformFeedbackSupported()) {
                auto [varyings, count] =
                    VideoCommon::MakeTransformFeedbackVaryings(key.state.xfb_state);
                info.xfb_varyings = varyings;
                info.xfb_count = count;
            } else {
                LOG_WARNING(Render_Vulkan, "XFB requested in pipeline key but device lacks VK_EXT_transform_feedback; ignoring XFB decorations");
            }
        }
        info.convert_depth_mode = gl_ndc;
        break;
    case Shader::Stage::Fragment: {
        info.alpha_test_func = MaxwellToCompareFunction(
            key.state.UnpackComparisonOp(key.state.alpha_test_func.Value()));
        info.alpha_test_reference = std::bit_cast<float>(key.state.alpha_test_ref);

        info.dual_source_blend = key.state.attachment0_dual_source_blend != 0;

        if (device.IsMoltenVK()) {
            for (size_t i = 0; i < 8; ++i) {
                const auto format = static_cast<Tegra::RenderTargetFormat>(key.state.color_formats[i]);
                const auto pixel_format = VideoCore::Surface::PixelFormatFromRenderTargetFormat(format);
                if (VideoCore::Surface::IsPixelFormatInteger(pixel_format)) {
                    if (VideoCore::Surface::IsPixelFormatSignedInteger(pixel_format)) {
                        info.color_output_types[i] = Shader::AttributeType::SignedInt;
                    } else {
                        info.color_output_types[i] = Shader::AttributeType::UnsignedInt;
                    }
                } else {
                    info.color_output_types[i] = Shader::AttributeType::Float;
                }
            }
        }
        break;
    }
    default:
        break;
    }
    switch (key.state.topology) {
    case Maxwell::PrimitiveTopology::Points:
        info.input_topology = Shader::InputTopology::Points;
        break;
    case Maxwell::PrimitiveTopology::Lines:
    case Maxwell::PrimitiveTopology::LineLoop:
    case Maxwell::PrimitiveTopology::LineStrip:
        info.input_topology = Shader::InputTopology::Lines;
        break;
    case Maxwell::PrimitiveTopology::Triangles:
    case Maxwell::PrimitiveTopology::TriangleStrip:
    case Maxwell::PrimitiveTopology::TriangleFan:
    case Maxwell::PrimitiveTopology::Quads:
    case Maxwell::PrimitiveTopology::QuadStrip:
    case Maxwell::PrimitiveTopology::Polygon:
    case Maxwell::PrimitiveTopology::Patches:
        info.input_topology = Shader::InputTopology::Triangles;
        break;
    case Maxwell::PrimitiveTopology::LinesAdjacency:
    case Maxwell::PrimitiveTopology::LineStripAdjacency:
        info.input_topology = Shader::InputTopology::LinesAdjacency;
        break;
    case Maxwell::PrimitiveTopology::TrianglesAdjacency:
    case Maxwell::PrimitiveTopology::TriangleStripAdjacency:
        info.input_topology = Shader::InputTopology::TrianglesAdjacency;
        break;
    }
    info.force_early_z = key.state.early_z != 0;
    info.y_negate = key.state.y_negate != 0;
    return info;
}

#ifdef __ANDROID__
size_t GetAndroidPipelineWorkerLimit() {
    const size_t fallback_worker_limit =
        std::max<size_t>(static_cast<size_t>(std::thread::hardware_concurrency()), 2) - 1;
    const long configured_cpu_count = sysconf(_SC_NPROCESSORS_CONF);
    if (configured_cpu_count <= 0) {
        return fallback_worker_limit;
    }
    const size_t cpu_count = static_cast<size_t>(configured_cpu_count);

    std::vector<std::pair<size_t, size_t>> cores;
    cores.reserve(cpu_count);
    for (size_t cpu = 0; cpu < cpu_count; ++cpu) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/";
        size_t capacity = 0;
        for (const char* file : {"cpu_capacity", "cpufreq/cpuinfo_max_freq"}) {
            const std::string path = base + file;
            std::FILE* handle = std::fopen(path.c_str(), "r");
            if (!handle) {
                continue;
            }
            unsigned long value = 0;
            const int scanned = std::fscanf(handle, "%lu", &value);
            std::fclose(handle);
            if (scanned == 1 && value != 0) {
                capacity = static_cast<size_t>(value);
                break;
            }
        }
        if (capacity == 0) {
            return fallback_worker_limit;
        }
        cores.emplace_back(capacity, cpu);
    }

    std::sort(cores.begin(), cores.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.first > rhs.first;
    });
    const size_t limit = std::min<size_t>(4, cores.size());
    size_t fast_cores = 1;
    while (fast_cores < limit && cores[fast_cores].first == cores.front().first) {
        ++fast_cores;
    }
    if (fast_cores == 1 && cores.size() > 1) {
        while (fast_cores < limit && cores[fast_cores].first == cores[1].first) {
            ++fast_cores;
        }
    }

    // Keep one fast core available for the emulation/render threads.
    return std::max<size_t>(fast_cores - 1, 1);
}
#endif

size_t GetTotalPipelineWorkers() {
#ifdef __ANDROID__
    const size_t max_core_threads = GetAndroidPipelineWorkerLimit();
    const int configured = AndroidSettings::values.pipeline_worker_count.GetValue();
    const int clamped = std::clamp(configured, 2, 8);
    const size_t desired = static_cast<size_t>(clamped);
    if (desired == 0) {
        return 1ULL;
    }
    return std::min(max_core_threads, desired);
#else
    const size_t max_core_threads =
        std::max<size_t>(static_cast<size_t>(std::thread::hardware_concurrency()), 2ULL) - 1ULL;
    return max_core_threads;
#endif
}

size_t GetBootPipelineWorkers() {
#ifdef __ANDROID__
    // The boot pool compiles the whole cache before the first frame; every worker holds a
    // full compile working set, so cap the spike inside the memory budget instead of using
    // every core on a phone that has none to spare.
    return std::min<size_t>(GetAndroidPipelineWorkerLimit(),
                            Common::MemoryBudget::BootPipelineWorkerCount());
#else
    return std::max<size_t>(static_cast<size_t>(std::thread::hardware_concurrency()), 2ULL);
#endif
}

} // Anonymous namespace

size_t ComputePipelineCacheKey::Hash() const noexcept {
    const u64 hash = Common::CityHash64(reinterpret_cast<const char*>(this), sizeof *this);
    return static_cast<size_t>(hash);
}

bool ComputePipelineCacheKey::operator==(const ComputePipelineCacheKey& rhs) const noexcept {
    return std::memcmp(&rhs, this, sizeof *this) == 0;
}

size_t GraphicsPipelineCacheKey::Hash() const noexcept {
    const u64 hash = Common::CityHash64(reinterpret_cast<const char*>(this), Size());
    return static_cast<size_t>(hash);
}

bool GraphicsPipelineCacheKey::operator==(const GraphicsPipelineCacheKey& rhs) const noexcept {
    return std::memcmp(&rhs, this, Size()) == 0;
}

PipelineCache::PipelineCache(Tegra::MaxwellDeviceMemoryManager& device_memory_,
                             const Device& device_, Scheduler& scheduler_,
                             DescriptorPool& descriptor_pool_,
                             GuestDescriptorQueue& guest_descriptor_queue_,
                             RenderPassCache& render_pass_cache_, BufferCache& buffer_cache_,
                             TextureCache& texture_cache_, VideoCore::ShaderNotify& shader_notify_)
    : VideoCommon::ShaderCache{device_memory_}, device{device_}, scheduler{scheduler_},
      descriptor_pool{descriptor_pool_}, guest_descriptor_queue{guest_descriptor_queue_},
      render_pass_cache{render_pass_cache_}, buffer_cache{buffer_cache_},
      texture_cache{texture_cache_}, shader_notify{shader_notify_},
      use_asynchronous_shaders{Settings::values.use_asynchronous_shaders.GetValue()},
      use_vulkan_pipeline_cache{Settings::values.use_vulkan_driver_pipeline_cache.GetValue()},
      workers(device.HasBrokenParallelShaderCompiling() ? 1ULL : GetBootPipelineWorkers(),
              "VkPipelineBuilder"),
      serialization_thread(1, "VkPipelineSerialization") {
    runtime_statistics = std::make_unique<PipelineStatistics>(device);
    play_workers = device.HasBrokenParallelShaderCompiling() ? 1ULL : GetTotalPipelineWorkers();
    const auto& float_control{device.FloatControlProperties()};
    const VkDriverId driver_id{device.GetDriverID()};
    const VkShaderStageFlags subgroup_stages{device.GetSubgroupSupportedStages()};
    const auto subgroup_stage_bit{[subgroup_stages](VkShaderStageFlags flag, Shader::Stage stage) {
        return (subgroup_stages & flag) != 0 ? (1u << static_cast<u32>(stage)) : 0u;
    }};
    const u32 supported_subgroup_stages{
        subgroup_stage_bit(VK_SHADER_STAGE_VERTEX_BIT, Shader::Stage::VertexA) |
        subgroup_stage_bit(VK_SHADER_STAGE_VERTEX_BIT, Shader::Stage::VertexB) |
        subgroup_stage_bit(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
                           Shader::Stage::TessellationControl) |
        subgroup_stage_bit(VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
                           Shader::Stage::TessellationEval) |
        subgroup_stage_bit(VK_SHADER_STAGE_GEOMETRY_BIT, Shader::Stage::Geometry) |
        subgroup_stage_bit(VK_SHADER_STAGE_FRAGMENT_BIT, Shader::Stage::Fragment) |
        subgroup_stage_bit(VK_SHADER_STAGE_COMPUTE_BIT, Shader::Stage::Compute)};
    profile = Shader::Profile{
        .supported_spirv = device.SupportedSpirvVersion(),
        .unified_descriptor_binding = true,
        .support_descriptor_aliasing = device.IsDescriptorAliasingSupported(),
        .support_int8 = device.IsInt8Supported(),
        .support_uniform_and_storage_buffer_8bit =
            device.IsUniformAndStorageBuffer8BitAccessSupported(),
        .support_int16 = device.IsShaderInt16Supported(),
        .support_uniform_and_storage_buffer_16bit =
            device.IsUniformAndStorageBuffer16BitAccessSupported(),
        .support_int64 = device.IsShaderInt64Supported(),
        .support_vertex_instance_id = false,
        .support_float_controls = device.IsKhrShaderFloatControlsSupported(),
        .support_separate_denorm_behavior =
            float_control.denormBehaviorIndependence == VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL,
        .support_separate_rounding_mode =
            float_control.roundingModeIndependence == VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL,
        .support_fp16_denorm_preserve = float_control.shaderDenormPreserveFloat16 != VK_FALSE,
        .support_fp32_denorm_preserve = float_control.shaderDenormPreserveFloat32 != VK_FALSE,
        .support_fp16_denorm_flush = float_control.shaderDenormFlushToZeroFloat16 != VK_FALSE,
        .support_fp32_denorm_flush = float_control.shaderDenormFlushToZeroFloat32 != VK_FALSE,
        .support_fp16_signed_zero_nan_preserve =
            float_control.shaderSignedZeroInfNanPreserveFloat16 != VK_FALSE,
        .support_fp32_signed_zero_nan_preserve =
            float_control.shaderSignedZeroInfNanPreserveFloat32 != VK_FALSE,
        .support_fp64_signed_zero_nan_preserve =
            float_control.shaderSignedZeroInfNanPreserveFloat64 != VK_FALSE,
        .support_explicit_workgroup_layout = device.IsKhrWorkgroupMemoryExplicitLayoutSupported(),
        .support_vote = device.IsSubgroupFeatureSupported(VK_SUBGROUP_FEATURE_VOTE_BIT),
        .supported_subgroup_stages = supported_subgroup_stages,
        .support_viewport_index_layer_non_geometry =
            device.IsExtShaderViewportIndexLayerSupported(),
        .support_viewport_mask = device.IsNvViewportArray2Supported(),
        .support_typeless_image_loads = device.IsFormatlessImageLoadSupported(),
        .support_demote_to_helper_invocation =
            device.IsExtShaderDemoteToHelperInvocationSupported(),
        .support_int64_atomics = device.IsExtShaderAtomicInt64Supported(),
        .support_derivative_control = true,
        .support_geometry_shader_passthrough = device.IsNvGeometryShaderPassthroughSupported(),
        .support_native_ndc = device.IsExtDepthClipControlSupported(),
        .support_scaled_attributes = !device.MustEmulateScaledFormats(),
        .support_multi_viewport = device.SupportsMultiViewport(),
        .support_geometry_streams = device.AreTransformFeedbackGeometryStreamsSupported() &&
                                    !Settings::values.renderer_no_geometry_streams.GetValue(),
        .support_sampled_image_array_nonuniform_indexing =
            device.IsSampledImageArrayNonUniformIndexingSupported(),
        .mali_fast_math =
            device.IsMali() && Settings::values.renderer_mali_fast_math.GetValue(),
        .gate_nonuniform_capabilities =
            Settings::values.renderer_nonuniform_gating.GetValue(),

        // Shadow compare on ARM Mali r44 is broken twice over (documented: MaliBridge issue #72,
        // driver v1.r44p1-01eac0): hardware depth-compare sampling misbehaves, and raw reads of a
        // compare-op sampler (undefined behaviour in Vulkan) return 0.0 - fully shadowed - so lit
        // surfaces render black while emissive content still glows (NieR's black machines).
        // On known-bad Mali drivers force the in-shader manual compare (bypass + flip) by default;
        // the settings below remain the override for healthy drivers. The pair is also what makes
        // pipeline_helper.h bind the compare-disable sampler for raw depth reads.
        .shadow_compare_bypass = [&] {
            if (device.NeedsManualShadowCompare()) {
                return true;
            }
            return Settings::values.shadow_compare_bypass.GetValue();
        }(),
        .shadow_compare_manual_flip = [&] {
            if (device.NeedsManualShadowCompare()) {
                return true;
            }
            return Settings::values.shadow_compare_manual_flip.GetValue();
        }(),

        // TEMPORARY Mali driver workaround (black models): MTK's ARM Mali r44 evaluates
        // derivatives incorrectly for implicit-LOD samples inside divergent fragment branches,
        // so those samples return black. Force explicit LOD 0 on every Mali driver while this
        // is being verified (see docs/DriverBugs.md when the workaround lands for real).
        // Opt-in (force_implicit_lod_explicit): forcing LOD 0 on every Mali driver killed
        // derivative-based mip selection game-wide and made textures look blurry. Only enable it
        // for a driver that actually returns black on implicit-LOD samples in divergent flow.
        .force_implicit_lod_explicit =
            Settings::values.force_implicit_lod_explicit.GetValue(),
        // Opt-in: ARM Mali r44 fails texel-buffer type punning (see profile.h); R32ui texel
        // buffers sidestep it entirely.
        .force_uint_texel_buffers = Settings::values.renderer_uint_texel_buffers.GetValue(),

        .warp_size_potentially_larger_than_guest = device.IsWarpSizePotentiallyBiggerThanGuest(),

        .lower_left_origin_mode = false,
        .need_declared_frag_colors = false,

        .need_gather_subpixel_offset = driver_id == VK_DRIVER_ID_AMD_PROPRIETARY ||
                                       driver_id == VK_DRIVER_ID_AMD_OPEN_SOURCE ||
                                       driver_id == VK_DRIVER_ID_MESA_RADV ||
                                       driver_id == VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS ||
                                       driver_id == VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA,

        .has_broken_spirv_clamp = driver_id == VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS,
        .has_broken_spirv_position_input = driver_id == false,
        .has_broken_unsigned_image_offsets = false,
        .has_broken_signed_operations = false,
        .has_broken_fp16_float_controls = driver_id == VK_DRIVER_ID_NVIDIA_PROPRIETARY,
        // Stays false on Vulkan. Only OpenGL enables this, and it rewrites every float compare
        // into 5-7 SPIR-V instructions instead of one, so it is a semantics workaround with a real
        // per-shader cost - not something to switch on without an observed driver bug.
        .ignore_nan_fp_comparisons = false,
        .has_broken_spirv_subgroup_mask_vector_extract_dynamic = false,
        .has_broken_robust =
            device.IsNvidia() && device.GetNvidiaArch() <= NvidiaArchitecture::Arch_Pascal,
        .min_ssbo_alignment = device.GetStorageBufferAlignment(),
        .max_user_clip_distances = device.GetMaxUserClipDistances(),
        // Set below, after dynamic_features: compaction must stay inactive when draws use the
        // dynamic vertex input path (vkCmdSetVertexInput always issues guest locations).
        .max_vertex_input_attributes = 0u
    };
    profile.relax_fp32_precision = Settings::values.renderer_relaxed_precision.GetValue();
    profile.collect_debug_info = Settings::values.renderer_debug.GetValue();
    LOG_INFO(Render_Vulkan, "Shadow compare: bypass={} manual_flip={} (effective profile)",
             profile.shadow_compare_bypass, profile.shadow_compare_manual_flip);

    const std::string_view model_name{device.GetModelName()};
    // The salt must change whenever the serialized reflection layout changes, otherwise a cache
    // written by a different build is accepted and its fields are reinterpreted as the new layout.
    // The relaxed precision switch changes the emitted SPIR-V itself, so it belongs in the salt
    // too: without it, shaders cached before the switch was flipped keep coming back from disk.
    // The multiplier is the relaxation revision; bump it whenever the selection rules change.
    constexpr u64 relaxed_precision_revision = 2;
    // Compaction gating changed (now off on the dynamic vertex input path): bump so devices with
    // VK_EXT_vertex_input_dynamic_state do not reuse SPIR-V cached by builds that compacted there.
    constexpr u64 vertex_compaction_revision = 2;
    // Bump whenever the implicit-LOD workaround rules change (see force_implicit_lod_explicit).
    constexpr u64 implicit_lod_revision = 1;
    shader_cache_salt = Common::CityHash64(model_name.data(), model_name.size()) ^
                        (static_cast<u64>(device.GetDriverVersion()) << 32) ^
                        static_cast<u64>(device.ApiVersion()) ^
                        (static_cast<u64>(sizeof(Shader::Info)) << 16) ^
                        ((static_cast<u64>(profile.relax_fp32_precision) *
                          relaxed_precision_revision)
                         << 56) ^
                        (vertex_compaction_revision << 48) ^
                        // force_implicit_lod_explicit changes the emitted SPIR-V (implicit-LOD
                        // samples become explicit LOD 0); keep cached shaders from other builds
                        // or with the switch flipped from being reused.
                        ((static_cast<u64>(profile.force_implicit_lod_explicit) *
                          implicit_lod_revision)
                         << 40) ^
                        // RendererDebug toggles that change the emitted SPIR-V: geometry-stream
                        // passthrough and vertex-compaction on/off. Folded into one term so each
                        // new debug toggle only needs a bit position here.
                        ((static_cast<u64>(profile.support_geometry_streams ? 0U : 1U) << 0) ^
                         (static_cast<u64>(Settings::values.renderer_no_vertex_compaction.GetValue())
                          << 1) ^
                         (static_cast<u64>(profile.force_uint_texel_buffers) << 2) ^
                         // Shadow-compare handling changes the emitted SPIR-V (manual dref
                         // compare vs hardware compare-op samplers); keep stale cached shaders
                         // from being paired with compare-disabled sampler bindings.
                         // Effective values: NeedsManualShadowCompare() forces them on bad drivers.
                         (static_cast<u64>(profile.shadow_compare_bypass) << 3) ^
                         (static_cast<u64>(profile.shadow_compare_manual_flip) << 4) ^
                         // Mali fast-math and non-uniform gating change the emitted SPIR-V
                         // (float-control execution modes, NoContraction decorations and
                         // descriptor-indexing capabilities); keep stale cached shaders out.
                         (static_cast<u64>(profile.mali_fast_math) << 5) ^
                         (static_cast<u64>(profile.gate_nonuniform_capabilities) << 6))
                            << 32 ^
                        static_cast<u64>(Shader::Serialize::InfoSerializationVersion);
    // Settings read directly by the recompiler and baked into SPIR-V (rescale immediates, vendor
    // workaround pass, bloom fix, loop safety checks): a cache written at 1x must not load at 2x.
    const auto& res_info{Settings::values.resolution_info};
    const std::array<u32, 7> codegen_inputs{
        static_cast<u32>(res_info.active),
        res_info.up_scale,
        res_info.down_shift,
        static_cast<u32>(Settings::values.rescale_hack.GetValue()),
        static_cast<u32>(Settings::values.no_well.GetValue()),
        static_cast<u32>(Settings::values.fix_bloom_effects.GetValue()),
        static_cast<u32>(Settings::values.disable_shader_loop_safety_checks.GetValue()),
    };
    shader_cache_salt ^= Common::CityHash64(reinterpret_cast<const char*>(codegen_inputs.data()),
                                            sizeof(codegen_inputs));

    host_info = Shader::HostTranslateInfo{
        .min_ssbo_alignment = device.GetStorageBufferAlignment(),
        .max_per_stage_descriptor_sampled_images = device.GetMaxPerStageDescriptorSampledImages(),
        .max_per_stage_resources = device.GetMaxPerStageResources(),
        .max_descriptor_set_samplers = device.GetMaxDescriptorSetSamplers(),
        .max_descriptor_set_uniform_buffers = device.GetMaxDescriptorSetUniformBuffers(),
        .max_descriptor_set_uniform_buffers_dynamic = device.GetMaxDescriptorSetUniformBuffersDynamic(),
        .max_descriptor_set_storage_buffers = device.GetMaxDescriptorSetStorageBuffers(),
        .max_descriptor_set_storage_buffers_dynamic = device.GetMaxDescriptorSetStorageBuffersDynamic(),
        .max_descriptor_set_sampled_images = device.GetMaxDescriptorSetSampledImages(),
        .max_descriptor_set_storage_images = device.GetMaxDescriptorSetStorageImages(),
        .max_descriptor_set_input_attachements = device.GetMaxDescriptorSetInputAttachments(),
        .support_float64 = device.IsFloat64Supported(),
        .support_float16 = device.IsFloat16Supported(),
        .support_int64 = device.IsShaderInt64Supported(),
        .needs_demote_reorder = driver_id == VK_DRIVER_ID_AMD_PROPRIETARY ||
                                driver_id == VK_DRIVER_ID_AMD_OPEN_SOURCE ||
                                driver_id == VK_DRIVER_ID_SAMSUNG_PROPRIETARY,
        .support_snorm_render_buffer = true,
        .support_viewport_index_layer = device.IsExtShaderViewportIndexLayerSupported(),
        .support_geometry_shader_passthrough = device.IsNvGeometryShaderPassthroughSupported(),
        .support_conditional_barrier = device.SupportsConditionalBarriers(),
    };
    host_info.ApplyDescriptorLimitPolicy();

    if (device.GetMaxVertexInputAttributes() < Maxwell::NumVertexAttributes) {
        LOG_WARNING(Render_Vulkan,
                    "maxVertexInputAttributes is too low: {} < {}; compacting vertex input "
                    "locations to fit",
                    device.GetMaxVertexInputAttributes(), Maxwell::NumVertexAttributes);
    }
    if (device.GetMaxVertexInputBindings() < Maxwell::NumVertexArrays) {
        LOG_WARNING(Render_Vulkan, "maxVertexInputBindings is too low: {} < {}",
                    device.GetMaxVertexInputBindings(), Maxwell::NumVertexArrays);
    }

    LOG_INFO(Render_Vulkan, "DynamicState setting value: {}", u32(Settings::values.dyna_state.GetValue()));

    dynamic_features = {};
    dynamic_features.driver_id = device.GetDriverID();
    dynamic_features.driver_version = device.GetDriverVersion();

    // User granularity enforced in vulkan_device.cpp switch statement:
    //   Level 0: Core Dynamic States only
    //   Level 1: Core + EDS1
    //   Level 2: Core + EDS1 + EDS2 (accumulative)
    //   Level 3: Core + EDS1 + EDS2 + EDS3 (accumulative)
    // Here we only verify if extensions were successfully loaded by the device

    dynamic_features.has_extended_dynamic_state =
        device.IsExtExtendedDynamicStateSupported();

    dynamic_features.has_extended_dynamic_state_2 =
        device.IsExtExtendedDynamicState2Supported();
    dynamic_features.has_extended_dynamic_state_2_logic_op =
        device.IsExtExtendedDynamicState2ExtrasSupported();
    dynamic_features.has_extended_dynamic_state_2_patch_control_points = false;

    dynamic_features.has_extended_dynamic_state_3_blend =
        device.IsExtExtendedDynamicState3BlendingSupported();
    dynamic_features.has_extended_dynamic_state_3_enables =
        device.IsExtExtendedDynamicState3EnablesSupported();
    dynamic_features.has_color_write_enable =
        device.IsExtColorWriteEnableSupported();
    dynamic_features.has_dynamic_state3_depth_clamp_enable =
        dynamic_features.has_extended_dynamic_state_3_enables &&
        device.SupportsDynamicState3DepthClampEnable();
    dynamic_features.has_dynamic_state3_logic_op_enable =
        dynamic_features.has_extended_dynamic_state_3_enables &&
        device.SupportsDynamicState3LogicOpEnable();
    dynamic_features.has_dynamic_state3_line_stipple_enable =
        dynamic_features.has_extended_dynamic_state_3_enables &&
        device.SupportsDynamicState3LineStippleEnable();

    // VIDS: Independent toggle (not affected by dyna_state levels)
    dynamic_features.has_dynamic_vertex_input =
        device.IsExtVertexInputDynamicStateSupported() &&
        Settings::values.vertex_input_dynamic_state.GetValue();

    // Vertex input compaction (attribute_compaction.h): only active on the static vertex input
    // path. The SPIR-V backend compacts locations to fit the host limit, but the dynamic path
    // (vkCmdSetVertexInput, vk_graphics_pipeline.cpp) always records guest locations, so
    // compacting there would make shaders read the wrong attributes (black geometry on drivers
    // that both expose the extension and report maxVertexInputAttributes < 32).
    profile.max_vertex_input_attributes =
        dynamic_features.has_dynamic_vertex_input
            ? 0u
            : (Settings::values.renderer_no_vertex_compaction.GetValue()
                   ? 0u
                   : device.GetMaxVertexInputAttributes());

    dynamic_features.has_provoking_vertex = device.IsExtProvokingVertexSupported();
    dynamic_features.has_provoking_vertex_first_mode =
        device.SupportsProvokingVertexFirstMode();
    dynamic_features.has_provoking_vertex_last_mode =
        device.SupportsProvokingVertexLastMode();
    dynamic_features.has_provoking_vertex_tf_preserve =
        device.SupportsTransformFeedbackProvokingVertexPreservation();

    LOG_INFO(Render_Vulkan, "[GPL] library={} fast_link={} cache_control={} enabled={}",
             device.SupportsGraphicsPipelineLibrary(),
             device.SupportsGraphicsPipelineLibraryFastLinking(),
             device.IsExtPipelineCreationCacheControlSupported(),
             Settings::values.use_graphics_pipeline_library.GetValue());
    LOG_INFO(Render_Vulkan, "[ShaderWorkers] boot={} play={}",
             device.HasBrokenParallelShaderCompiling() ? 1ULL : GetBootPipelineWorkers(),
             play_workers);
}

PipelineCache::~PipelineCache() {
    // Drain queued vulkan.bin appends and checkpoints before the final serialize touches the
    // same files.
    serialization_thread.WaitForRequests();
    runtime_statistics->ReportCache();
    if (!use_vulkan_pipeline_cache && !force_gpu_recompile) {
        return;
    }
    if (!vulkan_pipeline_cache_filename.empty()) {
        SerializeVulkanPipelineCache(vulkan_pipeline_cache_filename, vulkan_pipeline_cache,
                                     CACHE_VERSION);
    }
    if (!force_gpu_recompile && !global_vulkan_pipeline_cache_filename.empty()) {
        SerializeVulkanPipelineCache(global_vulkan_pipeline_cache_filename, vulkan_pipeline_cache,
                                     CACHE_VERSION, MAX_GLOBAL_PIPELINE_CACHE_SIZE);
    }
}

GraphicsPipeline* PipelineCache::CurrentGraphicsPipeline(bool is_indexed) {
    current_draw_indexed = is_indexed;

    if (!RefreshStages(graphics_key.unique_hashes)) {
        current_pipeline = nullptr;
        return nullptr;
    }

    InitializeMaxwellBypass();
    ArmMaxwellBypassEngine();

    // Steady-state draw: the guest has not written a register that reaches the pipeline key since
    // the key was derived, so the derived key and the pipeline it resolved to still apply. This is
    // what removes the per-draw re-derivation from a frame that mostly repeats itself.
    if (maxwell_bypass_available && pipeline_state_epoch_valid && current_pipeline != nullptr &&
        Settings::values.renderer_maxwell_bypass.GetValue() &&
        pipeline_epoch_engine == maxwell3d &&
        pipeline_state_epoch == maxwell3d->pipeline_state_epoch &&
        // The vertex input registers are excluded from the watched mask because they are replayed
        // as dynamic commands, but Refresh folds their attribute types into the key, so a pending
        // VertexInput write still needs the derivation.
        !maxwell3d->dirty.flags[Dirty::VertexInput] &&
        pipeline_engine_state == static_cast<u32>(maxwell3d->engine_state)) {
        if (GraphicsPipeline* const built{BuiltPipeline(current_pipeline)}; built != nullptr) {
            runtime_statistics->RecordCacheHit();
            return built;
        }
    }

    graphics_key.state.Refresh(*maxwell3d, dynamic_features);

    if (current_pipeline) {
        GraphicsPipeline* const next{current_pipeline->Next(graphics_key)};
        if (next) {
            current_pipeline = next;
            pipeline_state_epoch = maxwell3d->pipeline_state_epoch;
            pipeline_engine_state = static_cast<u32>(maxwell3d->engine_state);
            pipeline_epoch_engine = maxwell3d;
            pipeline_state_epoch_valid = true;
            runtime_statistics->RecordCacheHit();
            return BuiltPipeline(current_pipeline);
        }
    }
    return CurrentGraphicsPipelineSlowPath();
}

void PipelineCache::InitializeMaxwellBypass() {
    if (maxwell_bypass_initialized) {
        return;
    }
    maxwell_bypass_initialized = true;

    // Skipping the derivation is only sound when every piece of state that reaches the key is
    // covered by a watched dirty flag. EDS1 + EDS2 + dynamic vertex input cover the untracked
    // dynamic_state/vertex-attribute blocks; the non-EDS3 fallback paths (Blending, LogicOp,
    // LogicOpEnable, DepthClampEnable, LineStippleEnable) all use watched dirty flags, so EDS3
    // is not required (important for ARM Mali drivers that lack EDS3).
    maxwell_bypass_available =
        dynamic_features.has_extended_dynamic_state &&
        dynamic_features.has_extended_dynamic_state_2 &&
        dynamic_features.has_dynamic_vertex_input;
    if (!maxwell_bypass_available) {
        LOG_INFO(Render_Vulkan, "[Bypass] Maxwell pipeline bypass unavailable on this device");
        return;
    }
    LOG_INFO(Render_Vulkan, "[Bypass] Maxwell pipeline bypass available");
}

void PipelineCache::ArmMaxwellBypassEngine() {
    if (!maxwell_bypass_available || maxwell3d == nullptr || armed_engine == maxwell3d) {
        return;
    }
    armed_engine = maxwell3d;

    auto& watch = maxwell3d->pipeline_state_watch;
    watch.set();
    // Registers with no dirty state land on flag 0; they can never change the key.
    watch[0] = false;
    // Per-draw bindings that FixedPipelineState never reads. Leaving them watched would bump the
    // epoch on almost every draw and the steady-state path would never run.
    watch[VideoCommon::Dirty::IndexBuffer] = false;
    watch[VideoCommon::Dirty::Descriptors] = false;
    // With dynamic vertex input the attribute and binding registers are streamed as commands and
    // never reach the key. A pending write to them is checked directly in the fast path instead.
    watch[VideoCommon::Dirty::VertexBuffers] = false;
    watch[Dirty::VertexInput] = false;
    for (int index = Dirty::VertexAttribute0; index <= Dirty::VertexAttribute31; ++index) {
        watch[index] = false;
    }
    for (int index = Dirty::VertexBinding0; index <= Dirty::VertexBinding31; ++index) {
        watch[index] = false;
    }
}

ComputePipeline* PipelineCache::CurrentComputePipeline() {

    const ShaderInfo* const shader{ComputeShader()};
    if (!shader) {
        return nullptr;
    }
    const auto& qmd{kepler_compute->launch_description};
    const ComputePipelineCacheKey key{
        .unique_hash = shader->unique_hash,
        .shared_memory_size = qmd.shared_alloc,
        .workgroup_size{qmd.block_dim_x, qmd.block_dim_y, qmd.block_dim_z},
    };
    const auto [pair, is_new]{compute_cache.try_emplace(key)};
    auto& pipeline{pair->second};
    if (!is_new) {
        runtime_statistics->RecordCacheHit();
        return pipeline.get();
    }
    runtime_statistics->RecordCacheMiss();
    pipeline = CreateComputePipeline(key, shader);
    return pipeline.get();
}

void PipelineCache::LoadDiskResources(u64 title_id, std::stop_token stop_loading,
                                      const VideoCore::DiskResourceLoadCallback& callback) {
    if (title_id == 0) {
        return;
    }
    const auto warmup_start{std::chrono::steady_clock::now()};
    workers.SetActiveThreads(device.HasBrokenParallelShaderCompiling() ? 1ULL
                                                                       : GetBootPipelineWorkers());
    const auto shader_dir{Common::FS::GetSuyuPath(Common::FS::SuyuPath::ShaderDir)};
    const auto base_dir{shader_dir / fmt::format("{:016x}", title_id)};
    if (!Common::FS::CreateDir(shader_dir) || !Common::FS::CreateDir(base_dir)) {
        LOG_ERROR(Common_Filesystem, "Failed to create pipeline cache directories");
        return;
    }
    pipeline_cache_filename = base_dir / "vulkan.bin";

    const auto recompile_marker{base_dir / "force_gpu_recompile.once"};
    force_gpu_recompile = Common::FS::Exists(recompile_marker);
    // Per-game "Build all shaders before launch" toggle: the queue is always drained below
    // (WaitForRequests) and in-game compilation of any shaders missed by the warmup is
    // synchronous, so the game starts with nothing left to build in the background.
    precompile_all = Common::FS::Exists(base_dir / "precompile_all.once");
    const auto rebuilt_pipeline_cache_filename{base_dir / "vulkan_pipelines_rebuild.bin"};
    const auto title_pipeline_cache_filename{base_dir / "vulkan_pipelines.bin"};
    // The rebuilt guest shader cache is written here first and only replaces vulkan.bin once the
    // whole pass has succeeded. A rebuild is not just a driver-pipeline refresh: the saved guest
    // code is translated to SPIR-V again, and that new SPIR-V has to survive the next boot or the
    // old payload would be loaded and the rebuild would have been a one-boot placebo.
    const auto rebuilt_guest_cache_filename{base_dir / "vulkan.bin.rebuild"};
    if (force_gpu_recompile) {
        // Never append to a partial file left by an interrupted rebuild.
        Common::FS::RemoveFile(rebuilt_guest_cache_filename);
        LOG_INFO(Render_Vulkan,
                 "[ShaderWarmup] Rebuilding cached GPU pipelines for title {:016x}", title_id);
    }

    if (use_vulkan_pipeline_cache || force_gpu_recompile) {
        vulkan_pipeline_cache_filename =
            force_gpu_recompile ? rebuilt_pipeline_cache_filename : title_pipeline_cache_filename;

        // The driver pipeline cache is device-wide, not title-wide. Use a cache shared by every
        // title on this exact device/driver as the base, so a pipeline compiled while playing one
        // game is reused by the next game without recompiling. The salt keeps blobs from different
        // drivers (for example a switched custom GPU driver) in separate files, because Vulkan
        // only permits reusing pipeline cache data on the device/driver that produced it.
        // Device/driver only: shader_cache_salt also hashes settings, and every toggle of those
        // would orphan the shared file.
        const std::string_view model_name{device.GetModelName()};
        const u64 driver_cache_salt{Common::CityHash64(model_name.data(), model_name.size()) ^
                                    (static_cast<u64>(device.GetDriverVersion()) << 32) ^
                                    static_cast<u64>(device.ApiVersion())};
        global_vulkan_pipeline_cache_filename =
            shader_dir / fmt::format("vulkan_pipelines_global_{:016x}.bin", driver_cache_salt);
        if (force_gpu_recompile) {
            // Rebuild this title's driver pipelines from its saved guest SPIR-V, bypassing both
            // driver caches for this pass. Keep the shared cache intact for all other titles.
            // Keep the active cache intact until the rebuild finishes successfully. An
            // interrupted warmup can then be retried without throwing away the previous cache.
            Common::FS::RemoveFile(vulkan_pipeline_cache_filename);
            vulkan_pipeline_cache =
                LoadVulkanPipelineCache(vulkan_pipeline_cache_filename, CACHE_VERSION);
        } else {
            vulkan_pipeline_cache =
                LoadVulkanPipelineCache(global_vulkan_pipeline_cache_filename, CACHE_VERSION);

            // Merge this title's cache into the device-wide cache. Merging is cheap compared to
            // the shader compilation the entries save, and keeps one warm cache for the device.
            const vk::PipelineCache title_pipeline_cache{
                LoadVulkanPipelineCache(vulkan_pipeline_cache_filename, CACHE_VERSION)};
            if (title_pipeline_cache) {
                try {
                    vulkan_pipeline_cache.MergeFrom(title_pipeline_cache);
                } catch (const vk::Exception& e) {
                    // The device-wide cache alone is still valid; only the title's extras are lost.
                    LOG_ERROR(Render_Vulkan, "Failed to merge title pipeline cache: {}", e.what());
                }
            }
        }
    }

    struct {
        std::mutex mutex;
        size_t total{};
        size_t built{};
        size_t from_disk{};
        size_t compiled{};
        size_t failed{};
        bool has_loaded{};
        // Set when writing the rebuilt guest shader cache fails. The pass must not replace the
        // active cache with a partial file in that case.
        bool rebuild_write_failed{};
        // A cache file is append-only, so an entry may be present more than once (for example if
        // a build was interrupted between the SPIR-V and driver cache write, or after a cache
        // version bump). Building the same pipeline twice at boot is pure wasted driver time.
        ankerl::unordered_dense::set<ComputePipelineCacheKey> seen_compute;
        ankerl::unordered_dense::set<GraphicsPipelineCacheKey> seen_graphics;
        std::unique_ptr<PipelineStatistics> statistics;
    } state;

    if (device.IsKhrPipelineExecutablePropertiesEnabled()) {
        state.statistics = std::make_unique<PipelineStatistics>(device);
    }
    const auto load_compute{[&](std::ifstream& file, FileEnvironment env) {
        ComputePipelineCacheKey key;
        file.read(reinterpret_cast<char*>(&key), sizeof(key));
        std::vector<u8> payload{ReadCachedPayload(file)};

        if (!state.seen_compute.insert(key).second) {
            return;
        }

        workers.QueueWork([this, key, env_ = std::move(env), payload = std::move(payload),
                           &state, &callback, &rebuilt_guest_cache_filename]() mutable {
            std::unique_ptr<ComputePipeline> pipeline;
            bool from_disk{false};
            std::vector<u8> rebuilt_payload;
            // A requested rebuild must translate the saved Maxwell guest shader again. Reusing
            // this payload would only recreate the driver pipeline from cached SPIR-V.
            if (!force_gpu_recompile && !payload.empty()) {
                try {
                    pipeline =
                        CreateComputePipelineFromCache(key, payload, state.statistics.get(), false);
                    from_disk = pipeline != nullptr;
                } catch (const std::exception& e) {
                    // Never let a bad cache entry escape a worker thread: fall back to compiling.
                    LOG_ERROR(Render_Vulkan, "Discarding cached compute pipeline: {}", e.what());
                    pipeline.reset();
                }
            }
            if (!pipeline) {
                ShaderPools pools;
                pipeline = CreateComputePipeline(pools, key, env_, state.statistics.get(), false,
                                                 force_gpu_recompile ? &rebuilt_payload : nullptr);
            }
            std::scoped_lock lock{state.mutex};
            const bool built_ok{pipeline != nullptr};
            if (built_ok) {
                compute_cache.emplace(key, std::move(pipeline));
            }
            if (from_disk) {
                ++state.from_disk;
            } else if (built_ok) {
                ++state.compiled;
            } else {
                ++state.failed;
            }
            if (force_gpu_recompile && !state.rebuild_write_failed) {
                // Keep the freshly translated SPIR-V. If translation failed, write the old
                // payload back so the entry is not silently dropped from the cache.
                const std::span<const u8> rebuilt{
                    rebuilt_payload.empty() ? std::span<const u8>{payload}
                                            : std::span<const u8>{rebuilt_payload}};
                if (!rebuilt.empty()) {
                    SerializePipeline(key, std::array<const FileEnvironment*, 1>{&env_},
                                      rebuilt_guest_cache_filename, CACHE_VERSION, rebuilt);
                    if (!Common::FS::Exists(rebuilt_guest_cache_filename)) {
                        state.rebuild_write_failed = true;
                    }
                }
            }
            ++state.built;
            if (state.has_loaded) {
                callback(VideoCore::LoadCallbackStage::Build, state.built, state.total);
            }
        });
        ++state.total;
    }};
    const auto load_graphics{[&](std::ifstream& file, std::vector<FileEnvironment> envs) {
        GraphicsPipelineCacheKey key;
        file.read(reinterpret_cast<char*>(&key), sizeof(key));
        std::vector<u8> payload{ReadCachedPayload(file)};

        if ((key.state.extended_dynamic_state != 0) !=
                dynamic_features.has_extended_dynamic_state ||
            (key.state.extended_dynamic_state_2 != 0) !=
                dynamic_features.has_extended_dynamic_state_2 ||
            (key.state.extended_dynamic_state_2_logic_op != 0) !=
                dynamic_features.has_extended_dynamic_state_2_logic_op ||
            (key.state.extended_dynamic_state_3_blend != 0) !=
                dynamic_features.has_extended_dynamic_state_3_blend ||
            (key.state.extended_dynamic_state_3_enables != 0) !=
                dynamic_features.has_extended_dynamic_state_3_enables ||
            (key.state.color_write_enable_dynamic != 0) !=
                dynamic_features.has_color_write_enable ||
            (key.state.dynamic_vertex_input != 0) !=
                dynamic_features.has_dynamic_vertex_input) {
            return;
        }

        const bool key_requests_provoking_last = key.state.provoking_vertex_last != 0;
        if (key_requests_provoking_last && !dynamic_features.has_provoking_vertex_last_mode) {
            return;
        }

        const bool key_uses_transform_feedback = key.state.xfb_enabled != 0;
        if (key_uses_transform_feedback && key_requests_provoking_last &&
            !dynamic_features.has_provoking_vertex_tf_preserve) {
            return;
        }

        if (!state.seen_graphics.insert(key).second) {
            return;
        }

        workers.QueueWork([this, key, envs_ = std::move(envs), payload = std::move(payload),
                           &state, &callback, &rebuilt_guest_cache_filename]() mutable {
            std::unique_ptr<GraphicsPipeline> pipeline;
            bool from_disk{false};
            std::vector<u8> rebuilt_payload;
            // Bypass cached SPIR-V during an explicit rebuild so both shader translation and
            // the Vulkan driver pipeline compilation run again from the saved guest code.
            if (!force_gpu_recompile && !payload.empty()) {
                try {
                    pipeline = CreateGraphicsPipelineFromCache(key, payload,
                                                               state.statistics.get(), false);
                    from_disk = pipeline != nullptr;
                } catch (const std::exception& e) {
                    LOG_ERROR(Render_Vulkan, "Discarding cached graphics pipeline: {}", e.what());
                    pipeline.reset();
                }
            }
            if (!pipeline) {
                ShaderPools pools;
                boost::container::static_vector<Shader::Environment*, 5> env_ptrs;
                for (auto& env : envs_) {
                    env_ptrs.push_back(&env);
                }
                pipeline = CreateGraphicsPipeline(pools, key, MakeSpan(env_ptrs),
                                                 state.statistics.get(), false,
                                                 force_gpu_recompile ? &rebuilt_payload : nullptr);
            }

            std::scoped_lock lock{state.mutex};
            const bool built_ok{pipeline != nullptr};
            if (built_ok) {
                graphics_cache.emplace(key, std::move(pipeline));
            }
            if (from_disk) {
                ++state.from_disk;
            } else if (built_ok) {
                ++state.compiled;
            } else {
                ++state.failed;
            }
            if (force_gpu_recompile && !state.rebuild_write_failed) {
                // Persist the new SPIR-V, or the previous payload when translation failed, so a
                // rebuild does not quietly delete entries the game can still use.
                const std::span<const u8> rebuilt{
                    rebuilt_payload.empty() ? std::span<const u8>{payload}
                                            : std::span<const u8>{rebuilt_payload}};
                if (!rebuilt.empty()) {
                    boost::container::static_vector<const FileEnvironment*,
                                                    Maxwell::MaxShaderProgram>
                        env_ptrs;
                    for (auto& env : envs_) {
                        env_ptrs.push_back(&env);
                    }
                    SerializePipeline(key, env_ptrs, rebuilt_guest_cache_filename, CACHE_VERSION,
                                      rebuilt);
                    if (!Common::FS::Exists(rebuilt_guest_cache_filename)) {
                        state.rebuild_write_failed = true;
                    }
                }
            }
            ++state.built;
            if (state.has_loaded) {
                callback(VideoCore::LoadCallbackStage::Build, state.built, state.total);
            }
        });
        ++state.total;
    }};
    VideoCommon::LoadPipelines(stop_loading, pipeline_cache_filename, CACHE_VERSION, load_compute,
                               load_graphics);

    LOG_INFO(Render_Vulkan, "Total Pipeline Count: {}", state.total);

    std::unique_lock lock{state.mutex};
    callback(VideoCore::LoadCallbackStage::Build, 0, state.total);
    state.has_loaded = true;
    lock.unlock();

    workers.WaitForRequests(stop_loading);
    workers.SetActiveThreads(play_workers);

    // Every pipeline above was created inside the worker threads, which calls
    // vkCreateGraphicsPipelines/vkCreateComputePipelines. That is the GPU warmup: by the time the
    // first frame is drawn the driver has already compiled the cached pipelines into device code.
    const auto warmup_ms{std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - warmup_start)
                             .count()};
    LOG_INFO(Render_Vulkan,
             "[ShaderWarmup] {} pipelines ready in {} ms: {} from disk, {} compiled, {} failed",
             state.built, warmup_ms, state.from_disk, state.compiled, state.failed);
    if (state.built == 0) {
        LOG_INFO(Render_Vulkan, "[ShaderWarmup] Cold start: no cached pipelines for this title");
    }

    if (use_vulkan_pipeline_cache || force_gpu_recompile) {
        SerializeVulkanPipelineCache(vulkan_pipeline_cache_filename, vulkan_pipeline_cache,
                                     CACHE_VERSION);
        if (!force_gpu_recompile) {
            SerializeVulkanPipelineCache(global_vulkan_pipeline_cache_filename, vulkan_pipeline_cache,
                                         CACHE_VERSION, MAX_GLOBAL_PIPELINE_CACHE_SIZE);
        } else {
            // The guest shader cache is the source of truth for the next boot. Commit the
            // retranslated SPIR-V before clearing the request; otherwise the next boot would load
            // the previous payload and the rebuild would only have affected one session.
            // Failed entries keep their previous payload in the rebuilt file, so they do not block
            // the commit; otherwise one always-failing pipeline would force a rebuild every boot.
            bool rebuild_committed{state.built == state.total && !state.rebuild_write_failed &&
                                   !stop_loading.stop_requested()};
            if (state.failed != 0) {
                LOG_WARNING(Render_Vulkan,
                            "[ShaderWarmup] {} of {} pipelines failed to rebuild; kept their "
                            "previous cache entries",
                            state.failed, state.total);
            }
            if (rebuild_committed && state.total != 0) {
                if (!Common::FS::Exists(rebuilt_guest_cache_filename)) {
                    LOG_ERROR(Common_Filesystem,
                              "Rebuilt GPU shader cache was not written; keeping the request");
                    rebuild_committed = false;
                } else {
                    std::error_code ec;
                    std::filesystem::rename(rebuilt_guest_cache_filename, pipeline_cache_filename,
                                            ec);
                    if (ec) {
                        std::filesystem::remove(pipeline_cache_filename, ec);
                        ec.clear();
                        std::filesystem::rename(rebuilt_guest_cache_filename,
                                                pipeline_cache_filename, ec);
                    }
                    if (ec) {
                        LOG_ERROR(Common_Filesystem,
                                  "Failed to activate rebuilt GPU shader cache: {}", ec.message());
                        rebuild_committed = false;
                    }
                }
            }
            if (rebuild_committed) {
                std::error_code ec;
                std::filesystem::rename(rebuilt_pipeline_cache_filename,
                                        title_pipeline_cache_filename, ec);
                if (ec) {
                    std::filesystem::remove(title_pipeline_cache_filename, ec);
                    ec.clear();
                    std::filesystem::rename(rebuilt_pipeline_cache_filename,
                                            title_pipeline_cache_filename, ec);
                }
                if (ec) {
                    LOG_ERROR(Common_Filesystem, "Failed to activate rebuilt GPU pipeline cache: {}",
                              ec.message());
                } else if (!Common::FS::RemoveFile(recompile_marker)) {
                    LOG_ERROR(Common_Filesystem, "Rebuilt GPU cache, but failed to clear its request");
                } else {
                    force_gpu_recompile = false;
                    vulkan_pipeline_cache_filename = title_pipeline_cache_filename;
                    // This pass created an empty driver cache and filled it with this title's
                    // rebuilt pipelines only. Writing it back as the device-wide cache would drop
                    // every other title's entries, so leave the global file untouched; the next
                    // normal boot merges this title's cache into it.
                    global_vulkan_pipeline_cache_filename.clear();
                    if (state.total == 0) {
                        LOG_INFO(Render_Vulkan,
                                 "[ShaderWarmup] No cached guest shaders to rebuild for this title");
                    } else {
                        LOG_INFO(Render_Vulkan,
                                 "[ShaderWarmup] GPU pipeline rebuild completed: {} compiled, {} "
                                 "failed",
                                 state.compiled, state.failed);
                    }
                }
            }
        }
    }

    if (state.statistics) {
        state.statistics->Report();
    }
}

GraphicsPipeline* PipelineCache::CurrentGraphicsPipelineSlowPath() {
    const auto [pair, is_new]{graphics_cache.try_emplace(graphics_key)};
    auto& pipeline{pair->second};
    if (is_new) {
        runtime_statistics->RecordCacheMiss();
        pipeline = CreateGraphicsPipeline();
    } else {
        runtime_statistics->RecordCacheHit();
    }
    if (!pipeline) {
        return nullptr;
    }
    if (current_pipeline) {
        current_pipeline->AddTransition(pipeline.get());
    }
    current_pipeline = pipeline.get();
    pipeline_state_epoch = maxwell3d->pipeline_state_epoch;
    pipeline_engine_state = static_cast<u32>(maxwell3d->engine_state);
    pipeline_epoch_engine = maxwell3d;
    pipeline_state_epoch_valid = true;
    return BuiltPipeline(current_pipeline);
}

GraphicsPipeline* PipelineCache::BuiltPipeline(GraphicsPipeline* pipeline) const noexcept {
    if (pipeline->IsBuilt()) {
        return pipeline;
    }
    if (!use_asynchronous_shaders || precompile_all) {
        return pipeline;
    }
    // If games are using a small index count, we can assume these are full screen quads.
    // Usually these shaders are only used once for building textures so we can assume they
    // can't be built async
    const auto& draw_state = maxwell3d->draw_manager.draw_state;
    // Only the count of the current draw kind is fresh; the other is stale from older draws.
    const u32 draw_count{current_draw_indexed ? draw_state.index_buffer.count
                                              : draw_state.vertex_buffer.count};
    if (draw_count <= 6) {
        return pipeline;
    }
    runtime_statistics->RecordDroppedDraw();
    return nullptr;
}

std::unique_ptr<GraphicsPipeline> PipelineCache::CreateGraphicsPipeline(
    ShaderPools& pools, const GraphicsPipelineCacheKey& key,
    std::span<Shader::Environment* const> envs, PipelineStatistics* statistics,
    bool build_in_parallel, std::vector<u8>* out_cache_payload) try {
    if (out_cache_payload) {
        out_cache_payload->clear();
    }
    auto hash = key.Hash();
    LOG_DEBUG(Render_Vulkan, "0x{:016x}", hash);
    size_t env_index{0};
    std::array<Shader::IR::Program, Maxwell::MaxShaderProgram> programs;
    const bool uses_vertex_a{key.unique_hashes[0] != 0};
    const bool uses_vertex_b{key.unique_hashes[1] != 0};

    // Layer passthrough generation for devices without VK_EXT_shader_viewport_index_layer
    Shader::IR::Program* layer_source_program{};

    for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
        const bool is_emulated_stage = layer_source_program != nullptr &&
                                       index == static_cast<u32>(Maxwell::ShaderType::Geometry);
        if (key.unique_hashes[index] == 0 && is_emulated_stage) {
            auto topology = MaxwellToOutputTopology(key.state.topology);
            programs[index] = GenerateGeometryPassthrough(pools.inst, pools.block, host_info,
                                                          *layer_source_program, topology);
            continue;
        }
        if (key.unique_hashes[index] == 0) {
            continue;
        }
        Shader::Environment& env{*envs[env_index]};
        ++env_index;

        const u32 cfg_offset{static_cast<u32>(env.StartAddress() + sizeof(Shader::ProgramHeader))};
        Shader::Maxwell::Flow::CFG cfg(env, pools.flow_block, cfg_offset, index == 0);
        if (!uses_vertex_a || index != 1) {
            // Normal path
            programs[index] = TranslateProgram(pools.inst, pools.block, env, cfg, host_info);
        } else {
            // VertexB path when VertexA is present.
            auto& program_va{programs[0]};
            auto program_vb{TranslateProgram(pools.inst, pools.block, env, cfg, host_info)};
            programs[index] = MergeDualVertexPrograms(program_va, program_vb, env);
        }

        if (Settings::values.dump_guest_shaders) {
            env.Dump(hash, key.unique_hashes[index]);
        }

        if (programs[index].info.requires_layer_emulation) {
            layer_source_program = &programs[index];
        }
    }
    std::array<const Shader::Info*, Maxwell::MaxShaderStage> infos{};
    std::array<vk::ShaderModule, Maxwell::MaxShaderStage> modules;
    std::array<std::vector<u32>, Maxwell::MaxShaderStage> stage_codes;

    const Shader::IR::Program* previous_stage{};
    Shader::Backend::Bindings binding;
    bool elided_geometry{false};
    for (size_t index = uses_vertex_a && uses_vertex_b ? 1 : 0; index < Maxwell::MaxShaderProgram;
         ++index) {
        const bool is_emulated_stage = layer_source_program != nullptr &&
                                       index == static_cast<u32>(Maxwell::ShaderType::Geometry);
        if (key.unique_hashes[index] == 0 && !is_emulated_stage) {
            continue;
        }
        UNIMPLEMENTED_IF(index == 0);

        // Elide passthrough geometry shaders on drivers without SPIR-V passthrough support:
        // a passthrough geometry stage forwards its inputs unchanged, so dropping it entirely
        // is semantically identical and avoids Mali's shader compiler crashing on the lowered
        // fallback module. The layer-emulation geometry stage (is_emulated_stage) must never
        // be elided because it synthesizes real work.
        const bool elide_geometry = index == static_cast<u32>(Maxwell::ShaderType::Geometry) &&
                                    programs[index].is_geometry_passthrough && !is_emulated_stage &&
                                    !profile.support_geometry_shader_passthrough;
        if (elide_geometry) {
            LOG_INFO(Render_Vulkan,
                     "Eliding passthrough geometry shader (driver lacks geometry passthrough)");
            elided_geometry = true;
            continue;
        }

        Shader::IR::Program& program{programs[index]};
        const size_t stage_index{index - 1};
        infos[stage_index] = &program.info;

        const auto runtime_info{MakeRuntimeInfo(programs, key, program, previous_stage, device)};
        ConvertLegacyToGeneric(program, runtime_info);
        std::vector<u32>& code{stage_codes[stage_index]};
        const auto spv_t0{std::chrono::steady_clock::now()};
        code = EmitSPIRV(profile, runtime_info, program, binding);
        const auto spv_t1{std::chrono::steady_clock::now()};
        spv_bytes.fetch_add(code.size() * sizeof(u32), std::memory_order_relaxed);
        spv_emit_us.fetch_add(
            static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(spv_t1 - spv_t0)
                                 .count()),
            std::memory_order_relaxed);
        spv_modules.fetch_add(1, std::memory_order_relaxed);
        device.SaveShader(code);
        modules[stage_index] = BuildShader(device, code);

        // Text log + .spv dump. Text log is gated by gpu_log_level != Off; .spv dump
        // is independent and gated only by gpu_log_shader_dumps.
        const bool should_log = GPU::Logging::IsActive();
        const bool should_dump = Settings::values.gpu_log_shader_dumps.GetValue();
        if (should_log || should_dump) {
            static constexpr std::array stage_names{"vertex", "tess_control", "tess_eval", "geometry", "fragment"};
            const std::string shader_name = fmt::format("shader_{:016x}_{}", key.unique_hashes[index], stage_names[stage_index]);
            if (should_log) {
                const std::string shader_info = fmt::format("SPIR-V size: {} bytes, hash: {:016x}",
                    code.size() * sizeof(u32), key.unique_hashes[index]);
                GPU::Logging::GPULogger::GetInstance().LogShaderCompilation(shader_name, shader_info);
            }
            if (should_dump) {
                GPU::Logging::DumpSpirvShader(key.unique_hashes[index],
                                              std::span<const u32>(code.data(), code.size()));
            }
        }

        if (device.HasDebuggingToolAttached()) {
            const std::string name{fmt::format("Shader {:016x}", key.unique_hashes[index])};
            modules[stage_index].SetObjectNameEXT(name.c_str());
        }
        if (should_log && index == static_cast<u32>(Maxwell::ShaderType::Pixel)) {
            // Debug (GPU logging only): varyings consistency between the real previous stage and
            // the fragment loads. Missing stores read as (0,0,0,1) -> black shaded geometry.
            const auto generics_bits = [](const Shader::VaryingState& v) {
                u32 bits = 0;
                for (size_t g = 0; g < Shader::IR::NUM_GENERICS; ++g) {
                    if (v.Generic(g, 0) || v.Generic(g, 1) || v.Generic(g, 2) || v.Generic(g, 3)) {
                        bits |= 1u << g;
                    }
                }
                return bits;
            };
            const Shader::VaryingState& stores{previous_stage ? previous_stage->info.stores
                                                              : runtime_info.previous_stage_stores};
            const bool prev_is_passthrough =
                previous_stage != nullptr && previous_stage->is_geometry_passthrough;
            for (size_t g = 0; g < Shader::IR::NUM_GENERICS; ++g) {
                for (u32 c = 0; c < 4; ++c) {
                    // Component-wise: a previous stage may store only .x of a generic while the
                    // fragment loads .y/.z/.w, which the old single-component check missed.
                    if (program.info.loads.Generic(g, c) && !stores.Generic(g, c)) {
                        LOG_WARNING(Render_Vulkan,
                                    "VARYING-GAP-COMP elided={} prev_is_passthrough={} frag loads "
                                    "generic{}.{} not stored by previous stage",
                                    elided_geometry, prev_is_passthrough, g, c);
                    }
                }
            }
            LOG_WARNING(Render_Vulkan,
                        "FRAGLINK elided={} frag_loads={:08x} prev_stores={:08x} "
                        "prev_passthrough={:08x}",
                        elided_geometry, generics_bits(program.info.loads), generics_bits(stores),
                        previous_stage ? generics_bits(previous_stage->info.passthrough) : 0u);
        }
        previous_stage = &program;
    }
    if (out_cache_payload) {
        std::vector<CachedStage> stages;
        stages.reserve(Maxwell::MaxShaderStage);
        for (size_t stage = 0; stage < Maxwell::MaxShaderStage; ++stage) {
            if (stage == static_cast<size_t>(Maxwell::ShaderType::Geometry) - 1 &&
                elided_geometry) {
                // Keep an entry for the elided stage so from-cache deserialization still
                // considers the payload complete.
                stages.push_back(CachedStage{
                    .stage_index = static_cast<u32>(stage),
                    .spirv = {kElidedGeometryStageMarker.begin(), kElidedGeometryStageMarker.end()},
                    .info = {},
                });
                continue;
            }
            if (!infos[stage] || stage_codes[stage].empty()) {
                continue;
            }
            stages.push_back(CachedStage{
                .stage_index = static_cast<u32>(stage),
                .spirv = std::move(stage_codes[stage]),
                .info = *infos[stage],
            });
        }
        *out_cache_payload = SerializeCachedStages(stages, shader_cache_salt);
    }
    Common::ThreadWorker* const thread_worker{build_in_parallel ? &workers : nullptr};
    return std::make_unique<GraphicsPipeline>(
        scheduler, buffer_cache, texture_cache, vulkan_pipeline_cache, &shader_notify, device,
        descriptor_pool, guest_descriptor_queue, thread_worker, statistics, render_pass_cache, key,
        std::move(modules), infos);

} catch (const Shader::Exception& exception) {
    auto hash = key.Hash();
    size_t env_index{0};
    for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
        if (key.unique_hashes[index] == 0) {
            continue;
        }
        Shader::Environment& env{*envs[env_index]};
        ++env_index;

        const u32 cfg_offset{static_cast<u32>(env.StartAddress() + sizeof(Shader::ProgramHeader))};
        Shader::Maxwell::Flow::CFG cfg(env, pools.flow_block, cfg_offset, index == 0);
        env.Dump(hash, key.unique_hashes[index]);
    }
    LOG_ERROR(Render_Vulkan, "{}", exception.what());
    return nullptr;
} catch (const vk::Exception& exception) {
    LOG_ERROR(Render_Vulkan, "Graphics pipeline creation failed: {}", exception.what());
    return nullptr;
}

std::unique_ptr<GraphicsPipeline> PipelineCache::CreateGraphicsPipelineFromCache(
    const GraphicsPipelineCacheKey& key, std::span<const u8> payload,
    PipelineStatistics* statistics, bool build_in_parallel) {
    std::array<std::optional<CachedStage>, MAX_CACHED_STAGES> cached;
    if (!DeserializeCachedStages(payload, shader_cache_salt, cached)) {
        return nullptr;
    }
    // A cached entry must cover every stage that the pipeline key requires.
    for (size_t index = 1; index < Maxwell::MaxShaderProgram; ++index) {
        if (key.unique_hashes[index] != 0 && !cached[index - 1]) {
            return nullptr;
        }
    }

    std::array<vk::ShaderModule, Maxwell::MaxShaderStage> modules;
    std::array<Shader::Info, Maxwell::MaxShaderStage> stage_infos;
    std::array<const Shader::Info*, Maxwell::MaxShaderStage> infos{};
    for (size_t stage = 0; stage < Maxwell::MaxShaderStage; ++stage) {
        if (!cached[stage]) {
            continue;
        }
        if (IsElidedGeometryStageMarker(cached[stage]->spirv)) {
            continue;
        }
        modules[stage] = BuildShader(device, cached[stage]->spirv);
        device.SaveShader(cached[stage]->spirv);
        stage_infos[stage] = cached[stage]->info;
        infos[stage] = &stage_infos[stage];
    }

    Common::ThreadWorker* const thread_worker{build_in_parallel ? &workers : nullptr};
    return std::make_unique<GraphicsPipeline>(
        scheduler, buffer_cache, texture_cache, vulkan_pipeline_cache, &shader_notify, device,
        descriptor_pool, guest_descriptor_queue, thread_worker, statistics, render_pass_cache, key,
        std::move(modules), infos);
}

std::unique_ptr<GraphicsPipeline> PipelineCache::CreateGraphicsPipeline() {
    runtime_statistics->RecordBuild();
    GraphicsEnvironments environments;
    GetGraphicsEnvironments(environments, graphics_key.unique_hashes);

    main_pools.ReleaseContents();
    std::vector<u8> cache_payload;
    auto pipeline{CreateGraphicsPipeline(main_pools, graphics_key, environments.Span(), nullptr,
                                         true, &cache_payload)};
    cache_dirty.fetch_add(1, std::memory_order_relaxed);
    RequestCheckpoint();
    if (!pipeline || pipeline_cache_filename.empty()) {
        return pipeline;
    }
    serialization_thread.QueueWork([this, key = graphics_key,
                                    envs = std::move(environments.envs),
                                    cache_payload = std::move(cache_payload)]() mutable {
        boost::container::static_vector<const GenericEnvironment*, Maxwell::MaxShaderProgram>
            env_ptrs;
        for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
            if (key.unique_hashes[index] != 0) {
                env_ptrs.push_back(&envs[index]);
            }
        }
        SerializePipeline(key, env_ptrs, pipeline_cache_filename, CACHE_VERSION, cache_payload);
    });
    return pipeline;
}

std::unique_ptr<ComputePipeline> PipelineCache::CreateComputePipeline(
    const ComputePipelineCacheKey& key, const ShaderInfo* shader) {
    runtime_statistics->RecordBuild();
    const GPUVAddr program_base{kepler_compute->regs.code_loc.Address()};
    const auto& qmd{kepler_compute->launch_description};
    ComputeEnvironment env{*kepler_compute, *gpu_memory, program_base, qmd.program_start};
    env.SetCachedSize(shader->size_bytes);

    main_pools.ReleaseContents();
    std::vector<u8> cache_payload;
    // Build inline: Configure waits on the build right away, so queueing it to the low-priority
    // (and possibly busy) worker pool only adds latency.
    auto pipeline{CreateComputePipeline(main_pools, key, env, nullptr, false, &cache_payload)};
    cache_dirty.fetch_add(1, std::memory_order_relaxed);
    RequestCheckpoint();
    if (!pipeline || pipeline_cache_filename.empty()) {
        return pipeline;
    }
    serialization_thread.QueueWork([this, key, env_ = std::move(env),
                                    cache_payload = std::move(cache_payload)]() mutable {
        SerializePipeline(key, std::array<const GenericEnvironment*, 1>{&env_},
                          pipeline_cache_filename, CACHE_VERSION, cache_payload);
    });
    return pipeline;
}

std::unique_ptr<ComputePipeline> PipelineCache::CreateComputePipeline(
    ShaderPools& pools, const ComputePipelineCacheKey& key, Shader::Environment& env,
    PipelineStatistics* statistics, bool build_in_parallel,
    std::vector<u8>* out_cache_payload) try {
    if (out_cache_payload) {
        out_cache_payload->clear();
    }
    auto hash = key.Hash();
    if (device.HasBrokenCompute()) {
        LOG_ERROR(Render_Vulkan, "Skipping 0x{:016x}", hash);
        return nullptr;
    }

    LOG_DEBUG(Render_Vulkan, "0x{:016x}", hash);

    Shader::Maxwell::Flow::CFG cfg{env, pools.flow_block, env.StartAddress()};

    // Dump it before error.
    if (Settings::values.dump_guest_shaders) {
        env.Dump(hash, key.unique_hash);
    }

    auto program{TranslateProgram(pools.inst, pools.block, env, cfg, host_info)};
    const VkDriverIdKHR driver_id = device.GetDriverID();
    const bool needs_shared_mem_clamp =
        driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY || device.IsMali();
    const u32 max_shared_memory = device.GetMaxComputeSharedMemorySize();
    if (needs_shared_mem_clamp && program.shared_memory_size > max_shared_memory) {
        LOG_WARNING(Render_Vulkan,
                    "Compute shader 0x{:016x} requests {}KB shared memory but device max is {}KB - clamping",
                    key.unique_hash,
                    program.shared_memory_size / 1024,
                    max_shared_memory / 1024);
        program.shared_memory_size = max_shared_memory;
    }
    const auto spv_t0{std::chrono::steady_clock::now()};
    std::vector<u32> code{EmitSPIRV(profile, program)};
    const auto spv_t1{std::chrono::steady_clock::now()};
    spv_bytes.fetch_add(code.size() * sizeof(u32), std::memory_order_relaxed);
    spv_emit_us.fetch_add(
        static_cast<u64>(
            std::chrono::duration_cast<std::chrono::microseconds>(spv_t1 - spv_t0).count()),
        std::memory_order_relaxed);
    spv_modules.fetch_add(1, std::memory_order_relaxed);
    device.SaveShader(code);
    vk::ShaderModule spv_module{BuildShader(device, code)};

    if (out_cache_payload) {
        const std::array<CachedStage, 1> stages{CachedStage{
            .stage_index = 0,
            .spirv = code,
            .info = program.info,
        }};
        *out_cache_payload = SerializeCachedStages(stages, shader_cache_salt);
    }

    // Text log + .spv dump. Same split as the graphics path.
    const bool should_log = GPU::Logging::IsActive();
    const bool should_dump = Settings::values.gpu_log_shader_dumps.GetValue();
    if (should_log || should_dump) {
        const std::string shader_name = fmt::format("shader_{:016x}_compute", key.unique_hash);
        if (should_log) {
            const std::string shader_info = fmt::format("SPIR-V size: {} bytes, hash: {:016x}",
                code.size() * sizeof(u32), key.unique_hash);
            GPU::Logging::GPULogger::GetInstance().LogShaderCompilation(shader_name, shader_info);
        }
        if (should_dump) {
            GPU::Logging::DumpSpirvShader(key.unique_hash,
                                          std::span<const u32>(code.data(), code.size()));
        }
    }

    if (device.HasDebuggingToolAttached()) {
        const auto name{fmt::format("Shader {:016x}", key.unique_hash)};
        spv_module.SetObjectNameEXT(name.c_str());
    }
    Common::ThreadWorker* const thread_worker{build_in_parallel ? &workers : nullptr};
    return std::make_unique<ComputePipeline>(device, scheduler, vulkan_pipeline_cache, descriptor_pool,
                                             guest_descriptor_queue, thread_worker, statistics,
                                             &shader_notify, program.info, std::move(spv_module),
                                             key.unique_hash);

} catch (const Shader::Exception& exception) {
    LOG_ERROR(Render_Vulkan, "{}", exception.what());
    return nullptr;
}

std::unique_ptr<ComputePipeline> PipelineCache::CreateComputePipelineFromCache(
    const ComputePipelineCacheKey& key, std::span<const u8> payload,
    PipelineStatistics* statistics, bool build_in_parallel) {
    std::array<std::optional<CachedStage>, MAX_CACHED_STAGES> cached;
    if (!DeserializeCachedStages(payload, shader_cache_salt, cached) || !cached[0]) {
        return nullptr;
    }
    vk::ShaderModule spv_module{BuildShader(device, cached[0]->spirv)};
    device.SaveShader(cached[0]->spirv);
    Common::ThreadWorker* const thread_worker{build_in_parallel ? &workers : nullptr};
    return std::make_unique<ComputePipeline>(
        device, scheduler, vulkan_pipeline_cache, descriptor_pool, guest_descriptor_queue,
        thread_worker, statistics, &shader_notify, cached[0]->info, std::move(spv_module),
        key.unique_hash);
}

void PipelineCache::SerializeVulkanPipelineCache(const std::filesystem::path& filename,
                                                 const vk::PipelineCache& pipeline_cache,
                                                 u32 cache_version, size_t max_size) try {
    size_t cache_size = 0;
    std::vector<char> cache_data;
    if (pipeline_cache) {
        pipeline_cache.Read(&cache_size, nullptr);
        cache_data.resize(cache_size);
        pipeline_cache.Read(&cache_size, cache_data.data());
    }
    if (cache_size > max_size) {
        LOG_WARNING(Render_Vulkan,
                    "Skipping Vulkan driver pipeline cache {}: {} bytes exceeds the {} byte limit",
                    Common::FS::PathToUTF8String(filename), cache_size, max_size);
        return;
    }

    const std::filesystem::path tmp{filename.string() + ".tmp"};
    {
        std::ofstream file(tmp, std::ios::binary);
        file.exceptions(std::ifstream::failbit);
        if (!file.is_open()) {
            LOG_ERROR(Common_Filesystem, "Failed to open Vulkan driver pipeline cache file {}",
                      Common::FS::PathToUTF8String(tmp));
            return;
        }
        file.write(VULKAN_CACHE_MAGIC_NUMBER.data(), VULKAN_CACHE_MAGIC_NUMBER.size())
            .write(reinterpret_cast<const char*>(&cache_version), sizeof(cache_version))
            .write(cache_data.data(), cache_size);
    }

    std::error_code ec;
    std::filesystem::rename(tmp, filename, ec);
    if (ec) {
        std::filesystem::remove(filename, ec);
        ec.clear();
        std::filesystem::rename(tmp, filename, ec);
        if (ec) {
            LOG_ERROR(Common_Filesystem, "Failed to commit Vulkan driver pipeline cache {}: {}",
                      Common::FS::PathToUTF8String(filename), ec.message());
            std::filesystem::remove(tmp, ec);
            return;
        }
    }

    LOG_INFO(Render_Vulkan, "Vulkan driver pipelines cached at: {} ({} bytes)",
             Common::FS::PathToUTF8String(filename), cache_size);

} catch (const std::ios_base::failure& e) {
    LOG_ERROR(Common_Filesystem, "{}", e.what());
    std::error_code ec;
    std::filesystem::remove(filename.string() + ".tmp", ec);
}

void PipelineCache::RequestCheckpoint() {
    if ((!use_vulkan_pipeline_cache && !force_gpu_recompile) ||
        !Settings::values.vulkan_pipeline_cache_checkpoint.GetValue()) {
        return;
    }
    if (cache_dirty.load(std::memory_order_relaxed) < CHECKPOINT_PIPELINE_THRESHOLD) {
        return;
    }
    if (checkpoint_pending.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    serialization_thread.QueueWork([this] {
        CheckpointVulkanPipelineCache();
        checkpoint_pending.store(false, std::memory_order_release);
    });
}

void PipelineCache::CheckpointVulkanPipelineCache() {
    if (vulkan_pipeline_cache_filename.empty() || !vulkan_pipeline_cache) {
        cache_dirty.store(0, std::memory_order_relaxed);
        return;
    }
    size_t cache_size = 0;
    vulkan_pipeline_cache.Read(&cache_size, nullptr);
    if (cache_size == 0 || cache_size == checkpoint_size) {
        cache_dirty.store(0, std::memory_order_relaxed);
        return;
    }
    SerializeVulkanPipelineCache(vulkan_pipeline_cache_filename, vulkan_pipeline_cache,
                                 CACHE_VERSION);
    if (!force_gpu_recompile && !global_vulkan_pipeline_cache_filename.empty()) {
        SerializeVulkanPipelineCache(global_vulkan_pipeline_cache_filename, vulkan_pipeline_cache,
                                     CACHE_VERSION, MAX_GLOBAL_PIPELINE_CACHE_SIZE);
    }
    checkpoint_size = cache_size;
    cache_dirty.store(0, std::memory_order_relaxed);
    LOG_INFO(Render_Vulkan,
             "[PipelineCache] checkpoint {} bytes | spv modules={} bytes={} emit_us={}",
             cache_size, spv_modules.load(std::memory_order_relaxed),
             spv_bytes.load(std::memory_order_relaxed),
             spv_emit_us.load(std::memory_order_relaxed));
}

vk::PipelineCache PipelineCache::LoadVulkanPipelineCache(const std::filesystem::path& filename,
                                                         u32 expected_cache_version) {
    const auto create_pipeline_cache = [this](size_t data_size, const void* data) {
        VkPipelineCacheCreateInfo pipeline_cache_ci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .initialDataSize = data_size,
            .pInitialData = data};
        return device.GetLogical().CreatePipelineCache(pipeline_cache_ci);
    };
    try {
        std::ifstream file(filename, std::ios::binary | std::ios::ate);
        if (!file.is_open()) {
            return create_pipeline_cache(0, nullptr);
        }
        file.exceptions(std::ifstream::failbit);
        const auto end{file.tellg()};
        file.seekg(0, std::ios::beg);

        std::array<char, 8> magic_number;
        u32 cache_version;
        file.read(magic_number.data(), magic_number.size())
            .read(reinterpret_cast<char*>(&cache_version), sizeof(cache_version));
        if (magic_number != VULKAN_CACHE_MAGIC_NUMBER || cache_version != expected_cache_version) {
            file.close();
            if (Common::FS::RemoveFile(filename)) {
                if (magic_number != VULKAN_CACHE_MAGIC_NUMBER) {
                    LOG_ERROR(Common_Filesystem, "Invalid Vulkan driver pipeline cache file");
                }
                if (cache_version != expected_cache_version) {
                    LOG_INFO(Common_Filesystem, "Deleting old Vulkan driver pipeline cache");
                }
            } else {
                LOG_ERROR(Common_Filesystem,
                          "Invalid Vulkan pipeline cache file and failed to delete it in \"{}\"",
                          Common::FS::PathToUTF8String(filename));
            }
            return create_pipeline_cache(0, nullptr);
        }

        static constexpr size_t header_size = magic_number.size() + sizeof(cache_version);
        const size_t cache_size = static_cast<size_t>(end) - header_size;
        std::vector<char> cache_data(cache_size);
        file.read(cache_data.data(), cache_size);

        LOG_INFO(Render_Vulkan, "Loaded Vulkan driver pipeline cache: {}",
                 Common::FS::PathToUTF8String(filename));

        return create_pipeline_cache(cache_size, cache_data.data());

    } catch (const std::ios_base::failure& e) {
        LOG_ERROR(Common_Filesystem, "{}", e.what());
        if (!Common::FS::RemoveFile(filename)) {
            LOG_ERROR(Common_Filesystem, "Failed to delete Vulkan driver pipeline cache file {}",
                      Common::FS::PathToUTF8String(filename));
        }

        return create_pipeline_cache(0, nullptr);
    }
}

} // namespace Vulkan
