// SPDX-FileCopyrightText: Copyright 2026 suyu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <memory>
#include <span>
#include <thread>
#include <type_traits>
#include <utility>
#include <queue>
#include <vector>

#include "common/alignment.h"
#include "common/common_types.h"
#include "common/polyfill_thread.h"
#include "common/settings.h"
#include "video_core/renderer_vulkan/vk_master_semaphore.h"
#include "video_core/renderer_vulkan/vk_tileflow_stats.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace VideoCommon {
template <typename Trait>
class QueryCacheBase;
}

namespace Vulkan {

class CommandPool;
class Device;
class Framebuffer;
class GraphicsPipeline;
class StateTracker;

struct QueryCacheParams;

/// One guest draw in the form the draw-burst fast path stores it: the bare vkCmdDraw(Indexed)
/// arguments. A burst groups consecutive draws that resolved to the identical command-stream
/// state (pipeline, descriptor sets, dynamic state — identical because they were steady-state
/// draws, see RasterizerVulkan::PrepareDraw), so only these parameters differ between them.
struct BurstDrawParams {
    bool indexed;
    u32 num_vertices;
    u32 num_instances;
    u32 first_index;
    u32 base_vertex;
    u32 base_instance;
};

/// The scheduler abstracts command buffer and fence management with an interface that's able to do
/// OpenGL-like operations on Vulkan command buffers.
class Scheduler {
public:
    explicit Scheduler(const Device& device, StateTracker& state_tracker);
    ~Scheduler();

    /// Sends the current execution context to the GPU.
    u64 Flush(VkSemaphore signal_semaphore = {}, VkSemaphore wait_semaphore = {});

    /// Sends the current execution context to the GPU and waits for it to complete.
    void Finish(VkSemaphore signal_semaphore = {}, VkSemaphore wait_semaphore = {});

    /// Waits for the worker thread to finish executing everything. After this function returns it's
    /// safe to touch worker resources.
    void WaitWorker();

    /// Serial of the last chunk handed to the worker. Lets another thread wait for recorded work
    /// to be executed without dispatching the render thread's in-progress chunk (what WaitWorker
    /// does, and it is not safe to call from anywhere but the render thread).
    [[nodiscard]] u64 IssuedSerial() const noexcept {
        return issued_serial.load(std::memory_order_acquire);
    }

    /// Blocks until the worker has executed every chunk queued up to \p serial. Safe to call from
    /// any thread; returns immediately when the serial has already been reached.
    void WaitSerial(u64 serial);

    /// True while the worker still has chunks it has not executed yet. Callers that only feed the
    /// worker to create overlap can skip dispatching: it already has work queued.
    [[nodiscard]] bool HasPendingWork() const noexcept {
        return issued_serial.load(std::memory_order_acquire) >
               executed_serial.load(std::memory_order_acquire);
    }

    /// Sends currently recorded work to the worker thread.
    void DispatchWork();

    /// Requests to begin a renderpass. general_layout selects the variant whose attachment
    /// references use GENERAL, required by draws that sample the target they write to.
    /// feedback_layout selects the feedback-loop-optimal variant instead; it takes precedence
    /// and falls back to GENERAL when the framebuffer has no such variant.
    void RequestRenderpass(const Framebuffer* framebuffer, bool general_layout = false,
                           bool feedback_layout = false);

    /// Requests to begin the variant of the framebuffer's render pass whose attachments are
    /// defined at pass begin instead of loaded. Returns false when no such pass was begun, in which
    /// case the caller has to clear explicitly as usual. \p forced_variant (e.g. the result of
    /// Framebuffer::RenderPassClearAspect) selects a partial-clear variant; VK_NULL_HANDLE keeps
    /// the legacy all-clear variant.
    bool RequestRenderpassClear(const Framebuffer* framebuffer,
                                std::span<const VkClearValue> clear_values,
                                VkRenderPass forced_variant = VK_NULL_HANDLE);

    /// Bumped every time a render pass begins or ends, or the command stream's bound state is
    /// dropped. A renderer that caches command-stream state (bound pipeline, descriptor sets) uses
    /// it to notice that the binding it remembers is no longer the one in effect.
    [[nodiscard]] u64 RenderPassSerial() const noexcept {
        return render_pass_serial;
    }

    /// Requests the current execution context to be able to execute operations only allowed outside
    /// of a renderpass. \\p reason records why the pass had to be closed, for the tile-flow
    /// counters (vk_tileflow_stats.h); pass a classified TileFlowBreak from sites you know.
    void RequestOutsideRenderPassOperationContext(
        TileFlowBreak reason = TileFlowBreak::Other);

    /// Diagnostic counters for the tile-flow work. Collection is unconditional; behaviour never
    /// depends on these values.
    TileFlowStats stats;

    /// Returns true when a render pass is currently active in the scheduler state.
    bool IsRenderPassActive() const {
        return state.renderpass != VK_NULL_HANDLE;
    }

    /// Records that the current render pass emits transform-feedback writes. The end-of-pass
    /// XFB -> vertex-input/transfer barrier is only recorded when this was set, so passes that
    /// never ran transform feedback skip it.
    void NotifyTransformFeedback() noexcept {
        pass_used_transform_feedback = true;
    }

    /// Update the pipeline to the current execution context.
    bool UpdateGraphicsPipeline(GraphicsPipeline* pipeline);

    /// Update the rescaling state. Returns true if the state has to be updated.
    bool UpdateRescaling(bool is_rescaling);

    /// Returns true when the rescaling push-constant words must be (re-)pushed. Deduplicates the
    /// per-draw push of the rescaling word block for the common repeated-draw case: when the same
    /// pipeline stays bound (so the push-constant layout family is unchanged) and the words are
    /// identical to what this command buffer already has, the push is skipped. The cache is
    /// dropped by InvalidateState because push constants are per-command-buffer state.
    bool UpdateRescalingWords(std::span<const u32, 6> words, bool same_pipeline_bound);

    /// Returns true when the descriptor payload for \p pipeline is byte-identical to the one
    /// already bound in the current command buffer, allowing the caller to skip descriptor
    /// allocation, template update, and bind/push. Dropped by InvalidateState().
    bool CanSkipDescriptorBind(const GraphicsPipeline* pipeline, const void* data,
                               size_t byte_size);

    /// Invalidates current command buffer state except for render passes
    void InvalidateState();

    /// Assigns the query cache.
    void SetQueryCache(VideoCommon::QueryCacheBase<QueryCacheParams>& query_cache_) {
        query_cache = &query_cache_;
    }

    // Registers a callback to perform on queue submission.
    void RegisterOnSubmit(std::function<void()>&& func) {
        on_submit = std::move(func);
    }

    /// Send work to a separate thread.
    template <typename T>
        requires std::is_invocable_v<T, vk::CommandBuffer, vk::CommandBuffer> ||
                 std::is_invocable_v<T, vk::CommandBuffer>
    void RecordWithUploadBuffer(T&& command) {
        // Any other command in the stream breaks the burst: flush the pending draws first so
        // they keep their recorded position, then record the new command.
        FlushDrawBurst();
        if (chunk->Record(command)) {
            return;
        }
        DispatchWork();
        (void)chunk->Record(command);
    }

    /// Adds a draw to the open draw burst (draw-burst fast path). The draw is not recorded
    /// immediately: it joins the packet of consecutive steady-state draws and is emitted as one
    /// recorded command when something else enters the command stream or the chunk is handed to
    /// the worker. Every other Record call, and every submission, goes through a flush of this
    /// packet first, so command-stream order is exactly what an unbatched recording would have
    /// produced; the saved work is the per-draw command-object allocation and recording call.
    /// Must be called on the render thread with a render pass open.
    void RecordDraw(const BurstDrawParams& draw);

    /// Records the open draw burst into the current chunk now. No-op when nothing is pending.
    void FlushDrawBurst();

    template <typename T>
        requires std::is_invocable_v<T, vk::CommandBuffer, vk::CommandBuffer>
    void RecordUploadBuffer(VkBuffer destination, T&& command) {
        RecordWithUploadBuffer(
            [this, destination, command = std::forward<T>(command)](
                vk::CommandBuffer cmdbuf, vk::CommandBuffer upload_cmdbuf) {
                RegisterUploadBuffer(destination, upload_cmdbuf);
                command(cmdbuf, upload_cmdbuf);
            });
    }

    template <typename T>
        requires std::is_invocable_v<T, vk::CommandBuffer>
    void Record(T&& c) {
        // The command is stored directly when its signature is (cmdbuf); only upload-buffer
        // commands need the two-argument form. Either way TypedCommand invokes what it holds.
        this->RecordWithUploadBuffer(std::forward<T>(c));
    }

    /// Returns the current command buffer tick.
    [[nodiscard]] u64 CurrentTick() const noexcept {
        return master_semaphore->CurrentTick();
    }

    /// Returns true when a tick has been triggered by the GPU.
    [[nodiscard]] bool IsFree(u64 tick) const noexcept {
        return master_semaphore->IsFree(tick);
    }

    /// Waits for the given GPU tick, optionally pacing frames.
    void Wait(u64 tick, double target_fps = 0.0) {
        if (tick > 0) {
            if (tick >= master_semaphore->CurrentTick()) {
                Flush();
            }
            master_semaphore->Wait(tick);
        }
        // The frame-rate cap is a presentation limit, not a speed limit. It must work whether or
        // not the user has speed limiting enabled; otherwise selecting Target 30/60/90/120 does
        // nothing in the common "unlocked" configuration.
        if (target_fps > 0.0) {
            auto now = std::chrono::steady_clock::now();
            if (last_target_fps != target_fps) {
                frame_interval = std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(1.0 / target_fps));
                max_frame_count = static_cast<int>(0.1 * target_fps);
                last_target_fps = target_fps;
                frame_counter = 0;
                start_time = now;
            }
            frame_counter++;
            auto target_time = start_time + frame_interval * frame_counter;
            if (target_time >= now) {
                const auto sleep_time = target_time - now;
                // Sleep down to the spin threshold, then busy-wait only the last fraction. The
                // old "> 1 ms" check spun the full remaining time whenever it was under a
                // millisecond, burning a core for up to a millisecond every paced frame.
                constexpr auto spin_threshold = std::chrono::microseconds(250);
                if (sleep_time > spin_threshold) {
                    std::this_thread::sleep_for(sleep_time - spin_threshold);
                }
                while (std::chrono::steady_clock::now() < target_time) {
                    std::this_thread::yield();
                }
            } else if (frame_counter > max_frame_count) {
                frame_counter = 0;
                start_time = now;
            }
        }
    }

    /// Returns the master timeline semaphore.
    [[nodiscard]] MasterSemaphore& GetMasterSemaphore() const noexcept {
        return *master_semaphore;
    }

    std::mutex submit_mutex;

    /// True when transform feedback was recorded inside the currently open render pass.
    bool pass_used_transform_feedback = false;

private:
    class Command {
    public:
        virtual ~Command() = default;

        virtual void Execute(vk::CommandBuffer cmdbuf, vk::CommandBuffer upload_cmdbuf) const = 0;

        Command* GetNext() const {
            return next;
        }

        void SetNext(Command* next_) {
            next = next_;
        }

    private:
        Command* next = nullptr;
    };

    template <typename T>
    class TypedCommand final : public Command {
    public:
        explicit TypedCommand(T&& command_) : command{std::move(command_)} {}
        ~TypedCommand() override = default;

        TypedCommand(TypedCommand&&) = delete;
        TypedCommand& operator=(TypedCommand&&) = delete;

        void Execute(vk::CommandBuffer cmdbuf, vk::CommandBuffer upload_cmdbuf) const override {
            // Commands that only need the main command buffer skip the upload-buffer wrap the
            // scheduler used to add around them. This saves a second nested command object
            // (~16+ bytes and one extra indirection per recorded command) on the 32 KiB chunk.
            if constexpr (std::is_invocable_v<T, vk::CommandBuffer, vk::CommandBuffer>) {
                command(cmdbuf, upload_cmdbuf);
            } else {
                command(cmdbuf);
            }
        }

    private:
        T command;
    };

    class BurstCommand final : public Command {
    public:
        BurstCommand(u32 count_, bool indexed_) : count{count_}, indexed{indexed_} {}
        ~BurstCommand() override = default;

        BurstCommand(BurstCommand&&) = delete;
        BurstCommand& operator=(BurstCommand&&) = delete;

        void Execute(vk::CommandBuffer cmdbuf, vk::CommandBuffer) const override {
            const auto* draws = reinterpret_cast<const BurstDrawParams*>(this + 1);
            if (indexed) {
                for (u32 i = 0; i < count; ++i) {
                    const BurstDrawParams& draw = draws[i];
                    cmdbuf.DrawIndexed(draw.num_vertices, draw.num_instances, draw.first_index,
                                       draw.base_vertex, draw.base_instance);
                }
            } else {
                for (u32 i = 0; i < count; ++i) {
                    const BurstDrawParams& draw = draws[i];
                    cmdbuf.Draw(draw.num_vertices, draw.num_instances, draw.base_vertex,
                                draw.base_instance);
                }
            }
        }

    private:
        u32 count;
        bool indexed;
    };

    class CommandChunk final {
    public:
        void ExecuteAll(vk::CommandBuffer cmdbuf, vk::CommandBuffer upload_cmdbuf);

        template <typename T>
        bool Record(T& command) {
            using FuncType = TypedCommand<T>;
            static_assert(sizeof(FuncType) < sizeof(data), "Lambda is too large");

            command_offset = Common::AlignUp(command_offset, alignof(FuncType));
            if (command_offset > sizeof(data) - sizeof(FuncType)) {
                return false;
            }
            Command* const current_last = last;
            last = new (data.data() + command_offset) FuncType(std::move(command));

            if (current_last) {
                current_last->SetNext(last);
            } else {
                first = last;
            }
            command_offset += sizeof(FuncType);
            return true;
        }

        /// Records as many draws from \p draws as fit inline in this chunk (at least 1 when
        /// possible) and returns the number of draws consumed. Zero heap allocation.
        size_t RecordBurst(const BurstDrawParams* draws, size_t count, bool indexed);

        void MarkSubmit() {
            submit = true;
        }

        bool Empty() const {
            return command_offset == 0;
        }

        bool HasSubmit() const {
            return submit;
        }

    private:
        Command* first = nullptr;
        Command* last = nullptr;

        size_t command_offset = 0;
        bool submit = false;
        // 256 KiB chunks: hot draw loops record several commands per draw; the previous 32 KiB
        // filled in ~80-150 draws and forced premature DispatchWork() (queue_mutex + notify_all).
        // (A full POD-opcode flat stream to eliminate virtual TypedCommand is further work; the
        // draw-burst fast path already emits draws as POD BurstDrawParams.)
        alignas(std::max_align_t) std::array<u8, 0x40000> data{};
    };

    struct State {
        VkRenderPass renderpass{};
        VkFramebuffer framebuffer{};
        VkExtent2D render_area = {0, 0};
        GraphicsPipeline* graphics_pipeline = nullptr;
        bool is_rescaling = false;
        bool rescaling_defined = false;
        bool needs_state_enable_refresh = false;
        /// True while the open pass is the define-at-begin variant. Redraws into the same
        /// framebuffer must keep it, or the tile would be stored and loaded again for nothing.
        bool renderpass_is_clear = false;
        /// The framebuffer object backing the open pass, plus the layout flags it was begun with.
        /// Kept so the pass's store-op variant can be rebuilt when the pass ends and its next use
        /// is known (see EndRenderPass).
        const Framebuffer* framebuffer_ptr = nullptr;
        bool general_layout = false;
        bool feedback_layout = false;
    };

    void WorkerThread(std::stop_token stop_token);

    void AllocateWorkerCommandBuffer();

    void RegisterUploadBuffer(VkBuffer buffer, vk::CommandBuffer upload_cmdbuf);

    u64 SubmitExecution(VkSemaphore signal_semaphore, VkSemaphore wait_semaphore);

    void AllocateNewContext();

    void EndPendingOperations();

    void EndRenderPass(const Framebuffer* next_framebuffer = nullptr, bool next_is_clear = false);

    void AcquireNewChunk();

    const Device& device;
    StateTracker& state_tracker;

    std::unique_ptr<MasterSemaphore> master_semaphore;
    std::unique_ptr<CommandPool> command_pool;

    VideoCommon::QueryCacheBase<QueryCacheParams>* query_cache = nullptr;

    vk::CommandBuffer current_cmdbuf;
    vk::CommandBuffer current_upload_cmdbuf;
    /// Set on the worker thread whenever work was recorded into current_upload_cmdbuf; the
    /// submission then includes it, and the flag is cleared when the buffers are re-begun.
    /// Submitting an empty second command buffer costs queue-driver time on every submit.
    bool upload_cmdbuf_used = false;

    std::unique_ptr<CommandChunk> chunk;
    std::function<void()> on_submit;

    State state;

    struct PassSlot {
        std::atomic<VkRenderPass> pass{VK_NULL_HANDLE};
        std::atomic<u32> ref_count{0};
        Scheduler* owner{nullptr};
    };

    class PassSlotRef {
    public:
        PassSlotRef() = default;
        explicit PassSlotRef(PassSlot* slot_) noexcept : slot{slot_} {}
        PassSlotRef(const PassSlotRef& other) noexcept : slot{other.slot} {
            if (slot) {
                slot->ref_count.fetch_add(1, std::memory_order_relaxed);
            }
        }
        PassSlotRef& operator=(const PassSlotRef& other) noexcept {
            if (this != &other) {
                reset();
                slot = other.slot;
                if (slot) {
                    slot->ref_count.fetch_add(1, std::memory_order_relaxed);
                }
            }
            return *this;
        }
        PassSlotRef(PassSlotRef&& other) noexcept : slot{std::exchange(other.slot, nullptr)} {}
        PassSlotRef& operator=(PassSlotRef&& other) noexcept {
            if (this != &other) {
                reset();
                slot = std::exchange(other.slot, nullptr);
            }
            return *this;
        }
        ~PassSlotRef() {
            reset();
        }

        void reset() noexcept {
            if (slot && slot->ref_count.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                slot->owner->ReleasePassSlot(slot);
            }
            slot = nullptr;
        }

        explicit operator bool() const noexcept {
            return slot != nullptr;
        }

        PassSlot* operator->() const noexcept {
            return slot;
        }

    private:
        PassSlot* slot = nullptr;
    };

    PassSlotRef AcquirePassSlot(VkRenderPass initial_pass);
    void ReleasePassSlot(PassSlot* slot);

    /// The open pass's render pass handle, filled in when the pass ends. The begin command captures
    /// this slot and reads it at execution time, which happens after EndRenderPass has chosen the
    /// final store-op variant. This lets the store op depend on the pass's actual next use instead
    /// of being baked at begin. Atomic because a pass can span command chunks: the worker may
    /// execute the begin (reading the initial storing variant) while the render thread finalizes
    /// the slot, and reading the storing variant early is always safe. Pooled on Scheduler so
    /// render-pass begins never hit the heap.
    PassSlotRef current_pass_slot{};

    u64 render_pass_serial = 0;

    /// Rescaling push-constant dedup (see UpdateRescalingWords). Only touched on the render thread.
    std::array<u32, 6> last_rescaling_words{};
    bool rescaling_words_defined = false;

    /// Descriptor bind/update dedup (see CanSkipDescriptorBind). Only touched on the render thread.
    /// Keyed on the render pass serial: present filters and blits rebind the graphics bind point
    /// after ending a pass (bumping the serial), so a serial mismatch forces a real rebind.
    static constexpr size_t MAX_DEDUP_DESCRIPTOR_BYTES = 256 * 24;
    const GraphicsPipeline* last_descriptor_pipeline = nullptr;
    size_t last_descriptor_bytes = 0;
    u64 last_descriptor_serial = 0;
    std::array<u8, MAX_DEDUP_DESCRIPTOR_BYTES> last_descriptor_data{};

    std::queue<std::unique_ptr<CommandChunk>> work_queue;
    std::vector<std::unique_ptr<CommandChunk>> chunk_reserve;
    std::vector<std::unique_ptr<PassSlot>> pass_slot_storage;
    std::vector<PassSlot*> pass_slot_reserve;

    /// Draw-burst fast path packet (see RecordDraw). Render thread only; empty whenever nothing
    /// is pending. A packet never survives a chunk handover (DispatchWork flushes it) or another
    /// recorded command (RecordWithUploadBuffer flushes it), so its draws always execute exactly
    /// in the order the guest issued them.
    std::vector<BurstDrawParams> draw_burst;
    /// vkCmdDrawIndexed (true) or vkCmdDraw (false) for the open packet. Splitting by command form
    /// keeps the executed packet loop branch-free per draw.
    bool draw_burst_indexed = false;
    /// Set while FlushDrawBurst hands a full chunk over: the nested DispatchWork must not
    /// re-flush the packet that is still being recorded.
    bool draw_burst_flushing = false;
    // Written and consumed only on the scheduler worker thread. These let Mali use
    // resource-scoped barriers instead of flushing unrelated memory after each submit.
    static constexpr size_t MAX_TRACKED_UPLOAD_BUFFERS = 8;
    std::array<VkBuffer, MAX_TRACKED_UPLOAD_BUFFERS> pending_upload_buffers{};
    size_t num_pending_upload_buffers = 0;
    bool use_global_upload_barrier = false;
    std::mutex execution_mutex;
    std::mutex reserve_mutex;
    std::mutex queue_mutex;
    std::condition_variable_any event_cv;
    std::jthread worker_thread;

    /// Chunk accounting for WaitSerial. issued_serial is only advanced by the render thread,
    /// executed_serial only by the worker; both are observed by the present thread.
    /// alignas(64): issued and executed are written by different threads and both read by the
    /// present thread; without padding they share one cache line (false sharing).
    alignas(64) std::atomic<u64> issued_serial{0};
    alignas(64) std::atomic<u64> executed_serial{0};
    std::mutex serial_mutex;
    std::condition_variable serial_cv;

    std::chrono::steady_clock::duration frame_interval{};
    std::chrono::steady_clock::time_point start_time{};
    double last_target_fps{};
    u64 max_frame_count{};
    u64 frame_counter{};
};

} // namespace Vulkan
