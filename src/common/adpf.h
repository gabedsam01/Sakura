// SPDX-FileCopyrightText: Copyright 2026 suyu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace Common {

class Adpf {
public:
    Adpf();
    ~Adpf();
    Adpf(const Adpf&) = delete;
    Adpf& operator=(const Adpf&) = delete;

    bool Init(const int32_t* tids, size_t n, int64_t tgt);
    void SetThr(const int32_t* tids, size_t n);
    void Report(int64_t act, int64_t tgt = 0);
    void Reset();
    bool Active() const noexcept { return sess != nullptr; }

private:
    void* lib{};
    void* mgr{};
    void* sess{};
    int (*rep)(void*, int64_t){};
    int (*upd)(void*, int64_t){};
    int (*setThr)(void*, const int32_t*, size_t){};
    void (*cls)(void*){};
    int64_t last_tgt{0};
};

/// Must be called on the thread being registered: its CPU-time clock is captured here.
void AdpfRegisterThread(int32_t tid);
/// \p wall_ns present-to-present interval; the reported work is the busiest registered thread's
/// CPU time over that interval, so vsync/fence idle does not count as work.
void AdpfFrameTick(int64_t wall_ns, int64_t tgt_ns);
/// Frame interval the guest asked for (60 Hz times its swap interval).
void AdpfSetGuestFrameNs(int64_t ns) noexcept;
[[nodiscard]] int64_t AdpfGuestFrameNs() noexcept;
void AdpfReset();
void AdpfPurge();
uint64_t AdpfReports() noexcept;
uint64_t AdpfSessions() noexcept;

/// Forecast thermal headroom (AThermal_getThermalHeadroom, API 31+, dlopen'd): ~0 when cool,
/// 1.0 at THERMAL_STATUS_SEVERE. Polled at most once per second (faster polls return NaN), the
/// last valid value is cached. Common::kThermalHeadroomUnavailable when the platform has none.
[[nodiscard]] float ThermalHeadroom() noexcept;

}
