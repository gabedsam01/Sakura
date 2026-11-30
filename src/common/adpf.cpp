#include "common/adpf.h"
// SPDX-FileCopyrightText: Copyright 2026 suyu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <mutex>
#include "common/drs_policy.h"
#if defined(__ANDROID__)
#include <chrono>
#include <cmath>
#include <ctime>
#include <limits>
#include <dlfcn.h>
#include <pthread.h>
#include <android/api-level.h>
#endif

namespace Common {

static std::atomic<uint64_t> adpf_reports{0};
static std::atomic<uint64_t> adpf_sessions{0};

uint64_t AdpfReports() noexcept {
    return adpf_reports.load(std::memory_order_relaxed);
}

uint64_t AdpfSessions() noexcept {
    return adpf_sessions.load(std::memory_order_relaxed);
}

Adpf::Adpf() = default;

Adpf::~Adpf() {
    Reset();
#if defined(__ANDROID__)
    if (lib) {
        dlclose(lib);
        lib = nullptr;
    }
#endif
}

void Adpf::Reset() {
    if (sess && cls) {
        cls(sess);
    }
    sess = nullptr;
    rep  = nullptr;
    upd  = nullptr;
    setThr = nullptr;
    cls  = nullptr;
    mgr  = nullptr;
    last_tgt = 0;
}

bool Adpf::Init(const int32_t* tids, size_t n, int64_t tgt) {
#if defined(__ANDROID__)
    if (sess) {
        Reset();
    }
    if (!lib) {
        lib = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
    }
    if (!lib) {
        return false;
    }
    using GetMgrFn    = void* (*)();
    using CreateFn    = void* (*)(void*, const int32_t*, size_t, int64_t);
    using SetThrFn    = int   (*)(void*, const int32_t*, size_t);
    using ReportFn    = int   (*)(void*, int64_t);
    using CloseFn     = void  (*)(void*);

    auto fn_get    = reinterpret_cast<GetMgrFn>(dlsym(lib, "APerformanceHint_getManager"));
    auto fn_create = reinterpret_cast<CreateFn>(dlsym(lib, "APerformanceHint_createSession"));
    auto fn_cls    = reinterpret_cast<CloseFn> (dlsym(lib, "APerformanceHint_closeSession"));

    if (!fn_get || !fn_create || !fn_cls) {
        return false;
    }

    rep    = reinterpret_cast<ReportFn>(dlsym(lib, "APerformanceHint_reportActualWorkDuration"));
    upd    = reinterpret_cast<ReportFn>(dlsym(lib, "APerformanceHint_updateTargetWorkDuration"));
    setThr = reinterpret_cast<SetThrFn>(dlsym(lib, "APerformanceHint_setThreads"));
    cls    = fn_cls;

    mgr = fn_get();
    if (!mgr) {
        return false;
    }
    sess = fn_create(mgr, tids, n, tgt > 0 ? tgt : 16666666LL);
    if (!sess) {
        return false;
    }
    adpf_sessions.fetch_add(1, std::memory_order_relaxed);
    return true;
#else
    (void)tids;
    (void)n;
    (void)tgt;
    return false;
#endif
}

void Adpf::SetThr(const int32_t* tids, size_t n) {
    if (sess && setThr) {
        setThr(sess, tids, n);
    }
}

void Adpf::Report(int64_t act, int64_t tgt) {
    if (!sess) {
        return;
    }
    if (rep) {
        rep(sess, act);
    }
    if (tgt > 0 && upd && tgt != last_tgt) {
        upd(sess, tgt);
        last_tgt = tgt;
    }
    adpf_reports.fetch_add(1, std::memory_order_relaxed);
}

static constexpr size_t MAX_TIDS = 8;
static int32_t  g_tids[MAX_TIDS]{};
static std::atomic<size_t> g_ntids{0};
// A plain mutex instead of an atomic-flag spin: these sections are tiny and
// AdpfFrameTick runs on every presented frame, so a spinning loser on a
// big.LITTLE core just burns a sibling's time with no backoff.
static std::mutex g_tid_mutex;
static Adpf g_adpf;
// Set when Init fails so dlsym/createSession are not retried on every present; AdpfReset and
// AdpfPurge clear it.
static bool g_init_failed{false};
static constexpr int64_t kGuestFrameDefaultNs = 16'666'667;
static std::atomic<int64_t> g_guest_frame_ns{kGuestFrameDefaultNs};

#if defined(__ANDROID__)
static clockid_t g_clocks[MAX_TIDS]{};
static bool g_clock_ok[MAX_TIDS]{};
static int64_t g_cpu_prev[MAX_TIDS]{};

static bool ReadCpuNs(clockid_t clock, int64_t& out) {
    timespec ts{};
    if (clock_gettime(clock, &ts) != 0) {
        return false;
    }
    out = static_cast<int64_t>(ts.tv_sec) * 1'000'000'000LL + ts.tv_nsec;
    return true;
}

// CPU time the busiest registered thread consumed since the previous tick.
static int64_t BusiestThreadCpuNs() {
    int64_t busiest = 0;
    const size_t n = g_ntids.load(std::memory_order_relaxed);
    for (size_t i = 0; i < n; ++i) {
        int64_t now = 0;
        if (!g_clock_ok[i] || !ReadCpuNs(g_clocks[i], now)) {
            g_clock_ok[i] = false; // thread exited: its clock is gone
            continue;
        }
        busiest = std::max(busiest, now - g_cpu_prev[i]);
        g_cpu_prev[i] = now;
    }
    return busiest;
}
#endif

void AdpfSetGuestFrameNs(int64_t ns) noexcept {
    if (ns > 0) {
        g_guest_frame_ns.store(ns, std::memory_order_relaxed);
    }
}

int64_t AdpfGuestFrameNs() noexcept {
    return g_guest_frame_ns.load(std::memory_order_relaxed);
}

void AdpfRegisterThread(int32_t tid) {
    if (tid <= 0) {
        return;
    }
#if defined(__ANDROID__)
    clockid_t clock{};
    int64_t cpu_now = 0;
    const bool clock_ok =
        pthread_getcpuclockid(pthread_self(), &clock) == 0 && ReadCpuNs(clock, cpu_now);
#endif
    std::lock_guard lock{g_tid_mutex};
    size_t cur = g_ntids.load(std::memory_order_relaxed);
    for (size_t i = 0; i < cur; ++i) {
        if (g_tids[i] == tid) {
            return;
        }
    }
    if (cur < MAX_TIDS) {
        g_tids[cur] = tid;
#if defined(__ANDROID__)
        g_clocks[cur] = clock;
        g_clock_ok[cur] = clock_ok;
        g_cpu_prev[cur] = cpu_now;
#endif
        cur++;
        g_ntids.store(cur, std::memory_order_relaxed);
    }
    if (g_adpf.Active()) {
        g_adpf.SetThr(g_tids, cur);
    }
}

void AdpfReset() {
    std::lock_guard lock{g_tid_mutex};
    g_adpf.Reset();
    g_init_failed = false;
}

void AdpfPurge() {
    std::lock_guard lock{g_tid_mutex};
    g_adpf.Reset();
    g_init_failed = false;
    g_guest_frame_ns.store(kGuestFrameDefaultNs, std::memory_order_relaxed);
    g_ntids.store(0, std::memory_order_relaxed);
    for (auto& t : g_tids) { t = 0; }
}

void AdpfFrameTick(int64_t wall_ns, int64_t tgt_ns) {
    std::lock_guard lock{g_tid_mutex};
#if defined(__ANDROID__)
    const int64_t act_ns = std::min(BusiestThreadCpuNs(), wall_ns);
#else
    const int64_t act_ns = wall_ns;
#endif
    if (act_ns <= 0) {
        return;
    }
    if (!g_adpf.Active() && !g_init_failed) {
        size_t n = g_ntids.load(std::memory_order_relaxed);
        if (n > 0) {
            g_init_failed = !g_adpf.Init(g_tids, std::min(n, MAX_TIDS), tgt_ns);
        }
    }
    if (g_adpf.Active()) {
        g_adpf.Report(act_ns, tgt_ns);
    }
}

#if defined(__ANDROID__)
// Thermal headroom comes from android/thermal.h (NDK API 31+), dlopen'd next to the ADPF
// performance-hint calls: the manager is process-global, so one lazy acquisition is enough.
// Returns kThermalHeadroomUnavailable (defined in drs_policy.h) on any failure, so callers can
// ignore the value instead of guessing.
float ThermalHeadroom() noexcept {
    static void* thermal_mgr = nullptr;
    static bool  attempted  = false;
    using AcquireFn = void* (*)();
    // NDK ABI: float AThermal_getThermalHeadroom(AThermalManager*, int32_t forecast_seconds).
    using HeadroomFn = float (*)(void*, int32_t);
    static HeadroomFn fn_headroom = nullptr;

    if (!attempted) {
        attempted = true;
        const int api_level = android_get_device_api_level();
        if (api_level >= 31) {
            void* lib = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
            if (lib) {
                auto fn_acquire = reinterpret_cast<AcquireFn>(dlsym(lib, "AThermal_acquireManager"));
                fn_headroom = reinterpret_cast<HeadroomFn>(dlsym(lib, "AThermal_getThermalHeadroom"));
                if (fn_acquire && fn_headroom) {
                    thermal_mgr = fn_acquire();
                }
            }
        }
    }
    if (!thermal_mgr || !fn_headroom) {
        return kThermalHeadroomUnavailable;
    }
    // The platform returns NaN when polled faster than about once per second: poll at 1 Hz and
    // hand out the last real value in between.
    static std::atomic<int64_t> last_poll_ns{std::numeric_limits<int64_t>::min()};
    static std::atomic<float> cached{kThermalHeadroomUnavailable};
    const int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count();
    int64_t last = last_poll_ns.load(std::memory_order_relaxed);
    if ((last == std::numeric_limits<int64_t>::min() || now - last >= 1'000'000'000LL) &&
        last_poll_ns.compare_exchange_strong(last, now, std::memory_order_relaxed)) {
        const float headroom = fn_headroom(thermal_mgr, /*forecast_seconds*/ 1);
        if (!std::isnan(headroom)) {
            cached.store(headroom, std::memory_order_relaxed);
        }
    }
    return cached.load(std::memory_order_relaxed);
}
#else
float ThermalHeadroom() noexcept {
    return kThermalHeadroomUnavailable;
}
#endif

}
