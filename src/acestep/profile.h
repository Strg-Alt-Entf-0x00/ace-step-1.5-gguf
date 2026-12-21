#pragma once

#include "timer.h"

#include <atomic>
#include <cstdio>

namespace acestep::detail {

using ProfileSinkFn = void (*)(const char* operation, double elapsed_ms, void* user_data);

inline std::atomic<ProfileSinkFn> g_profile_sink{nullptr};
inline std::atomic<void*> g_profile_sink_user_data{nullptr};

inline void set_profile_sink(ProfileSinkFn sink, void* user_data) noexcept {
    g_profile_sink_user_data.store(user_data, std::memory_order_release);
    g_profile_sink.store(sink, std::memory_order_release);
}

inline void emit_profile_sample(const char* operation, double elapsed_ms) noexcept {
    std::fprintf(stderr, "[Profile] %s elapsed_ms=%.3f\n", operation, elapsed_ms);
    if (ProfileSinkFn sink = g_profile_sink.load(std::memory_order_acquire)) {
        sink(operation, elapsed_ms, g_profile_sink_user_data.load(std::memory_order_acquire));
    }
}

#if defined(ACESTEP_ENABLE_PROFILING) && ACESTEP_ENABLE_PROFILING
class ProfileScope {
public:
    explicit ProfileScope(const char* operation) : operation_(operation) {}

    ~ProfileScope() {
        emit_profile_sample(operation_, timer_.ms());
    }

private:
    const char* operation_;
    Timer timer_;
};
#endif

} // namespace acestep::detail

#if defined(ACESTEP_ENABLE_PROFILING) && ACESTEP_ENABLE_PROFILING
#define ACESTEP_PROFILE_CONCAT_INNER(a, b) a##b
#define ACESTEP_PROFILE_CONCAT(a, b) ACESTEP_PROFILE_CONCAT_INNER(a, b)
#define ACESTEP_PROFILE_SCOPE(operation) \
    ::acestep::detail::ProfileScope ACESTEP_PROFILE_CONCAT(_acestep_profile_, __LINE__)(operation)
#else
#define ACESTEP_PROFILE_SCOPE(operation) ((void)0)
#endif
