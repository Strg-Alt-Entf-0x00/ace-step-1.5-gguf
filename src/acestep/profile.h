#pragma once

#include "timer.h"

#if defined(ACESTEP_ENABLE_PROFILING) && ACESTEP_ENABLE_PROFILING
#include <cstdio>

namespace acestep::detail {

class ProfileScope {
public:
    explicit ProfileScope(const char* operation) : operation_(operation) {}

    ~ProfileScope() {
        std::fprintf(stderr, "[Profile] %s elapsed_ms=%.3f\n", operation_, timer_.ms());
    }

private:
    const char* operation_;
    Timer timer_;
};

} // namespace acestep::detail

#define ACESTEP_PROFILE_CONCAT_INNER(a, b) a##b
#define ACESTEP_PROFILE_CONCAT(a, b) ACESTEP_PROFILE_CONCAT_INNER(a, b)
#define ACESTEP_PROFILE_SCOPE(operation) \
    ::acestep::detail::ProfileScope ACESTEP_PROFILE_CONCAT(_acestep_profile_, __LINE__)(operation)
#else
#define ACESTEP_PROFILE_SCOPE(operation) ((void)0)
#endif
