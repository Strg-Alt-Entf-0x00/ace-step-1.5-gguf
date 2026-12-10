#pragma once

#include <cstddef>

namespace acestep {
namespace detail {

// Keep optional GPU weight caches only when there is room for the rest of the
// inference working set. The eight-GiB floor covers the largest measured model
// plus generation workspace on the supported 12-GiB development GPU; for
// larger devices, preserve at least half the reported device memory.
constexpr size_t gpu_cache_minimum_free_bytes(size_t total_bytes) {
    constexpr size_t kGiB = size_t{1} << 30;
    constexpr size_t kMinimum = 8 * kGiB;
    const size_t half = total_bytes / 2;
    return half > kMinimum ? half : kMinimum;
}

// Treat missing/implausible measurements as insufficient headroom. In
// particular, some backends report the whole heap as free when they cannot
// provide a live memory budget.
constexpr bool gpu_cache_headroom_sufficient(size_t free_bytes, size_t total_bytes) {
    return free_bytes > 0 && total_bytes > 0 && free_bytes < total_bytes &&
           free_bytes >= gpu_cache_minimum_free_bytes(total_bytes);
}

}  // namespace detail
}  // namespace acestep
