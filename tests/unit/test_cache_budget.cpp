#include "model-store-budget.h"

#include <cstdio>

int main() {
    constexpr size_t kGiB = size_t{1} << 30;

    if (acestep::detail::gpu_cache_headroom_sufficient(0, 12 * kGiB) ||
        acestep::detail::gpu_cache_headroom_sufficient(12 * kGiB, 12 * kGiB) ||
        acestep::detail::gpu_cache_headroom_sufficient(8 * kGiB - 1, 12 * kGiB) ||
        !acestep::detail::gpu_cache_headroom_sufficient(8 * kGiB, 12 * kGiB) ||
        !acestep::detail::gpu_cache_headroom_sufficient(9 * kGiB, 12 * kGiB) ||
        acestep::detail::gpu_cache_headroom_sufficient(8 * kGiB - 1, 16 * kGiB) ||
        !acestep::detail::gpu_cache_headroom_sufficient(8 * kGiB, 16 * kGiB) ||
        acestep::detail::gpu_cache_headroom_sufficient(15 * kGiB, 32 * kGiB) ||
        !acestep::detail::gpu_cache_headroom_sufficient(16 * kGiB, 32 * kGiB)) {
        std::fprintf(stderr, "GPU cache headroom boundary check failed\n");
        return 1;
    }

    if (acestep::detail::gpu_cache_minimum_free_bytes(12 * kGiB) != 8 * kGiB ||
        acestep::detail::gpu_cache_minimum_free_bytes(32 * kGiB) != 16 * kGiB) {
        std::fprintf(stderr, "GPU cache reserve calculation failed\n");
        return 2;
    }

    return 0;
}
