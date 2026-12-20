#include "philox.h"

#include <cmath>
#include <cstdint>
#include <cstdio>

int main() {
    constexpr int count = 256;
    float first[count]{};
    float second[count]{};
    float different[count]{};

    philox_randn(123456, first, count, true);
    philox_randn(123456, second, count, true);
    philox_randn(123457, different, count, true);

    bool changed = false;
    for (int index = 0; index < count; ++index) {
        if (!std::isfinite(first[index]) || first[index] != second[index]) {
            std::fprintf(stderr, "Philox reproducibility failure at %d\n", index);
            return 1;
        }
        if (first[index] != different[index]) {
            changed = true;
        }
    }
    if (!changed) {
        std::fprintf(stderr, "Philox seed separation failure\n");
        return 1;
    }
    return 0;
}
