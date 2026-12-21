#pragma once
// graph-arena.h: persistent no_alloc ggml context reused across graph builds.
// Rebuilding an identical graph into the same arena lands every node at a
// stable address, allowing CUDA graph caches (keyed on first node pointer)
// to replay captured executables instead of re-capturing every step.

#include "ggml.h"

#include <cstddef>
#include <cstdio>

struct GraphArena {
    struct ggml_context * ctx = nullptr;
};

// Allocate the arena once, sized for max_nodes tensors plus one graph.
static inline bool graph_arena_init(GraphArena * a, int max_nodes) {
    if (!a || max_nodes <= 0) {
        return false;
    }
    if (a->ctx) {
        ggml_free(a->ctx);
        a->ctx = nullptr;
    }
    const size_t bytes =
        ggml_tensor_overhead() * static_cast<size_t>(max_nodes) +
        ggml_graph_overhead_custom(static_cast<size_t>(max_nodes), false);
    struct ggml_init_params gp = { bytes, nullptr, true };
    a->ctx                     = ggml_init(gp);
    if (!a->ctx) {
        fprintf(stderr, "[GraphArena] ERROR: ggml_init failed (%zu bytes)\n", bytes);
        return false;
    }
    return true;
}

// Rewind the arena: the next build sequence reuses identical tensor addresses.
static inline struct ggml_context * graph_arena_begin(GraphArena * a) {
    if (!a || !a->ctx) {
        return nullptr;
    }
    ggml_reset(a->ctx);
    return a->ctx;
}

static inline void graph_arena_free(GraphArena * a) {
    if (a && a->ctx) {
        ggml_free(a->ctx);
        a->ctx = nullptr;
    }
}
