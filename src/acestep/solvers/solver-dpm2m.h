#pragma once

#include "solver-interface.h"

static void solver_dpm2m_step(float *       xt,
                              const float * vt,
                              float         t_curr,
                              float         t_prev,
                              int           n,
                              SolverState & state,
                              SolverModelFn /*model_fn*/,
                              float * /*vt_buf*/) {
    const float dt = t_curr - t_prev;
    if (state.prev_vt.empty()) {
        for (int i = 0; i < n; ++i) {
            xt[i] -= vt[i] * dt;
        }
    } else {
        for (int i = 0; i < n; ++i) {
            const float effective_velocity = 1.5f * vt[i] - 0.5f * state.prev_vt[i];
            xt[i] -= effective_velocity * dt;
        }
    }
    state.prev_vt.assign(vt, vt + n);
}
