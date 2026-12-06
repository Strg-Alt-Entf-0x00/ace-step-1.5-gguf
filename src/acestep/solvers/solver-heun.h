#pragma once

#include "solver-interface.h"

#include <vector>

static void solver_heun_step(float *       xt,
                             const float * vt,
                             float         t_curr,
                             float         t_prev,
                             int           n,
                             SolverState & state,
                             SolverModelFn model_fn,
                             float *       vt_buf) {
    const float dt = t_curr - t_prev;
    if (!model_fn || !vt_buf) {
        for (int i = 0; i < n; ++i) {
            xt[i] -= vt[i] * dt;
        }
        return;
    }

    std::vector<float> predictor(n);
    for (int i = 0; i < n; ++i) {
        predictor[i] = xt[i] - vt[i] * dt;
    }

    model_fn(predictor.data(), t_prev);
    for (int i = 0; i < n; ++i) {
        vt_buf[i] = 0.5f * (vt[i] + vt_buf[i]);
        xt[i] = xt[i] - vt_buf[i] * dt;
    }
    (void) state;
}
