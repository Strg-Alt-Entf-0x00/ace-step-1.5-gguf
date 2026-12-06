#include "solvers/solver-registry.h"

#include <cassert>
#include <cmath>

int main() {
    const SolverInfo* heun = solver_lookup("heun");
    assert(heun != nullptr);
    assert(heun->nfe == 2);
    assert(heun->order == 2);

    float xt[] = {1.0f, 2.0f};
    const float vt[] = {1.0f, 1.0f};
    float evaluated_vt[2] = {};
    SolverState state;
    heun->step_fn(xt, vt, 1.0f, 0.5f, 2, state,
                  [&evaluated_vt](const float*, float) {
                      evaluated_vt[0] = 2.0f;
                      evaluated_vt[1] = 4.0f;
                  },
                  evaluated_vt);

    assert(std::fabs(xt[0] - 0.25f) < 1e-6f);
    assert(std::fabs(xt[1] - 0.75f) < 1e-6f);
    assert(solver_lookup("does-not-exist") == nullptr);

    const SolverInfo* dpm2m = solver_lookup("dpm2m");
    assert(dpm2m != nullptr);
    assert(dpm2m->nfe == 1);
    float dpm_xt[] = {1.0f};
    const float first_v[] = {2.0f};
    const float second_v[] = {4.0f};
    SolverState dpm_state;
    dpm2m->step_fn(dpm_xt, first_v, 1.0f, 0.5f, 1, dpm_state, {}, nullptr);
    dpm2m->step_fn(dpm_xt, second_v, 0.5f, 0.0f, 1, dpm_state, {}, nullptr);
    assert(std::fabs(dpm_xt[0] - (-2.5f)) < 1e-6f);
    return 0;
}
