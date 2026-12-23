#pragma once
// dit-sampler.h: DiT sampling loop with APG (Adaptive Projected Guidance)
//
// Euler flow matching sampler with CFG and APG momentum.
// Matches Python ACE-Step-1.5 acestep/models/base/apg_guidance.py

#include "debug.h"
#include "dit-graph.h"
#include "dit.h"
#include "dwt-haar.h"
#include "profile.h"
#include "solvers/solver-registry.h"
#include "static-graph.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

// APG (Adaptive Projected Guidance) for DiT CFG
// Matches Python ACE-Step-1.5 acestep/models/base/apg_guidance.py
struct APGMomentumBuffer {
    double              momentum;
    std::vector<double> running_average;
    bool                initialized;

    APGMomentumBuffer(double m = -0.75) : momentum(m), initialized(false) {}

    void update(const double * values, int n) {
        if (!initialized) {
            running_average.assign(values, values + n);
            initialized = true;
        } else {
            for (int i = 0; i < n; i++) {
                running_average[i] = values[i] + momentum * running_average[i];
            }
        }
    }
};

// project(v0, v1, dims=[1]): decompose v0 into parallel + orthogonal w.r.t. v1
// All math in double precision matching Python .double() calls.
// Layout: memory [T, Oc] time-major (ggml ne=[Oc, T]).
// Python dims=[1] on [B,T,C] = normalize/project per channel over T dimension.
// In memory [T, Oc] layout: for each channel c, operate over all T time frames.
static void apg_project(const double * v0, const double * v1, double * out_par, double * out_orth, int Oc, int T) {
    for (int c = 0; c < Oc; c++) {
        double norm2 = 0.0;
        for (int t = 0; t < T; t++) {
            norm2 += v1[t * Oc + c] * v1[t * Oc + c];
        }
        double inv_norm = (norm2 > 1e-60) ? (1.0 / sqrt(norm2)) : 0.0;

        double dot = 0.0;
        for (int t = 0; t < T; t++) {
            dot += v0[t * Oc + c] * (v1[t * Oc + c] * inv_norm);
        }

        for (int t = 0; t < T; t++) {
            int    idx    = t * Oc + c;
            double v1n    = v1[idx] * inv_norm;
            out_par[idx]  = dot * v1n;
            out_orth[idx] = v0[idx] - out_par[idx];
        }
    }
}

// APG forward matching Python apg_forward() exactly:
//   1. diff = cond - uncond
//   2. momentum.update(diff); diff = running_average
//   3. norm clip: per-channel L2 over T (dims=[1]), clip to norm_threshold=2.5
//   4. project(diff, pred_COND) -> (parallel, orthogonal)
//   5. result = pred_cond + (scale - 1) * orthogonal
// Internal computation in double precision (Python uses .double()).
static void apg_forward(const float *       pred_cond,
                        const float *       pred_uncond,
                        float               guidance_scale,
                        APGMomentumBuffer & mbuf,
                        float *             result,
                        int                 Oc,
                        int                 T,
                        float               norm_threshold = 2.5f) {
    int n = Oc * T;

    // 1. diff = cond - uncond (promote to double)
    std::vector<double> diff(n);
    for (int i = 0; i < n; i++) {
        diff[i] = (double) pred_cond[i] - (double) pred_uncond[i];
    }

    // 2. momentum update, then use smoothed diff
    mbuf.update(diff.data(), n);
    memcpy(diff.data(), mbuf.running_average.data(), n * sizeof(double));

    // 3. norm clipping: per-channel L2 over T (dims=[1]), clip to threshold
    if (norm_threshold > 0.0f) {
        for (int c = 0; c < Oc; c++) {
            double norm2 = 0.0;
            for (int t = 0; t < T; t++) {
                norm2 += diff[t * Oc + c] * diff[t * Oc + c];
            }
            double norm = sqrt(norm2 > 0.0 ? norm2 : 0.0);
            double s    = (norm > 1e-60) ? fmin(1.0, (double) norm_threshold / norm) : 1.0;
            if (s < 1.0) {
                for (int t = 0; t < T; t++) {
                    diff[t * Oc + c] *= s;
                }
            }
        }
    }

    // 4. project(diff, pred_COND) -> orthogonal component (double precision)
    std::vector<double> pred_cond_d(n), par(n), orth(n);
    for (int i = 0; i < n; i++) {
        pred_cond_d[i] = (double) pred_cond[i];
    }
    apg_project(diff.data(), pred_cond_d.data(), par.data(), orth.data(), Oc, T);

    // 5. result = pred_cond + (scale - 1) * orthogonal (back to float)
    double w = (double) guidance_scale - 1.0;
    for (int i = 0; i < n; i++) {
        result[i] = (float) ((double) pred_cond[i] + w * orth[i]);
    }
}

// Flow matching generation loop (batched)
// Runs num_steps euler steps to denoise N latent samples in parallel.
//
// noise:            [N * T * Oc]  N contiguous [T, Oc] noise blocks
// context_latents:  [N * T * ctx_ch]  N contiguous context blocks
// enc_hidden:       [enc_S * H_enc * N]  per-batch encoder outputs (caller-stacked)
// schedule:         array of num_steps timestep values
// output:           [N * T * Oc]  generated latents (caller-allocated)
static int dit_ggml_generate(DiTGGML *           model,
                             const float *       noise,
                             const float *       context_latents,
                             const float *       enc_hidden_data,
                             int                 enc_S,
                             int                 T,
                             int                 N,
                             int                 num_steps,
                             const float *       schedule,
                             float *             output,
                             float               guidance_scale = 1.0f,
                             const DebugDumper * dbg            = nullptr,
                             const float *       context_switch = nullptr,
                             int                 cover_steps    = -1,
                             bool (*cancel)(void *)             = nullptr,
                             void *          cancel_data        = nullptr,
                             const int *     real_S             = nullptr,
                             const int *     real_enc_S         = nullptr,
                             const float *   enc_switch         = nullptr,
                             const int *     real_enc_S_switch  = nullptr,
                             const int64_t * seeds              = nullptr,
                             bool            use_batch_cfg      = true,
                             float           dcw_scaler         = 0.0f,
                             float           dcw_high_scaler    = 0.0f,
                             const char *    dcw_mode           = "low",
                             const char *    solver_name        = "euler",
                             int             stork_substeps     = 10,
                             const char *    sampler_mode       = "euler",
                             float           cfg_interval_start = 0.0f,
                             float           cfg_interval_end   = 1.0f,
                             float           velocity_norm_threshold = 0.0f,
                             float           velocity_ema_factor = 0.0f,
                             const float *  repaint_source_latents = nullptr,
                             int             repaint_source_T = 0,
                             int             repaint_t0 = 0,
                             int             repaint_t1 = 0,
                             int             repaint_injection_steps = -1) {
    DiTGGMLConfig & c       = model->cfg;
    int             Oc      = c.out_channels;      // 64
    int             ctx_ch  = c.in_channels - Oc;  // 128
    int             in_ch   = c.in_channels;       // 192
    int             S       = T / c.patch_size;
    int             n_per   = T * Oc;              // elements per sample
    int             n_total = N * n_per;           // total output elements

    // CFG batching: pack conditional + unconditional into one graph of size 2*N.
    // Slots [0, N): conditional (real encoder states).
    // Slots [N, 2*N): unconditional (null encoder states).
    // Single forward produces both predictions, halving DiT compute per step.
    // When batch_cfg is false, two separate forwards per step (saves activation memory).
    bool do_cfg    = (guidance_scale > 1.0f) && model->null_condition_emb;
    bool batch_cfg = do_cfg && use_batch_cfg;
    int  N_graph   = batch_cfg ? 2 * N : N;

    if (guidance_scale > 1.0f && !model->null_condition_emb) {
        fprintf(stderr, "[DiT] WARNING: guidance_scale=%.1f but null_condition_emb not found. Disabling CFG.\n",
                guidance_scale);
    }

    fprintf(stderr, "[DiT] Batch N=%d, T=%d, S=%d, enc_S=%d%s\n", N, T, S, enc_S,
            batch_cfg ? ", CFG batched 2N" : (do_cfg ? ", CFG 2-pass" : ""));

    // Omit padding-only masks when all batch items have full length (avoids allocating
    // and scanning all-zero F16 masks in 12 full-attention and 24 cross-attention layers).
    bool need_sa_mask_pad = false;
    if (real_S) {
        for (int b = 0; b < N; ++b) {
            if (real_S[b] < S) {
                need_sa_mask_pad = true;
                break;
            }
        }
    }
    bool need_ca_mask = false;
    if (real_enc_S) {
        for (int b = 0; b < N; ++b) {
            if (real_enc_S[b] < enc_S) {
                need_ca_mask = true;
                break;
            }
        }
    }
    if (!need_ca_mask && enc_switch && real_enc_S_switch) {
        for (int b = 0; b < N; ++b) {
            if (real_enc_S_switch[b] < enc_S) {
                need_ca_mask = true;
                break;
            }
        }
    }

    // Graph context (generous fixed allocation, shapes are constant across steps)
    size_t               ctx_size = ggml_tensor_overhead() * 8192 + ggml_graph_overhead_custom(8192, false);
    std::vector<uint8_t> ctx_buf(ctx_size);

    struct ggml_init_params gparams = {
        /*.mem_size   =*/ctx_size,
        /*.mem_buffer =*/ctx_buf.data(),
        /*.no_alloc   =*/true,
    };
    struct ggml_context * ctx = ggml_init(gparams);

    struct ggml_tensor * t_input  = NULL;
    struct ggml_tensor * t_output = NULL;
    struct ggml_cgraph * gf       = NULL;
    StaticGraph          dit_graph = {};

    {
        ACESTEP_PROFILE_SCOPE("dit.graph_build_alloc");
        gf = dit_ggml_build_graph(model, ctx, T, enc_S, N_graph, &t_input, &t_output, need_sa_mask_pad, need_ca_mask);

        fprintf(stderr, "[DiT] Graph: %d nodes (sa_pad_mask=%s, ca_mask=%s)\n", ggml_graph_n_nodes(gf),
                need_sa_mask_pad ? "on" : "elided", need_ca_mask ? "on" : "elided");

        if (static_graph_backend_supports(model->backend, gf)) {
            if (!static_graph_alloc(&dit_graph, model->backend, model->sched, gf)) {
                fprintf(stderr, "[DiT] FATAL: failed to allocate static graph\n");
                ggml_free(ctx);
                return -1;
            }
        } else {
            // Fallback to multi-backend scheduler: reset FIRST, force inputs to GPU
            // (prevents CPU aliasing), THEN alloc.
            ggml_backend_sched_reset(model->sched);
            if (model->backend != model->cpu_backend) {
                const char * input_names[] = { "enc_hidden", "input_latents", "t",           "t_r",
                                               "positions",  "sa_mask_sw",    "sa_mask_pad", "ca_mask" };
                for (const char * iname : input_names) {
                    struct ggml_tensor * t = ggml_graph_get_tensor(gf, iname);
                    if (t) {
                        ggml_backend_sched_set_tensor_backend(model->sched, t, model->backend);
                    }
                }
            }
            if (!ggml_backend_sched_alloc_graph(model->sched, gf)) {
                fprintf(stderr, "[DiT] FATAL: failed to allocate graph\n");
                ggml_free(ctx);
                return -1;
            }
            dit_graph.sched_allocated = true;
        }
    }

    struct ggml_tensor * t_enc = ggml_graph_get_tensor(gf, "enc_hidden");
    int                  H_enc = (int) t_enc->ne[0];  // encoder hidden size (from condition_embedder)

    // t_r is set per-step in the loop (= t_curr, same as Python reference)
    struct ggml_tensor * t_tr = ggml_graph_get_tensor(gf, "t_r");

    // Positions: [0, 1, ..., S-1] repeated N_graph times for batch rope indexing
    struct ggml_tensor * t_pos = ggml_graph_get_tensor(gf, "positions");
    std::vector<int32_t> pos_data((size_t) S * N_graph);
    for (int b = 0; b < N_graph; b++) {
        for (int i = 0; i < S; i++) {
            pos_data[(size_t) b * S + i] = i;
        }
    }
    ggml_backend_tensor_set(t_pos, pos_data.data(), 0, pos_data.size() * sizeof(int32_t));

    // Self-attention masks: per-batch, combines sliding window and padding.
    struct ggml_tensor * t_sa_mask_sw  = ggml_graph_get_tensor(gf, "sa_mask_sw");
    struct ggml_tensor * t_sa_mask_pad = need_sa_mask_pad ? ggml_graph_get_tensor(gf, "sa_mask_pad") : NULL;

    int                   win = c.sliding_window;
    std::vector<uint16_t> sa_sw_data((size_t) S * S * N_graph);
    std::vector<uint16_t> sa_pad_data;
    if (need_sa_mask_pad) {
        sa_pad_data.resize((size_t) S * S * N_graph);
    }

    // Fill masks for real samples, then duplicate for uncond slots
    for (int b = 0; b < N; b++) {
        int rs = real_S ? real_S[b] : S;  // real sequence length for this batch element
        for (int qi = 0; qi < S; qi++) {
            for (int ki = 0; ki < S; ki++) {
                bool   real_pos = (qi < rs) && (ki < rs);
                int    dist     = (qi > ki) ? (qi - ki) : (ki - qi);
                bool   in_win   = (win <= 0) || (S <= win) || (dist <= win);
                size_t off      = (size_t) b * S * S + (size_t) qi * S + ki;

                float sw_val    = (real_pos && in_win) ? 0.0f : -INFINITY;
                sa_sw_data[off] = ggml_fp32_to_fp16(sw_val);

                if (need_sa_mask_pad) {
                    float pad_val    = real_pos ? 0.0f : -INFINITY;
                    sa_pad_data[off] = ggml_fp32_to_fp16(pad_val);
                }
            }
        }
        if (batch_cfg) {
            memcpy(&sa_sw_data[(size_t) (N + b) * S * S], &sa_sw_data[(size_t) b * S * S],
                   (size_t) S * S * sizeof(uint16_t));
            if (need_sa_mask_pad) {
                memcpy(&sa_pad_data[(size_t) (N + b) * S * S], &sa_pad_data[(size_t) b * S * S],
                       (size_t) S * S * sizeof(uint16_t));
            }
        }
    }
    if (t_sa_mask_sw) {
        ggml_backend_tensor_set(t_sa_mask_sw, sa_sw_data.data(), 0, sa_sw_data.size() * sizeof(uint16_t));
    }
    if (t_sa_mask_pad) {
        ggml_backend_tensor_set(t_sa_mask_pad, sa_pad_data.data(), 0, sa_pad_data.size() * sizeof(uint16_t));
    }

    // Cross-attention mask: per-batch encoder padding (omitted when unpadded).
    struct ggml_tensor *  t_ca_mask = need_ca_mask ? ggml_graph_get_tensor(gf, "ca_mask") : NULL;
    std::vector<uint16_t> ca_data;
    if (need_ca_mask) {
        ca_data.resize((size_t) enc_S * S * N_graph);
        for (int b = 0; b < N; b++) {
            int re = real_enc_S ? real_enc_S[b] : enc_S;
            for (int qi = 0; qi < S; qi++) {
                for (int ki = 0; ki < enc_S; ki++) {
                    float v                                                   = (ki < re) ? 0.0f : -INFINITY;
                    ca_data[(size_t) b * enc_S * S + (size_t) qi * enc_S + ki] = ggml_fp32_to_fp16(v);
                }
            }
            if (batch_cfg) {
                memcpy(&ca_data[(size_t) (N + b) * enc_S * S], &ca_data[(size_t) b * enc_S * S],
                       (size_t) enc_S * S * sizeof(uint16_t));
            }
        }
        ggml_backend_tensor_set(t_ca_mask, ca_data.data(), 0, ca_data.size() * sizeof(uint16_t));
    }

    // CFG: prepare null encoder states and APG buffers
    std::vector<APGMomentumBuffer> apg_mbufs;
    std::vector<float>             null_enc_buf;

    if (do_cfg) {
        apg_mbufs.resize(N);
        fprintf(stderr, "[DiT] CFG enabled: guidance_scale=%.1f, %s, N_graph=%d\n", guidance_scale,
                batch_cfg ? "batched" : "2-pass", N_graph);
    }

    // Prepare host buffers (all N real samples contiguous)
    std::vector<float> xt(noise, noise + n_total);
    std::vector<float> vt(n_total);

    std::vector<float> vt_cond;
    std::vector<float> vt_uncond;
    std::vector<float> previous_vt;
    if (do_cfg) {
        vt_cond.resize(n_total);
        vt_uncond.resize(n_total);
    }
    if (velocity_ema_factor > 0.0f) {
        previous_vt.resize(n_total, 0.0f);
    }

    // input_buf: [in_ch, T, N_graph]
    // Pre-fill context_latents for slots [0, N). Uncond slots [N, 2N) are duplicated.
    // The xt portion (noisy latent) is updated per step in the loop.
    std::vector<float> input_buf(in_ch * T * N_graph);
    for (int b = 0; b < N; b++) {
        for (int t = 0; t < T; t++) {
            memcpy(&input_buf[b * T * in_ch + t * in_ch], &context_latents[b * T * ctx_ch + t * ctx_ch],
                   ctx_ch * sizeof(float));
        }
        if (batch_cfg) {
            memcpy(&input_buf[(N + b) * T * in_ch], &input_buf[b * T * in_ch], T * in_ch * sizeof(float));
        }
    }

    // enc_buf: [H_enc, enc_S, N_graph]
    // Slots [0, N): real encoder hidden states from caller.
    // Batched CFG: slots [N, 2N) hold null_condition_emb broadcast to [H_enc, enc_S].
    // 2-pass CFG: null_enc_buf is a separate buffer uploaded before the uncond forward.
    std::vector<float> enc_buf(H_enc * enc_S * N_graph);
    memcpy(enc_buf.data(), enc_hidden_data, H_enc * enc_S * N * sizeof(float));
    if (do_cfg) {
        int                emb_n = (int) ggml_nelements(model->null_condition_emb);
        std::vector<float> null_emb(emb_n);

        const ggml_type nce_type = model->null_condition_emb->type;
        if (nce_type == GGML_TYPE_F32) {
            ggml_backend_tensor_get(model->null_condition_emb, null_emb.data(), 0, (size_t) emb_n * sizeof(float));
        } else {
            const struct ggml_type_traits * traits = ggml_get_type_traits(nce_type);
            if (!traits || !traits->to_float) {
                fprintf(stderr, "[DiT] FATAL: unsupported null_condition_emb type %d\n", (int) nce_type);
                static_graph_release(&dit_graph, model->sched);
                ggml_free(ctx);
                return -1;
            }
            const size_t         nbytes = ggml_nbytes(model->null_condition_emb);
            std::vector<uint8_t> raw_buf(nbytes);
            ggml_backend_tensor_get(model->null_condition_emb, raw_buf.data(), 0, nbytes);
            traits->to_float(raw_buf.data(), null_emb.data(), emb_n);
        }

        if (dbg && dbg->enabled) {
            debug_dump_1d(dbg, "null_condition_emb", null_emb.data(), emb_n);
        }

        // Broadcast [H_enc] to [H_enc, enc_S] then fill uncond destination
        std::vector<float> null_enc_single(H_enc * enc_S);
        for (int s = 0; s < enc_S; s++) {
            memcpy(&null_enc_single[s * H_enc], null_emb.data(), H_enc * sizeof(float));
        }
        if (dbg && dbg->enabled) {
            debug_dump_2d(dbg, "null_enc_hidden", null_enc_single.data(), enc_S, H_enc);
        }
        if (batch_cfg) {
            // Pack null into graph slots [N, 2N)
            for (int b = 0; b < N; b++) {
                memcpy(enc_buf.data() + (N + b) * enc_S * H_enc, null_enc_single.data(), enc_S * H_enc * sizeof(float));
            }
        } else {
            // Separate buffer for 2-pass re-upload
            null_enc_buf.resize(H_enc * enc_S * N);
            for (int b = 0; b < N; b++) {
                memcpy(null_enc_buf.data() + b * enc_S * H_enc, null_enc_single.data(), enc_S * H_enc * sizeof(float));
            }
        }
    }
    ggml_backend_tensor_set(t_enc, enc_buf.data(), 0, enc_buf.size() * sizeof(float));

    struct ggml_tensor * t_t = ggml_graph_get_tensor(gf, "t");

    // Solver dispatch. solver_name is the canonical key, resolved via the registry.
    const bool use_heun = strcmp(sampler_mode, "heun") == 0;
    const char * solver_key = use_heun ? "heun" : solver_name;
    const SolverInfo * solver_info = solver_lookup(solver_key);
    if (!solver_info) {
        fprintf(stderr, "[DiT] WARNING: unknown solver '%s', falling back to euler\n", solver_name);
        solver_info = solver_lookup("euler");
    }
    fprintf(stderr, "[DiT] Solver: %s (%d NFE/step, order %d)\n", solver_info->display_name, solver_info->nfe,
            solver_info->order);

    SolverState solver_state;
    solver_state.seeds          = seeds;
    solver_state.batch_n        = N;
    solver_state.n_per          = n_per;
    solver_state.stork_substeps = stork_substeps;

    if (sampler_mode[0] != '\0' && !use_heun && strcmp(sampler_mode, "euler") != 0) {
        fprintf(stderr, "[DiT] WARNING: unsupported sampler_mode '%s', falling back to euler\n", sampler_mode);
    }

    // Hoisted scratch buffers (avoid per-step heap allocations)
    std::vector<float> full_output;
    if (batch_cfg) {
        full_output.resize((size_t) n_per * N_graph);
    }
    std::vector<float> solver_vt;
    std::vector<float> heun_eval_buf;
    if (use_heun) {
        solver_vt.resize(n_total);
        heun_eval_buf.resize(n_total);
    }
    const bool dcw_active = (dcw_scaler > 0.0f || dcw_high_scaler > 0.0f) && !solver_info->injects_noise;
    const int  dcw_Tl     = (T + 1) / 2;
    std::vector<float> dcw_xt_prev;
    std::vector<float> dcw_vt_prev;
    std::vector<float> dcw_denoised;
    std::vector<float> dcw_tmp_xL, dcw_tmp_xH, dcw_tmp_yL, dcw_tmp_yH;
    if (dcw_active) {
        dcw_xt_prev.resize(n_total);
        dcw_vt_prev.resize(n_total);
        dcw_denoised.resize(n_per);
        dcw_tmp_xL.resize((size_t) dcw_Tl * Oc);
        dcw_tmp_xH.resize((size_t) dcw_Tl * Oc);
        dcw_tmp_yL.resize((size_t) dcw_Tl * Oc);
        dcw_tmp_yH.resize((size_t) dcw_Tl * Oc);
    }

    // Track whether t_enc currently holds null_enc_buf in 2-pass CFG mode
    bool enc_is_null = false;

    auto upload_resident_for_sched = [&]() {
        if (!dit_graph.direct) {
            ggml_backend_tensor_set(t_pos, pos_data.data(), 0, pos_data.size() * sizeof(int32_t));
            if (t_sa_mask_sw) {
                ggml_backend_tensor_set(t_sa_mask_sw, sa_sw_data.data(), 0, sa_sw_data.size() * sizeof(uint16_t));
            }
            if (t_sa_mask_pad) {
                ggml_backend_tensor_set(t_sa_mask_pad, sa_pad_data.data(), 0, sa_pad_data.size() * sizeof(uint16_t));
            }
            if (t_ca_mask) {
                ggml_backend_tensor_set(t_ca_mask, ca_data.data(), 0, ca_data.size() * sizeof(uint16_t));
            }
        }
    };

    auto evaluate_velocity = [&](const float * x_eval, float t_eval, int eval_step_idx,
                                 std::vector<float> & velocity_out) {
        if (t_t) {
            ggml_backend_tensor_set(t_t, &t_eval, 0, sizeof(float));
        }
        if (t_tr) {
            ggml_backend_tensor_set(t_tr, &t_eval, 0, sizeof(float));
        }
        if (!dit_graph.direct || enc_is_null) {
            ggml_backend_tensor_set(t_enc, enc_buf.data(), 0, enc_buf.size() * sizeof(float));
            enc_is_null = false;
        }
        upload_resident_for_sched();

        for (int b = 0; b < N; ++b) {
            for (int t = 0; t < T; ++t) {
                memcpy(&input_buf[(size_t) b * T * in_ch + (size_t) t * in_ch + ctx_ch],
                       &x_eval[(size_t) b * n_per + (size_t) t * Oc], Oc * sizeof(float));
            }
            if (batch_cfg) {
                memcpy(&input_buf[(size_t) (N + b) * T * in_ch], &input_buf[(size_t) b * T * in_ch],
                       (size_t) T * in_ch * sizeof(float));
            }
        }
        ggml_backend_tensor_set(t_input, input_buf.data(), 0, input_buf.size() * sizeof(float));
        static_graph_compute(&dit_graph, model->backend, model->sched, gf);

        (void) eval_step_idx;
        const bool cfg_at_eval = do_cfg && t_eval >= cfg_interval_start && t_eval <= cfg_interval_end;
        std::vector<APGMomentumBuffer> local_apg = apg_mbufs;
        velocity_out.resize(n_total);
        if (batch_cfg) {
            ggml_backend_tensor_get(t_output, full_output.data(), 0, full_output.size() * sizeof(float));
            for (int b = 0; b < N; ++b) {
                const float * cond   = full_output.data() + (size_t) b * n_per;
                const float * uncond = full_output.data() + (size_t) (N + b) * n_per;
                if (cfg_at_eval) {
                    apg_forward(cond, uncond, guidance_scale, local_apg[b], velocity_out.data() + (size_t) b * n_per,
                                Oc, T);
                } else {
                    memcpy(velocity_out.data() + (size_t) b * n_per, cond, (size_t) n_per * sizeof(float));
                }
            }
        } else if (do_cfg) {
            ggml_backend_tensor_get(t_output, vt_cond.data(), 0, (size_t) n_total * sizeof(float));
            if (cfg_at_eval) {
                ggml_backend_tensor_set(t_enc, null_enc_buf.data(), 0, null_enc_buf.size() * sizeof(float));
                enc_is_null = true;
                if (!dit_graph.direct) {
                    if (t_t) {
                        ggml_backend_tensor_set(t_t, &t_eval, 0, sizeof(float));
                    }
                    if (t_tr) {
                        ggml_backend_tensor_set(t_tr, &t_eval, 0, sizeof(float));
                    }
                    ggml_backend_tensor_set(t_input, input_buf.data(), 0, (size_t) in_ch * T * N * sizeof(float));
                    upload_resident_for_sched();
                } else {
                    // t_input is input-only (may be aliased), re-upload it; t_t/t_tr are also input-only
                    if (t_t) {
                        ggml_backend_tensor_set(t_t, &t_eval, 0, sizeof(float));
                    }
                    if (t_tr) {
                        ggml_backend_tensor_set(t_tr, &t_eval, 0, sizeof(float));
                    }
                    ggml_backend_tensor_set(t_input, input_buf.data(), 0, (size_t) in_ch * T * N * sizeof(float));
                }
                static_graph_compute(&dit_graph, model->backend, model->sched, gf);
                ggml_backend_tensor_get(t_output, vt_uncond.data(), 0, (size_t) n_total * sizeof(float));
                for (int b = 0; b < N; ++b) {
                    apg_forward(vt_cond.data() + (size_t) b * n_per, vt_uncond.data() + (size_t) b * n_per,
                                guidance_scale, local_apg[b], velocity_out.data() + (size_t) b * n_per, Oc, T);
                }
            } else {
                memcpy(velocity_out.data(), vt_cond.data(), (size_t) n_total * sizeof(float));
            }
        } else {
            ggml_backend_tensor_get(t_output, velocity_out.data(), 0, (size_t) n_total * sizeof(float));
        }
    };

    // Flow matching loop
    bool switched_cover = false;
    for (int step = 0; step < num_steps; step++) {
        if (cancel && cancel(cancel_data)) {
            fprintf(stderr, "[DiT] Cancelled at step %d/%d\n", step, num_steps);
            static_graph_release(&dit_graph, model->sched);
            ggml_free(ctx);
            return -1;
        }
#if defined(ACESTEP_ENABLE_PROFILING) && ACESTEP_ENABLE_PROFILING
        char profile_operation[64];
        snprintf(profile_operation, sizeof(profile_operation), "dit.denoising_step.%d", step + 1);
        acestep::detail::ProfileScope step_profile(profile_operation);
#endif
        float t_curr = schedule[step];

        // Cover mode: at cover_steps, swap context to silence and enc_hidden to text2music
        if (context_switch && cover_steps >= 0 && step >= cover_steps && !switched_cover) {
            switched_cover = true;
            // Swap context latents for cond slots [0, N)
            for (int b = 0; b < N; b++) {
                for (int t = 0; t < T; t++) {
                    memcpy(&input_buf[(size_t) b * T * in_ch + (size_t) t * in_ch],
                           &context_switch[(size_t) b * T * ctx_ch + (size_t) t * ctx_ch], ctx_ch * sizeof(float));
                }
                // Batched CFG: uncond slot mirrors cond context
                if (batch_cfg) {
                    memcpy(&input_buf[(size_t) (N + b) * T * in_ch], &input_buf[(size_t) b * T * in_ch],
                           (size_t) T * in_ch * sizeof(float));
                }
            }
            // Swap encoder hidden states to text2music-encoded version.
            // Only cond slots [0, N) are updated; uncond slots [N, 2N) keep null.
            if (enc_switch) {
                memcpy(enc_buf.data(), enc_switch, (size_t) H_enc * enc_S * N * sizeof(float));
                if (dit_graph.direct) {
                    ggml_backend_tensor_set(t_enc, enc_buf.data(), 0, enc_buf.size() * sizeof(float));
                    enc_is_null = false;
                }

                // Update cross-attention mask for text2music encoder lengths
                if (t_ca_mask && real_enc_S_switch) {
                    for (int b = 0; b < N; b++) {
                        int re = real_enc_S_switch[b];
                        for (int qi = 0; qi < S; qi++) {
                            for (int ki = 0; ki < enc_S; ki++) {
                                float v = (ki < re) ? 0.0f : -INFINITY;
                                ca_data[(size_t) b * enc_S * S + (size_t) qi * enc_S + ki] = ggml_fp32_to_fp16(v);
                            }
                        }
                        if (batch_cfg) {
                            memcpy(&ca_data[(size_t) (N + b) * enc_S * S], &ca_data[(size_t) b * enc_S * S],
                                   (size_t) enc_S * S * sizeof(uint16_t));
                        }
                    }
                    if (dit_graph.direct) {
                        ggml_backend_tensor_set(t_ca_mask, ca_data.data(), 0, ca_data.size() * sizeof(uint16_t));
                    }
                }
            }
            fprintf(stderr, "[DiT] Cover: switched to non-cover context at step %d/%d\n", step, num_steps);
        }

        // Set timestep (changes each step)
        if (t_t) {
            ggml_backend_tensor_set(t_t, &t_curr, 0, sizeof(float));
        }
        if (t_tr) {
            ggml_backend_tensor_set(t_tr, &t_curr, 0, sizeof(float));
        }

        // Re-upload enc_hidden only if scheduler fallback or after 2-pass CFG swapped it to null
        if (!dit_graph.direct || enc_is_null) {
            ggml_backend_tensor_set(t_enc, enc_buf.data(), 0, enc_buf.size() * sizeof(float));
            enc_is_null = false;
        }
        upload_resident_for_sched();

        // Update xt portion of input: [in_ch, T, N_graph] (context_latents pre-filled)
        // Both cond and uncond slots receive the same noisy latent
        for (int b = 0; b < N; b++) {
            for (int t = 0; t < T; t++) {
                memcpy(&input_buf[(size_t) b * T * in_ch + (size_t) t * in_ch + ctx_ch],
                       &xt[(size_t) b * n_per + (size_t) t * Oc], Oc * sizeof(float));
            }
            if (batch_cfg) {
                for (int t = 0; t < T; t++) {
                    memcpy(&input_buf[(size_t) (N + b) * T * in_ch + (size_t) t * in_ch + ctx_ch],
                           &xt[(size_t) b * n_per + (size_t) t * Oc], Oc * sizeof(float));
                }
            }
        }
        ggml_backend_tensor_set(t_input, input_buf.data(), 0, input_buf.size() * sizeof(float));

        // Conditional forward pass
        static_graph_compute(&dit_graph, model->backend, model->sched, gf);

        // dump intermediate tensors on step 0 (sample 0 only for batch)
        if (step == 0 && dbg && dbg->enabled) {
            auto dump_named = [&](const char * name) {
                struct ggml_tensor * t = ggml_graph_get_tensor(gf, name);
                if (t) {
                    int64_t            n0           = t->ne[0];
                    int64_t            n1           = t->ne[1];
                    int64_t            sample_elems = n0 * n1;
                    std::vector<float> buf((size_t) sample_elems);
                    ggml_backend_tensor_get(t, buf.data(), 0, (size_t) sample_elems * sizeof(float));
                    if (n1 <= 1) {
                        debug_dump_1d(dbg, name, buf.data(), (int) n0);
                    } else {
                        debug_dump_2d(dbg, name, buf.data(), (int) n0, (int) n1);
                    }
                }
            };
            dump_named("tproj");
            dump_named("temb");
            dump_named("temb_t");
            dump_named("temb_r");
            dump_named("sinusoidal_t");
            dump_named("sinusoidal_r");
            dump_named("temb_lin1_t");
            dump_named("temb_lin1_r");
            dump_named("hidden_after_proj_in");
            dump_named("input_latents");
            dump_named("enc_after_cond_emb");
            dump_named("layer0_sa_input");
            dump_named("layer0_q_after_rope");
            dump_named("layer0_k_after_rope");
            dump_named("layer0_sa_output");
            dump_named("layer0_attn_out");
            dump_named("layer0_after_self_attn");
            dump_named("layer0_after_cross_attn");
            dump_named("hidden_after_layer0");
            dump_named("hidden_after_layer6");
            dump_named("hidden_after_layer12");
            dump_named("hidden_after_layer18");
            char last_layer_name[64];
            snprintf(last_layer_name, sizeof(last_layer_name), "hidden_after_layer%d", c.n_layers - 1);
            dump_named(last_layer_name);
        }

        const bool apply_cfg = do_cfg && t_curr >= cfg_interval_start && t_curr <= cfg_interval_end;

        // Read velocity output and apply CFG
        if (batch_cfg) {
            // Output is [Oc, T, 2N]: first N = conditional, last N = unconditional
            ggml_backend_tensor_get(t_output, full_output.data(), 0, full_output.size() * sizeof(float));
            memcpy(vt_cond.data(), full_output.data(), (size_t) n_total * sizeof(float));
            memcpy(vt_uncond.data(), full_output.data() + n_total, (size_t) n_total * sizeof(float));

            if (dbg && dbg->enabled) {
                char name[64];
                snprintf(name, sizeof(name), "dit_step%d_vt_cond", step);
                debug_dump_2d(dbg, name, vt_cond.data(), T, Oc);
                snprintf(name, sizeof(name), "dit_step%d_vt_uncond", step);
                debug_dump_2d(dbg, name, vt_uncond.data(), T, Oc);
            }

            for (int b = 0; b < N; b++) {
                if (apply_cfg) {
                    apg_forward(vt_cond.data() + (size_t) b * n_per, vt_uncond.data() + (size_t) b * n_per,
                                guidance_scale, apg_mbufs[b], vt.data() + (size_t) b * n_per, Oc, T);
                } else {
                    memcpy(vt.data() + (size_t) b * n_per, vt_cond.data() + (size_t) b * n_per,
                           (size_t) n_per * sizeof(float));
                }
            }
        } else if (do_cfg) {
            // 2-pass: conditional output already computed, read it
            ggml_backend_tensor_get(t_output, vt_cond.data(), 0, (size_t) n_total * sizeof(float));

            if (dbg && dbg->enabled) {
                char name[64];
                snprintf(name, sizeof(name), "dit_step%d_vt_cond", step);
                debug_dump_2d(dbg, name, vt_cond.data(), T, Oc);
            }

            if (apply_cfg || (dbg && dbg->enabled)) {
                // Unconditional pass: swap enc to null, re-upload non-resident inputs
                ggml_backend_tensor_set(t_enc, null_enc_buf.data(), 0, null_enc_buf.size() * sizeof(float));
                enc_is_null = true;
                ggml_backend_tensor_set(t_input, input_buf.data(), 0, (size_t) in_ch * T * N * sizeof(float));
                if (t_t) {
                    ggml_backend_tensor_set(t_t, &t_curr, 0, sizeof(float));
                }
                if (t_tr) {
                    ggml_backend_tensor_set(t_tr, &t_curr, 0, sizeof(float));
                }
                upload_resident_for_sched();

                static_graph_compute(&dit_graph, model->backend, model->sched, gf);
                ggml_backend_tensor_get(t_output, vt_uncond.data(), 0, (size_t) n_total * sizeof(float));

                if (dbg && dbg->enabled) {
                    char name[64];
                    snprintf(name, sizeof(name), "dit_step%d_vt_uncond", step);
                    debug_dump_2d(dbg, name, vt_uncond.data(), T, Oc);
                }
            }

            for (int b = 0; b < N; b++) {
                if (apply_cfg) {
                    apg_forward(vt_cond.data() + (size_t) b * n_per, vt_uncond.data() + (size_t) b * n_per,
                                guidance_scale, apg_mbufs[b], vt.data() + (size_t) b * n_per, Oc, T);
                } else {
                    memcpy(vt.data() + (size_t) b * n_per, vt_cond.data() + (size_t) b * n_per,
                           (size_t) n_per * sizeof(float));
                }
            }
        } else {
            // read velocity output: [Oc, T, N]
            ggml_backend_tensor_get(t_output, vt.data(), 0, (size_t) n_total * sizeof(float));
        }

        if (velocity_norm_threshold > 0.0f) {
            for (int b = 0; b < N; ++b) {
                float norm_squared = 0.0f;
                for (int i = 0; i < n_per; ++i) {
                    const float value = vt[(size_t) b * n_per + i];
                    norm_squared += value * value;
                }
                const float norm = std::sqrt(norm_squared);
                if (norm > velocity_norm_threshold) {
                    const float scale = velocity_norm_threshold / norm;
                    for (int i = 0; i < n_per; ++i) {
                        vt[(size_t) b * n_per + i] *= scale;
                    }
                }
            }
        }

        if (velocity_ema_factor > 0.0f && step > 0) {
            const float current_weight = 1.0f - velocity_ema_factor;
            for (int i = 0; i < n_total; ++i) {
                vt[i] = current_weight * vt[i] + velocity_ema_factor * previous_vt[i];
            }
        }
        if (velocity_ema_factor > 0.0f) {
            previous_vt = vt;
        }

        if (dbg && dbg->enabled) {
            char name[64];
            snprintf(name, sizeof(name), "dit_step%d_vt", step);
            debug_dump_2d(dbg, name, vt.data(), T, Oc);
        }

        // step update (all N samples)
        if (step == num_steps - 1) {
            // Final step: predict x0 directly from the velocity field.
            for (int i = 0; i < n_total; i++) {
                output[i] = xt[i] - vt[i] * t_curr;
            }
        } else {
            float t_next = schedule[step + 1];

            // Stash pre-step state for DCW x0 estimate (matches upstream: denoised = xt - vt * t_curr)
            if (dcw_active) {
                memcpy(dcw_xt_prev.data(), xt.data(), (size_t) n_total * sizeof(float));
                memcpy(dcw_vt_prev.data(), vt.data(), (size_t) n_total * sizeof(float));
            }

            // Modular solver dispatch. The solver mutates xt in place.
            solver_state.step_index = step;
            SolverModelFn model_fn;
            if (use_heun) {
                model_fn = [&](const float * x_eval, float t_eval) {
                    evaluate_velocity(x_eval, t_eval, step + 1, heun_eval_buf);
                    memcpy(solver_vt.data(), heun_eval_buf.data(), (size_t) n_total * sizeof(float));
                };
            }
            solver_info->step_fn(xt.data(), vt.data(), t_curr, t_next, n_total, solver_state, model_fn,
                                 use_heun ? solver_vt.data() : vt.data());
            if (use_heun) {
                memcpy(vt.data(), solver_vt.data(), (size_t) n_total * sizeof(float));
                fprintf(stderr, "[DiT] Heun corrector step %d/%d\n", step + 1, num_steps);
            }

            // DCW: Differential Correction in Wavelet domain (CVPR 2026).
            // Matches upstream dcw_correction.py: no 20/num_steps multiplier, and
            // denoised = xt_before_step - vt_before_step * t_curr.
            if (dcw_active) {
                bool is_low    = (strcmp(dcw_mode, "low") == 0);
                bool is_high   = (strcmp(dcw_mode, "high") == 0);
                bool is_double = (strcmp(dcw_mode, "double") == 0);
                bool is_pix    = (strcmp(dcw_mode, "pix") == 0);
                if (!is_low && !is_high && !is_double && !is_pix) {
                    is_low = true;
                }
                float s_low      = t_curr * dcw_scaler;
                float s_high     = (1.0f - t_curr) * dcw_scaler;
                float s_double_h = (1.0f - t_curr) * dcw_high_scaler;
                float s_pix      = dcw_scaler;
                for (int b = 0; b < N; b++) {
                    const float * xt_prev_b = dcw_xt_prev.data() + (size_t) b * n_per;
                    const float * vt_prev_b = dcw_vt_prev.data() + (size_t) b * n_per;
                    for (int i = 0; i < n_per; i++) {
                        dcw_denoised[i] = xt_prev_b[i] - vt_prev_b[i] * t_curr;
                    }
                    float * xt_bw = xt.data() + (size_t) b * n_per;
                    if (is_low) {
                        dcw_haar_low_inplace(xt_bw, dcw_denoised.data(), T, Oc, s_low, dcw_tmp_xL.data(),
                                             dcw_tmp_xH.data(), dcw_tmp_yL.data(), dcw_tmp_yH.data());
                    } else if (is_high) {
                        dcw_haar_high_inplace(xt_bw, dcw_denoised.data(), T, Oc, s_high, dcw_tmp_xL.data(),
                                              dcw_tmp_xH.data(), dcw_tmp_yL.data(), dcw_tmp_yH.data());
                    } else if (is_double) {
                        dcw_haar_double_inplace(xt_bw, dcw_denoised.data(), T, Oc, s_low, s_double_h,
                                                dcw_tmp_xL.data(), dcw_tmp_xH.data(), dcw_tmp_yL.data(),
                                                dcw_tmp_yH.data());
                    } else {
                        dcw_pix_inplace(xt_bw, dcw_denoised.data(), T, Oc, s_pix);
                    }
                }
                fprintf(stderr, "[DiT] DCW step %d/%d mode=%s (t_curr=%.3f)\n", step + 1, num_steps, dcw_mode, t_curr);
            }

            if (repaint_source_latents && repaint_source_T > 0 && step < repaint_injection_steps) {
                for (int b = 0; b < N; ++b) {
                    for (int t = 0; t < T; ++t) {
                        if (t >= repaint_t0 && t < repaint_t1) {
                            continue;
                        }
                        const int     source_t     = std::min(t, repaint_source_T - 1);
                        const float * source       = repaint_source_latents + (size_t) source_t * Oc;
                        const float * source_noise = noise + (size_t) b * n_per + (size_t) t * Oc;
                        float *       target       = xt.data() + (size_t) b * n_per + (size_t) t * Oc;
                        for (int channel = 0; channel < Oc; ++channel) {
                            target[channel] = t_next * source_noise[channel] + (1.0f - t_next) * source[channel];
                        }
                    }
                }
            }
        }

        // debug dump (sample 0 only)
        if (dbg && dbg->enabled) {
            char name[64];
            if (step == num_steps - 1) {
                snprintf(name, sizeof(name), "dit_x0");
                debug_dump_2d(dbg, name, output, T, Oc);
            } else {
                snprintf(name, sizeof(name), "dit_step%d_xt", step);
                debug_dump_2d(dbg, name, xt.data(), T, Oc);
            }
        }

        fprintf(stderr, "[DiT] Step %d/%d t=%.3f\n", step + 1, num_steps, t_curr);
    }

    // Batch diagnostic: report per-sample stats to catch corruption
    if (N >= 2) {
        for (int b = 0; b < N; b++) {
            const float * s  = output + (size_t) b * n_per;
            float         mn = s[0], mx = s[0], sum = 0.0f;
            int           n_nan = 0;
            for (int i = 0; i < n_per; i++) {
                float v = s[i];
                if (v != v) {
                    n_nan++;
                    continue;
                }
                if (v < mn) {
                    mn = v;
                }
                if (v > mx) {
                    mx = v;
                }
                sum += v;
            }
            fprintf(stderr, "[DiT] Batch%d output: min=%.4f max=%.4f mean=%.6f nan=%d\n", b, mn, mx,
                    sum / (float) n_per, n_nan);
        }
    }

    static_graph_release(&dit_graph, model->sched);
    ggml_free(ctx);
    return 0;
}
