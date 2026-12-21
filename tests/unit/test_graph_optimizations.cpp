#include "audio-resample.h"
#include "dit-graph.h"
#include "ggml-cpu.h"
#include "gguf-weights.h"
#include "gguf.h"
#include "graph-arena.h"
#include "profile.h"
#include "qwen3-lm.h"
#include "sampling.h"
#include "static-graph.h"
#include "vae-enc.h"
#include "vae.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

bool fail(const std::string& msg) {
    std::cerr << "FAIL: " << msg << '\n';
    return false;
}

bool test_static_graph_and_set_rows_padded_kv() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) {
        return fail("ggml_backend_cpu_init returned null");
    }

    constexpr int D = 8;
    constexpr int max_seq = 512;
    constexpr int Nkv = 2;
    constexpr int n_sets = 2;
    constexpr int n_kv_pad = 256;

    // Allocate 4D F16 KV cache [D, max_seq, Nkv, n_sets]
    size_t kv_ctx_size = ggml_tensor_overhead() * 16 + 1024;
    ggml_init_params kvp{kv_ctx_size, nullptr, true};
    ggml_context* kv_ctx = ggml_init(kvp);
    ggml_tensor* kv_k4 = ggml_new_tensor_4d(kv_ctx, GGML_TYPE_F16, D, max_seq, Nkv, n_sets);
    ggml_tensor* kv_v4 = ggml_new_tensor_4d(kv_ctx, GGML_TYPE_F16, D, max_seq, Nkv, n_sets);
    ggml_backend_buffer_t kv_buf = ggml_backend_alloc_ctx_tensors(kv_ctx, cpu);
    if (!kv_buf) {
        ggml_free(kv_ctx);
        ggml_backend_free(cpu);
        return fail("failed to allocate KV buffer");
    }
    ggml_backend_buffer_clear(kv_buf, 0);

    // Build a single static graph updating both sets (N=2) via 4D flattened ggml_set_rows
    // and computing masked dot-product attention over a 256-padded KV window.
    GraphArena arena{};
    if (!graph_arena_init(&arena, 512)) {
        ggml_backend_buffer_free(kv_buf);
        ggml_free(kv_ctx);
        ggml_backend_free(cpu);
        return fail("graph_arena_init failed");
    }

    ggml_context* gctx = graph_arena_begin(&arena);
    ggml_tensor* k_in = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, D, 1, Nkv, n_sets);
    ggml_set_input(k_in);
    ggml_tensor* v_in = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, D, 1, Nkv, n_sets);
    ggml_set_input(v_in);
    ggml_tensor* q_in = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, D, 1, Nkv, n_sets);
    ggml_set_input(q_in);
    ggml_tensor* kv_rows = ggml_new_tensor_1d(gctx, GGML_TYPE_I64, Nkv * n_sets);
    ggml_set_input(kv_rows);
    ggml_tensor* mask = ggml_new_tensor_4d(gctx, GGML_TYPE_F16, n_kv_pad, 1, 1, n_sets);
    ggml_set_input(mask);

    ggml_tensor* kv_k_flat = ggml_reshape_2d(gctx, kv_k4, D, (int64_t) max_seq * Nkv * n_sets);
    ggml_tensor* kv_v_flat = ggml_reshape_2d(gctx, kv_v4, D, (int64_t) max_seq * Nkv * n_sets);
    ggml_tensor* k_rows_src = ggml_reshape_2d(gctx, k_in, D, Nkv * n_sets);
    ggml_tensor* v_rows_src = ggml_reshape_2d(gctx, v_in, D, Nkv * n_sets);
    ggml_tensor* k_wr = ggml_set_rows(gctx, kv_k_flat, k_rows_src, kv_rows);
    ggml_tensor* v_wr = ggml_set_rows(gctx, kv_v_flat, v_rows_src, kv_rows);

    ggml_tensor* k_pad = ggml_view_4d(gctx, kv_k4, D, n_kv_pad, Nkv, n_sets,
                                      kv_k4->nb[1], kv_k4->nb[2], kv_k4->nb[3], 0);
    ggml_tensor* v_pad = ggml_view_4d(gctx, kv_v4, D, n_kv_pad, Nkv, n_sets,
                                      kv_v4->nb[1], kv_v4->nb[2], kv_v4->nb[3], 0);

    float scale = 1.0f / std::sqrt((float) D);
    ggml_tensor* scores = ggml_mul_mat(gctx, k_pad, q_in);  // [n_kv_pad, 1, Nkv, n_sets]
    scores = ggml_scale(gctx, scores, scale);
    scores = ggml_soft_max_ext(gctx, scores, mask, 1.0f, 0.0f);
    ggml_tensor* v_t = ggml_cont(gctx, ggml_transpose(gctx, v_pad));
    ggml_tensor* out = ggml_mul_mat(gctx, v_t, scores);     // [D, 1, Nkv, n_sets]
    ggml_set_output(out);

    ggml_cgraph* gf = ggml_new_graph_custom(gctx, 512, false);
    ggml_build_forward_expand(gf, k_wr);
    ggml_build_forward_expand(gf, v_wr);
    ggml_build_forward_expand(gf, out);

    StaticGraph sg{};
    if (!static_graph_alloc(&sg, cpu, nullptr, gf)) {
        graph_arena_free(&arena);
        ggml_backend_buffer_free(kv_buf);
        ggml_free(kv_ctx);
        ggml_backend_free(cpu);
        return fail("static_graph_alloc failed on CPU backend");
    }

    // Reference storage for 5 sequential replay steps on the SAME StaticGraph!
    std::vector<float> ref_k(n_sets * Nkv * 5 * D, 0.0f);
    std::vector<float> ref_v(n_sets * Nkv * 5 * D, 0.0f);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    const uint16_t f16_zero = ggml_fp32_to_fp16(0.0f);
    const uint16_t f16_ninf = ggml_fp32_to_fp16(-INFINITY);

    for (int step = 0; step < 5; ++step) {
        std::vector<float> k_step(D * Nkv * n_sets);
        std::vector<float> v_step(D * Nkv * n_sets);
        std::vector<float> q_step(D * Nkv * n_sets);
        for (int b = 0; b < n_sets; ++b) {
            for (int h = 0; h < Nkv; ++h) {
                for (int d = 0; d < D; ++d) {
                    int idx = (b * Nkv + h) * D + d;
                    k_step[idx] = dist(rng);
                    v_step[idx] = dist(rng);
                    q_step[idx] = dist(rng);
                    ref_k[((b * Nkv + h) * 5 + step) * D + d] = k_step[idx];
                    ref_v[((b * Nkv + h) * 5 + step) * D + d] = v_step[idx];
                }
            }
        }

        // Write set 0 at position `step`, set 1 at position `step + 2` (different offsets!)
        int pos[n_sets] = {step, step + 2};
        std::vector<int64_t> rows(Nkv * n_sets);
        std::vector<uint16_t> mask_data(n_kv_pad * n_sets, f16_ninf);
        for (int b = 0; b < n_sets; ++b) {
            for (int h = 0; h < Nkv; ++h) {
                rows[b * Nkv + h] = (int64_t) b * Nkv * max_seq + (int64_t) h * max_seq + pos[b];
            }
            int start_p = (b == 0) ? 0 : 2;
            int end_p = pos[b] + 1;
            for (int j = start_p; j < end_p; ++j) {
                mask_data[b * n_kv_pad + j] = f16_zero;
            }
        }

        ggml_backend_tensor_set(k_in, k_step.data(), 0, k_step.size() * sizeof(float));
        ggml_backend_tensor_set(v_in, v_step.data(), 0, v_step.size() * sizeof(float));
        ggml_backend_tensor_set(q_in, q_step.data(), 0, q_step.size() * sizeof(float));
        ggml_backend_tensor_set(kv_rows, rows.data(), 0, rows.size() * sizeof(int64_t));
        ggml_backend_tensor_set(mask, mask_data.data(), 0, mask_data.size() * sizeof(uint16_t));

        static_graph_compute(&sg, cpu, nullptr, gf);

        std::vector<float> got(D * Nkv * n_sets);
        ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));

        // Verify against pure FP32 unpadded attention reference
        float max_diff = 0.0f;
        for (int b = 0; b < n_sets; ++b) {
            for (int h = 0; h < Nkv; ++h) {
                std::vector<float> logits(step + 1);
                float max_l = -1e30f;
                for (int t = 0; t <= step; ++t) {
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        dot += q_step[(b * Nkv + h) * D + d] * ref_k[((b * Nkv + h) * 5 + t) * D + d];
                    }
                    logits[t] = dot * scale;
                    if (logits[t] > max_l) max_l = logits[t];
                }
                float sum_e = 0.0f;
                for (int t = 0; t <= step; ++t) {
                    logits[t] = std::exp(logits[t] - max_l);
                    sum_e += logits[t];
                }
                for (int d = 0; d < D; ++d) {
                    float expected = 0.0f;
                    for (int t = 0; t <= step; ++t) {
                        expected += (logits[t] / sum_e) * ref_v[((b * Nkv + h) * 5 + t) * D + d];
                    }
                    float diff = std::abs(got[(b * Nkv + h) * D + d] - expected);
                    if (diff > max_diff) max_diff = diff;
                }
            }
        }
        if (max_diff > 2e-3f) {
            static_graph_release(&sg, nullptr);
            graph_arena_free(&arena);
            ggml_backend_buffer_free(kv_buf);
            ggml_free(kv_ctx);
            ggml_backend_free(cpu);
            return fail("padded KV static graph attention mismatch: max_diff=" + std::to_string(max_diff));
        }
    }

    static_graph_release(&sg, nullptr);
    graph_arena_free(&arena);
    ggml_backend_buffer_free(kv_buf);
    ggml_free(kv_ctx);
    ggml_backend_free(cpu);
    return true;
}

bool test_resident_constant_preserved_across_replays() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) return fail("ggml_backend_cpu_init returned null");

    GraphArena arena{};
    if (!graph_arena_init(&arena, 128)) {
        ggml_backend_free(cpu);
        return fail("graph_arena_init failed");
    }

    ggml_context* ctx = graph_arena_begin(&arena);
    ggml_tensor* c_in = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 32);
    ggml_set_input(c_in);
    ggml_set_output(c_in);  // Resident constant across StaticGraph replays

    ggml_tensor* x_in = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 32);
    ggml_set_input(x_in);

    ggml_tensor* h = ggml_add(ctx, x_in, c_in);
    h = ggml_scale(ctx, h, 2.0f);
    ggml_tensor* y = ggml_add(ctx, h, c_in);
    ggml_set_output(y);

    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 128, false);
    ggml_build_forward_expand(gf, y);

    StaticGraph sg{};
    if (!static_graph_alloc(&sg, cpu, nullptr, gf)) {
        graph_arena_free(&arena);
        ggml_backend_free(cpu);
        return fail("static_graph_alloc failed");
    }

    std::vector<float> c_vals(32);
    for (int i = 0; i < 32; ++i) c_vals[i] = 1.5f + 0.25f * i;
    ggml_backend_tensor_set(c_in, c_vals.data(), 0, c_vals.size() * sizeof(float));

    for (int step = 0; step < 4; ++step) {
        std::vector<float> x_vals(32, (float) (step + 1));
        ggml_backend_tensor_set(x_in, x_vals.data(), 0, x_vals.size() * sizeof(float));
        static_graph_compute(&sg, cpu, nullptr, gf);

        std::vector<float> y_vals(32);
        ggml_backend_tensor_get(y, y_vals.data(), 0, y_vals.size() * sizeof(float));
        for (int i = 0; i < 32; ++i) {
            float expected = 2.0f * (x_vals[i] + c_vals[i]) + c_vals[i];
            if (std::abs(y_vals[i] - expected) > 1e-5f) {
                static_graph_release(&sg, nullptr);
                graph_arena_free(&arena);
                ggml_backend_free(cpu);
                return fail("resident constant was corrupted across StaticGraph replays");
            }
        }
    }

    static_graph_release(&sg, nullptr);
    graph_arena_free(&arena);
    ggml_backend_free(cpu);
    return true;
}

bool test_dit_graph_debug_outputs_and_mask_elision() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) return fail("ggml_backend_cpu_init returned null");

    // Tiny synthetic 1-layer DiT on CPU to test release debug-output stripping & mask elision
    DiTGGML dit{};
    dit.cfg.hidden_size = 16;
    dit.cfg.intermediate_size = 32;
    dit.cfg.n_heads = 2;
    dit.cfg.n_kv_heads = 2;
    dit.cfg.head_dim = 8;
    dit.cfg.n_layers = 1;
    dit.cfg.in_channels = 16;   // 8 latents + 8 context
    dit.cfg.out_channels = 8;
    dit.cfg.patch_size = 2;
    dit.cfg.sliding_window = 4;
    dit.cfg.rope_theta = 10000.0f;
    dit.cfg.rms_norm_eps = 1e-6f;
    dit.backend = cpu;
    dit.cpu_backend = cpu;
    dit.use_flash_attn = false;

    const int H = dit.cfg.hidden_size;
    const int I = dit.cfg.intermediate_size;
    const int P = dit.cfg.patch_size;
    const int Cin = dit.cfg.in_channels;
    const int Cout = dit.cfg.out_channels;

    wctx_init(&dit.wctx, 64);
    auto make_w = [&](int64_t ne0, int64_t ne1 = 0) -> ggml_tensor* {
        if (ne1 > 0) {
            return ggml_new_tensor_2d(dit.wctx.ctx, GGML_TYPE_F32, ne0, ne1);
        }
        return ggml_new_tensor_1d(dit.wctx.ctx, GGML_TYPE_F32, ne0);
    };

    dit.proj_in_w = make_w(Cin * P, H);
    dit.proj_in_b = make_w(H);
    dit.proj_out_w = make_w(H, Cout * P);
    dit.proj_out_b = make_w(Cout * P);
    dit.scalar_one = make_w(1);

    dit.time_embed.linear_1_w = make_w(256, H);
    dit.time_embed.linear_1_b = make_w(H);
    dit.time_embed.linear_2_w = make_w(H, H);
    dit.time_embed.linear_2_b = make_w(H);
    dit.time_embed.time_proj_w = make_w(H, 6 * H);
    dit.time_embed.time_proj_b = make_w(6 * H);

    dit.time_embed_r.linear_1_w = make_w(256, H);
    dit.time_embed_r.linear_1_b = make_w(H);
    dit.time_embed_r.linear_2_w = make_w(H, H);
    dit.time_embed_r.linear_2_b = make_w(H);
    dit.time_embed_r.time_proj_w = make_w(H, 6 * H);
    dit.time_embed_r.time_proj_b = make_w(6 * H);

    dit.cond_emb_w = make_w(H, H);
    dit.cond_emb_b = make_w(H);
    dit.norm_out = make_w(H);
    dit.out_scale_shift = make_w(H, 2);

    DiTGGMLLayer& ly = dit.layers[0];
    ly.layer_type = 1;  // full attention (exercises sa_mask_pad!)
    ly.scale_shift_table = make_w(H, 6);
    ly.self_attn_norm = make_w(H);
    ly.sa_q_proj = make_w(H, H);
    ly.sa_k_proj = make_w(H, H);
    ly.sa_v_proj = make_w(H, H);
    ly.sa_o_proj = make_w(H, H);
    ly.sa_q_norm = make_w(dit.cfg.head_dim);
    ly.sa_k_norm = make_w(dit.cfg.head_dim);
    ly.cross_attn_norm = make_w(H);
    ly.ca_q_proj = make_w(H, H);
    ly.ca_k_proj = make_w(H, H);
    ly.ca_v_proj = make_w(H, H);
    ly.ca_o_proj = make_w(H, H);
    ly.ca_q_norm = make_w(dit.cfg.head_dim);
    ly.ca_k_norm = make_w(dit.cfg.head_dim);
    ly.mlp_norm = make_w(H);
    ly.gate_proj = make_w(H, I);
    ly.up_proj = make_w(H, I);
    ly.down_proj = make_w(I, H);

    if (!wctx_alloc(&dit.wctx, cpu)) {
        wctx_free(&dit.wctx);
        ggml_backend_free(cpu);
        return fail("wctx_alloc failed for synthetic DiT");
    }

    // Deterministic non-zero weights
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> wdist(-0.1f, 0.1f);
    for (ggml_tensor* t = ggml_get_first_tensor(dit.wctx.ctx); t; t = ggml_get_next_tensor(dit.wctx.ctx, t)) {
        std::vector<float> vals((size_t) ggml_nelements(t));
        for (float& v : vals) v = (t == dit.scalar_one) ? 1.0f : wdist(rng);
        ggml_backend_tensor_set(t, vals.data(), 0, vals.size() * sizeof(float));
    }

    const int T = 8;
    const int S = T / P;
    const int enc_S = 4;
    const int N = 1;

    auto run_dit = [&](bool use_masks, std::vector<float>& out_vals, bool& intermediate_is_output) -> bool {
        GraphArena arena{};
        if (!graph_arena_init(&arena, 8192)) return false;
        ggml_context* gctx = graph_arena_begin(&arena);
        ggml_tensor* p_in = nullptr;
        ggml_tensor* p_out = nullptr;
        ggml_cgraph* gf = dit_ggml_build_graph(&dit, gctx, T, enc_S, N, &p_in, &p_out, use_masks, use_masks);
        if (!gf || !p_in || !p_out) {
            graph_arena_free(&arena);
            return false;
        }
        // In release mode (ACESTEP_DEBUG_DUMPS_ENABLED == 0), debug intermediates must not be
        // named/marked as graph outputs; only resident inputs and final "velocity" carry OUTPUT.
        int n_unexpected_outputs = 0;
        for (int idx = 0; idx < ggml_graph_n_nodes(gf); ++idx) {
            ggml_tensor* node = ggml_graph_node(gf, idx);
            if ((node->flags & GGML_TENSOR_FLAG_OUTPUT) && node != p_out && node != p_out->view_src &&
                !(node->flags & GGML_TENSOR_FLAG_INPUT)) {
                ++n_unexpected_outputs;
            }
        }
        intermediate_is_output = (n_unexpected_outputs > 0);
        if (!use_masks) {
            if (ggml_get_tensor(gctx, "sa_mask_pad") != nullptr ||
                ggml_get_tensor(gctx, "ca_mask") != nullptr) {
                graph_arena_free(&arena);
                return false;
            }
        }

        StaticGraph sg{};
        if (!static_graph_alloc(&sg, cpu, nullptr, gf)) {
            graph_arena_free(&arena);
            return false;
        }

        std::vector<float> x_in(T * Cin, 0.25f);
        std::vector<float> enc_in(enc_S * H, 0.15f);
        float t_scalar = 0.5f;
        float tr_scalar = 0.5f;
        std::vector<int32_t> pos(S);
        for (int i = 0; i < S; ++i) pos[i] = i;

        ggml_backend_tensor_set(p_in, x_in.data(), 0, x_in.size() * sizeof(float));
        ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "enc_hidden"), enc_in.data(), 0, enc_in.size() * sizeof(float));
        ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "t"), &t_scalar, 0, sizeof(float));
        ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "t_r"), &tr_scalar, 0, sizeof(float));
        ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "positions"), pos.data(), 0, pos.size() * sizeof(int32_t));
        if (ggml_tensor* sw = ggml_graph_get_tensor(gf, "sa_mask_sw")) {
            std::vector<uint16_t> z_sw(S * S, ggml_fp32_to_fp16(0.0f));
            ggml_backend_tensor_set(sw, z_sw.data(), 0, z_sw.size() * sizeof(uint16_t));
        }
        if (use_masks) {
            std::vector<uint16_t> z_sa(S * S, ggml_fp32_to_fp16(0.0f));
            std::vector<uint16_t> z_ca(enc_S * S, ggml_fp32_to_fp16(0.0f));
            ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "sa_mask_pad"), z_sa.data(), 0, z_sa.size() * sizeof(uint16_t));
            ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "ca_mask"), z_ca.data(), 0, z_ca.size() * sizeof(uint16_t));
        }

        static_graph_compute(&sg, cpu, nullptr, gf);
        out_vals.resize((size_t) ggml_nelements(p_out));
        ggml_backend_tensor_get(p_out, out_vals.data(), 0, out_vals.size() * sizeof(float));

        static_graph_release(&sg, nullptr);
        graph_arena_free(&arena);
        return true;
    };

    std::vector<float> out_masked, out_unmasked;
    bool masked_interm_out = true, unmasked_interm_out = true;
    bool ok = run_dit(true, out_masked, masked_interm_out) &&
              run_dit(false, out_unmasked, unmasked_interm_out);
    wctx_free(&dit.wctx);
    ggml_backend_free(cpu);

    if (!ok) return fail("synthetic DiT graph run failed");
#if !ACESTEP_DEBUG_DUMPS_ENABLED
    if (masked_interm_out || unmasked_interm_out) {
        return fail("debug intermediate tensor was marked GGML_TENSOR_FLAG_OUTPUT in release mode");
    }
#endif
    if (out_masked.size() != out_unmasked.size() || out_masked.empty()) {
        return fail("masked vs unmasked DiT output size mismatch");
    }
    float max_diff = 0.0f;
    for (size_t i = 0; i < out_masked.size(); ++i) {
        max_diff = (std::max)(max_diff, std::abs(out_masked[i] - out_unmasked[i]));
    }
    if (max_diff > 1e-5f) {
        return fail("mask-elided DiT output diverged from all-zero masked output: max_diff=" + std::to_string(max_diff));
    }
    return true;
}

bool test_audio_resample_polyphase_sinc() {
    constexpr int sr_in = 44100;
    constexpr int sr_out = 48000;
    constexpr int n_in = 4410;  // 0.1s
    constexpr double freq = 440.0;

    std::vector<float> planar_in(n_in * 2);
    for (int i = 0; i < n_in; ++i) {
        double t = (double) i / (double) sr_in;
        planar_in[i]        = (float) std::sin(2.0 * M_PI * freq * t);
        planar_in[n_in + i] = (float) std::cos(2.0 * M_PI * freq * t);
    }

    int n_out = 0;
    float* out = audio_resample(planar_in.data(), n_in, sr_in, sr_out, 2, &n_out);
    if (!out || n_out != 4800) {
        std::free(out);
        return fail("audio_resample returned unexpected output length");
    }

    // Check interior samples away from filter edge transient
    double sum_sq_err = 0.0;
    int checked = 0;
    for (int i = 100; i < n_out - 100; ++i) {
        double t = (double) i / (double) sr_out;
        double e0 = out[i] - std::sin(2.0 * M_PI * freq * t);
        double e1 = out[n_out + i] - std::cos(2.0 * M_PI * freq * t);
        sum_sq_err += e0 * e0 + e1 * e1;
        checked += 2;
    }
    std::free(out);

    double rms_err = std::sqrt(sum_sq_err / (double) checked);
    if (rms_err > 5e-3) {
        return fail("audio_resample RMS error too high: " + std::to_string(rms_err));
    }

    // Invalid sample rate must fail gracefully
    int bad_out = 123;
    float* bad = audio_resample(planar_in.data(), n_in, 0, sr_out, 2, &bad_out);
    if (bad != nullptr || bad_out != 0) {
        std::free(bad);
        return fail("audio_resample did not reject sr_in=0");
    }
    return true;
}

bool test_sampling_and_duration_guards() {
    std::mt19937 rng(7);
    const int V = 64;
    std::vector<float> all_nan(V, std::numeric_limits<float>::quiet_NaN());
    std::vector<float> all_ninf(V, -std::numeric_limits<float>::infinity());
    int t1 = sample_top_k_p(all_nan.data(), V, 0.85f, 0.9f, 50, rng);
    int t2 = sample_top_k_p(all_ninf.data(), V, 0.85f, 0.9f, 50, rng);
    int t3 = sample_top_k_p(all_ninf.data(), V, 0.0f, 1.0f, 0, rng);
    if (t1 < 0 || t1 >= V || t2 < 0 || t2 >= V || t3 < 0 || t3 >= V) {
        return fail("sample_top_k_p returned out-of-range token on non-finite logits");
    }

    if (gf_max_duration_from_ctx_len(0) != 600 ||
        gf_max_duration_from_ctx_len(100) != 10 ||
        gf_max_duration_from_ctx_len(500) != 10 ||
        gf_max_duration_from_ctx_len(4096) != 719 ||
        gf_max_duration_from_ctx_len(8192) != 1538) {
        return fail("gf_max_duration_from_ctx_len returned unexpected duration");
    }

    // Profile sink test
    std::string captured_stage;
    double captured_ms = -1.0;
    struct State { std::string* s; double* ms; } state{&captured_stage, &captured_ms};
    acestep::detail::set_profile_sink(
        [](const char* op, double ms, void* ud) {
            auto* st = static_cast<State*>(ud);
            *st->s = op;
            *st->ms = ms;
        },
        &state);
    acestep::detail::emit_profile_sample("test.stage", 12.5);
    acestep::detail::set_profile_sink(nullptr, nullptr);
    if (captured_stage != "test.stage" || std::abs(captured_ms - 12.5) > 1e-9) {
        return fail("profile sink did not capture emitted sample");
    }
    return true;
}

bool init_synthetic_qw3lm(Qwen3LM& m, ggml_backend_t cpu, uint32_t seed) {
    std::memset(&m, 0, sizeof(m));
    m.cfg.vocab_size            = 32;
    m.cfg.hidden_size           = 16;
    m.cfg.intermediate_size     = 32;
    m.cfg.n_heads               = 2;
    m.cfg.n_kv_heads            = 2;
    m.cfg.head_dim              = 8;
    m.cfg.n_layers              = 1;
    m.cfg.rope_theta            = 10000.0f;
    m.cfg.rms_norm_eps          = 1e-6f;
    m.cfg.tie_embeddings        = true;
    m.cfg.max_seq_len           = 32;
    m.cfg.native_context_length = 32;

    m.backend        = cpu;
    m.cpu_backend    = cpu;
    m.use_flash_attn = false;
    m.clamp_fp16     = false;
    ggml_backend_t backends[1] = {cpu};
    m.sched = ggml_backend_sched_new(backends, nullptr, 1, QW3LM_GRAPH_NODES, false, true);
    if (!m.sched) return false;
    if (!graph_arena_init(&m.arena_prefill, QW3LM_GRAPH_NODES) ||
        !graph_arena_init(&m.arena_decode, QW3LM_GRAPH_NODES) ||
        !graph_arena_init(&m.arena_batch, QW3LM_GRAPH_NODES)) {
        return false;
    }

    const int H = m.cfg.hidden_size;
    const int I = m.cfg.intermediate_size;
    const int V = m.cfg.vocab_size;
    const int D = m.cfg.head_dim;

    wctx_init(&m.wctx, 32);
    auto make_w = [&](int64_t ne0, int64_t ne1 = 0) -> ggml_tensor* {
        if (ne1 > 0) return ggml_new_tensor_2d(m.wctx.ctx, GGML_TYPE_F32, ne0, ne1);
        return ggml_new_tensor_1d(m.wctx.ctx, GGML_TYPE_F32, ne0);
    };

    m.embed_tokens = make_w(H, V);
    m.final_norm   = make_w(H);
    Qwen3Layer& ly = m.layers[0];
    ly.input_layernorm     = make_w(H);
    ly.post_attn_layernorm = make_w(H);
    ly.q_proj              = make_w(H, H);
    ly.k_proj              = make_w(H, H);
    ly.v_proj              = make_w(H, H);
    ly.o_proj              = make_w(H, H);
    ly.q_norm              = make_w(D);
    ly.k_norm              = make_w(D);
    ly.gate_proj           = make_w(H, I);
    ly.up_proj             = make_w(H, I);
    ly.down_proj           = make_w(I, H);

    if (!wctx_alloc(&m.wctx, cpu)) return false;

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.15f, 0.15f);
    for (ggml_tensor* t = ggml_get_first_tensor(m.wctx.ctx); t; t = ggml_get_next_tensor(m.wctx.ctx, t)) {
        std::vector<float> vals((size_t) ggml_nelements(t));
        for (float& v : vals) v = dist(rng);
        ggml_backend_tensor_set(t, vals.data(), 0, vals.size() * sizeof(float));
    }

    if (!qw3lm_alloc_kv_cache(&m, 4)) return false;
    return m.kv_buf != nullptr;
}

void free_synthetic_qw3lm(Qwen3LM& m) {
    static_graph_release(&m.decode_graph.graph, m.sched);
    static_graph_release(&m.batch_graph.graph, m.sched);
    graph_arena_free(&m.arena_prefill);
    graph_arena_free(&m.arena_decode);
    graph_arena_free(&m.arena_batch);
    if (m.kv_buf) ggml_backend_buffer_free(m.kv_buf);
    if (m.kv_ctx) ggml_free(m.kv_ctx);
    wctx_free(&m.wctx);
    if (m.sched) ggml_backend_sched_free(m.sched);
}

bool test_qw3lm_non_contiguous_batch_and_cache_keys() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) return fail("ggml_backend_cpu_init returned null");

    Qwen3LM m_test{};
    Qwen3LM m_ref{};
    if (!init_synthetic_qw3lm(m_test, cpu, 99) || !init_synthetic_qw3lm(m_ref, cpu, 99)) {
        free_synthetic_qw3lm(m_test);
        free_synthetic_qw3lm(m_ref);
        ggml_backend_free(cpu);
        return fail("failed to initialize synthetic Qwen3LM");
    }

    const int V = m_test.cfg.vocab_size;
    std::vector<float> lgt_tmp(V);

    // Prefill 4 distinct sequences into sets 0, 1, 2, 3
    const int p0[3] = {1, 4, 7};
    const int p1[2] = {2, 5};
    const int p2[4] = {3, 6, 9, 12};
    const int p3[2] = {8, 11};
    qw3lm_forward(&m_test, p0, 3, 0, lgt_tmp.data());
    qw3lm_forward(&m_test, p1, 2, 1, lgt_tmp.data());
    qw3lm_forward(&m_test, p2, 4, 2, lgt_tmp.data());
    qw3lm_forward(&m_test, p3, 2, 3, lgt_tmp.data());

    qw3lm_forward(&m_ref, p0, 3, 0, lgt_tmp.data());
    qw3lm_forward(&m_ref, p1, 2, 1, lgt_tmp.data());
    qw3lm_forward(&m_ref, p2, 4, 2, lgt_tmp.data());
    qw3lm_forward(&m_ref, p3, 2, 3, lgt_tmp.data());

    // 1. Non-contiguous batch {0, 2}: must match independent forwards AND leave sets {1, 3} untouched!
    const int non_contig_tokens[2] = {13, 15};
    const int non_contig_sets[2]   = {0, 2};
    std::vector<float> batch_out(2 * V);
    qw3lm_forward_batch(&m_test, non_contig_tokens, non_contig_sets, 2, batch_out.data());

    std::vector<float> ref0(V), ref2(V);
    qw3lm_forward(&m_ref, &non_contig_tokens[0], 1, 0, ref0.data());
    qw3lm_forward(&m_ref, &non_contig_tokens[1], 1, 2, ref2.data());

    float max_diff = 0.0f;
    for (int i = 0; i < V; ++i) {
        max_diff = (std::max)(max_diff, std::abs(batch_out[i] - ref0[i]));
        max_diff = (std::max)(max_diff, std::abs(batch_out[V + i] - ref2[i]));
    }
    if (max_diff > 1e-4f) {
        free_synthetic_qw3lm(m_test);
        free_synthetic_qw3lm(m_ref);
        ggml_backend_free(cpu);
        return fail("non-contiguous qw3lm_forward_batch {0,2} diverged from scalar forward: " + std::to_string(max_diff));
    }

    // Verify untouched set 1 still matches reference
    const int tok1 = 17;
    std::vector<float> test1(V), ref1(V);
    qw3lm_forward(&m_test, &tok1, 1, 1, test1.data());
    qw3lm_forward(&m_ref, &tok1, 1, 1, ref1.data());
    max_diff = 0.0f;
    for (int i = 0; i < V; ++i) max_diff = (std::max)(max_diff, std::abs(test1[i] - ref1[i]));
    if (max_diff > 1e-4f) {
        free_synthetic_qw3lm(m_test);
        free_synthetic_qw3lm(m_ref);
        ggml_backend_free(cpu);
        return fail("unreferenced KV set 1 was corrupted by non-contiguous batch {0,2}: " + std::to_string(max_diff));
    }

    // 2. Compact KV slot 2 -> slot 1 (plus self-copy 0 -> 0) and run contiguous batch {0, 1}
    qw3lm_copy_kv(&m_test, 0, 0);
    qw3lm_copy_kv(&m_test, 2, 1);
    const int compact_tokens[2] = {19, 21};
    const int compact_sets[2]   = {0, 1};
    qw3lm_forward_batch(&m_test, compact_tokens, compact_sets, 2, batch_out.data());
    qw3lm_forward(&m_ref, &compact_tokens[0], 1, 0, ref0.data());
    qw3lm_forward(&m_ref, &compact_tokens[1], 1, 2, ref2.data());
    max_diff = 0.0f;
    for (int i = 0; i < V; ++i) {
        max_diff = (std::max)(max_diff, std::abs(batch_out[i] - ref0[i]));
        max_diff = (std::max)(max_diff, std::abs(batch_out[V + i] - ref2[i]));
    }
    if (max_diff > 1e-4f) {
        free_synthetic_qw3lm(m_test);
        free_synthetic_qw3lm(m_ref);
        ggml_backend_free(cpu);
        return fail("compacted KV batch {0,1} diverged from reference {0,2}: " + std::to_string(max_diff));
    }

    // 3. Cache key invalidation when clamp_fp16 toggles
    const int tok_next = 23;
    qw3lm_forward(&m_test, &tok_next, 1, 0, lgt_tmp.data());
    if (!m_test.decode_graph.built || m_test.decode_graph.key_clamp_fp16 != false) {
        free_synthetic_qw3lm(m_test);
        free_synthetic_qw3lm(m_ref);
        ggml_backend_free(cpu);
        return fail("decode_graph cache did not record initial clamp_fp16=false");
    }
    m_test.clamp_fp16 = true;
    qw3lm_forward(&m_test, &tok_next, 1, 0, lgt_tmp.data());
    qw3lm_forward_batch(&m_test, compact_tokens, compact_sets, 2, batch_out.data());
    if (!m_test.decode_graph.built || m_test.decode_graph.key_clamp_fp16 != true ||
        !m_test.batch_graph.built || m_test.batch_graph.key_clamp_fp16 != true) {
        free_synthetic_qw3lm(m_test);
        free_synthetic_qw3lm(m_ref);
        ggml_backend_free(cpu);
        return fail("LM graph caches did not invalidate and rebuild when clamp_fp16 changed");
    }

    free_synthetic_qw3lm(m_test);
    free_synthetic_qw3lm(m_ref);
    ggml_backend_free(cpu);
    return true;
}

bool test_vae_load_failure_and_q8_f32_dequant() {
    // 1. Missing GGUF must return false cleanly (must not call exit())
    VAEGGML vae{};
    VAEEncoder enc{};
    const std::string missing_path = "/nonexistent_acestep_dir/does_not_exist_vae.gguf";
    if (vae_ggml_load(&vae, missing_path.c_str())) {
        vae_ggml_free(&vae);
        return fail("vae_ggml_load unexpectedly succeeded on missing path");
    }
    if (vae_enc_load(&enc, missing_path.c_str())) {
        vae_enc_free(&enc);
        return fail("vae_enc_load unexpectedly succeeded on missing path");
    }

    // 2. Q8_0 1D tensor dequantization in gf_load_tensor_f32
    const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto tmp_path = std::filesystem::temp_directory_path() /
                          ("acestep-q8-f32-test-" + std::to_string(suffix) + ".gguf");

    constexpr int64_t N = 64;
    std::vector<float> orig(N);
    for (int64_t i = 0; i < N; ++i) {
        orig[i] = -2.0f + 4.0f * (float) i / (float) (N - 1);
    }

    ggml_init_params tp{ggml_tensor_overhead() * 4 + 4096, nullptr, false};
    ggml_context* tctx = ggml_init(tp);
    ggml_tensor* q8_t = ggml_new_tensor_1d(tctx, GGML_TYPE_Q8_0, N);
    ggml_set_name(q8_t, "norm.weight");
    const ggml_type_traits* traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
    traits->from_float_ref(orig.data(), q8_t->data, N);

    gguf_context* gctx = gguf_init_empty();
    gguf_set_val_str(gctx, "general.architecture", "acestep-lm");
    gguf_set_val_u32(gctx, "acestep-lm.context_length", 4096);
    gguf_add_tensor(gctx, q8_t);
    const std::string path_str = tmp_path.string();
    const bool wrote = gguf_write_to_file(gctx, path_str.c_str(), false);
    gguf_free(gctx);
    ggml_free(tctx);
    if (!wrote) {
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        return fail("failed to write temporary Q8_0 GGUF");
    }

    GGUFModel gf{};
    if (!gf_load(&gf, path_str.c_str())) {
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        return fail("gf_load failed on temporary Q8_0 GGUF");
    }

    // Verify native converter context length key is picked up
    const int max_dur = gf_get_max_duration(gf);
    if (max_dur != 719) {
        gf_close(&gf);
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        return fail("gf_get_max_duration did not read acestep-lm.context_length (got " + std::to_string(max_dur) + ")");
    }

    ggml_backend_t cpu = ggml_backend_cpu_init();
    WeightCtx wctx{};
    wctx_init(&wctx, 4);
    ggml_tensor* dst = gf_load_tensor_f32(&wctx, gf, "norm.weight");
    bool ok = (dst != nullptr && dst->type == GGML_TYPE_F32 && wctx_alloc(&wctx, cpu));
    if (ok) {
        std::vector<float> got(N);
        ggml_backend_tensor_get(dst, got.data(), 0, got.size() * sizeof(float));
        float max_err = 0.0f;
        for (int64_t i = 0; i < N; ++i) {
            max_err = (std::max)(max_err, std::abs(got[i] - orig[i]));
        }
        if (max_err > 0.05f) {
            ok = false;
        }
    }

    wctx_free(&wctx);
    gf_close(&gf);
    if (cpu) ggml_backend_free(cpu);
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);

    if (!ok) {
        return fail("gf_load_tensor_f32 failed to dequantize Q8_0 1D tensor to F32");
    }
    return true;
}

}  // namespace

int main() {
    if (!test_static_graph_and_set_rows_padded_kv()) return 1;
    if (!test_resident_constant_preserved_across_replays()) return 1;
    if (!test_dit_graph_debug_outputs_and_mask_elision()) return 1;
    if (!test_audio_resample_polyphase_sinc()) return 1;
    if (!test_sampling_and_duration_guards()) return 1;
    if (!test_qw3lm_non_contiguous_batch_and_cache_keys()) return 1;
    if (!test_vae_load_failure_and_q8_f32_dequant()) return 1;
    std::cout << "PASS: test_graph_optimizations\n";
    return 0;
}
