#include "dit-sampler.h"
#include "fsq-tok.h"
#include "ggml-cpu.h"
#include "metadata-fsm.h"
#include "prompt.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

bool fail(const std::string& msg) {
    std::cerr << "FAIL: " << msg << '\n';
    return false;
}

// 1. FSQ tokenizer parity with vector-quantize-pytorch>=1.27.15 ResidualFSQ
//    (soft_clamp_input_value = 1 + 1/(L-1), bound_hard_clamp = True, preserve_symmetry = True).
bool test_fsq_encode_residual_fsq_parity() {
    auto ref_code = [](float x, int L) -> int {
        const float c = 1.0f + 1.0f / static_cast<float>(L - 1);
        const float z = std::tanh(x / c) * c;
        const float clamped = std::max(-1.0f, std::min(1.0f, z));
        int code = static_cast<int>(std::floor(static_cast<float>(L - 1) * (clamped + 1.0f) / 2.0f + 0.5f));
        return std::max(0, std::min(L - 1, code));
    };

    auto ref_index = [&](const float raw[FSQ_NDIMS]) -> int {
        int idx = 0;
        int mult = 1;
        for (int d = 0; d < FSQ_NDIMS; ++d) {
            idx += ref_code(raw[d], FSQ_LEVELS[d]) * mult;
            mult *= FSQ_LEVELS[d];
        }
        return idx;
    };

    // Boundary values where raw tanh(x) diverges from soft-clamped ResidualFSQ:
    // For L=8 (c=8/7): x=1.20 -> tanh(1.2)=0.8337 (old code 6), tanh(1.2/c)*c=0.9001 (true code 7).
    // For L=5 (c=5/4): x=0.92 -> tanh(0.92)=0.7259 (old code 3), tanh(0.92/c)*c=0.7836 (true code 4).
    const float boundary_pos[FSQ_NDIMS] = {1.20f, 1.20f, 1.20f, 0.92f, 0.92f, 0.92f};
    const float boundary_neg[FSQ_NDIMS] = {-1.20f, -1.20f, -1.20f, -0.92f, -0.92f, -0.92f};
    const float zeros[FSQ_NDIMS] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const float extremes[FSQ_NDIMS] = {10.0f, -10.0f, 5.0f, -5.0f, 1.0f, -1.0f};

    // Confirm boundary_pos actually hits max bin on all 6 dims (index == 63999)
    const int got_pos = fsq_encode_index(boundary_pos);
    if (got_pos != 63999) {
        return fail("fsq_encode_index boundary_pos expected 63999, got " + std::to_string(got_pos));
    }
    const int got_neg = fsq_encode_index(boundary_neg);
    if (got_neg != 0) {
        return fail("fsq_encode_index boundary_neg expected 0, got " + std::to_string(got_neg));
    }
    if (fsq_encode_index(zeros) != ref_index(zeros)) {
        return fail("fsq_encode_index mismatch on zeros");
    }
    if (fsq_encode_index(extremes) != ref_index(extremes)) {
        return fail("fsq_encode_index mismatch on extremes");
    }

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    for (int i = 0; i < 1000; ++i) {
        float v[FSQ_NDIMS];
        for (int d = 0; d < FSQ_NDIMS; ++d) {
            v[d] = dist(rng);
        }
        const int got = fsq_encode_index(v);
        const int exp = ref_index(v);
        if (got != exp) {
            return fail("fsq_encode_index random mismatch at i=" + std::to_string(i));
        }
    }
    return true;
}

// Build a minimal byte-level BPE tokenizer covering all ASCII bytes so we can
// unit-test build_understand_prompt and MetadataFSM without a multi-GB GGUF.
BPETokenizer make_byte_bpe() {
    BPETokenizer bpe{};
    build_byte_encoder(bpe.byte2str);
    bpe.id_to_str.resize(256);
    bpe.n_vocab = 256;
    for (int b = 0; b < 256; ++b) {
        bpe.id_to_str[b] = bpe.byte2str[b];
        bpe.vocab[bpe.byte2str[b]] = b;
    }
    return bpe;
}

// 2. Understand prompt formatting (no stray newline) + MetadataFSM opening <think>\n
bool test_understand_prompt_and_metadata_fsm() {
    BPETokenizer bpe = make_byte_bpe();

    const int codes[3] = {10, 200, 3000};
    const std::vector<int> prompt = build_understand_prompt(bpe, codes, 3);

    // Locate the last audio code and verify TOKEN_IM_END immediately follows it (no stray '\n')
    const int last_code_tok = AUDIO_CODE_BASE + codes[2];
    auto it = std::find(prompt.begin(), prompt.end(), last_code_tok);
    if (it == prompt.end() || (it + 1) == prompt.end()) {
        return fail("build_understand_prompt missing last audio code");
    }
    if (*(it + 1) != TOKEN_IM_END) {
        return fail("build_understand_prompt inserted unexpected token " +
                    std::to_string(*(it + 1)) + " between audio codes and TOKEN_IM_END");
    }

    // Verify MetadataFSM starts at THINK_TAG -> THINK_NEWLINE -> BPM_NAME
    constexpr int V = TOKEN_THINK_END + 16;
    MetadataFSM fsm;
    fsm.init(bpe, V, 120);
    if (fsm.state != MetadataFSM::THINK_TAG) {
        return fail("MetadataFSM::init did not start in THINK_TAG");
    }

    auto argmax = [](const std::vector<float>& v) -> int {
        return static_cast<int>(std::distance(v.begin(), std::max_element(v.begin(), v.end())));
    };

    std::vector<float> logits(V, 0.0f);
    fsm.apply_mask(logits.data());
    if (argmax(logits) != TOKEN_THINK) {
        return fail("MetadataFSM did not whitelist TOKEN_THINK in THINK_TAG state");
    }
    fsm.update(TOKEN_THINK);
    if (fsm.state != MetadataFSM::THINK_NEWLINE) {
        return fail("MetadataFSM did not transition THINK_TAG -> THINK_NEWLINE");
    }

    std::fill(logits.begin(), logits.end(), 0.0f);
    fsm.apply_mask(logits.data());
    if (argmax(logits) != fsm.newline_tok) {
        return fail("MetadataFSM did not whitelist newline_tok in THINK_NEWLINE state");
    }
    fsm.update(fsm.newline_tok);
    if (fsm.state != MetadataFSM::BPM_NAME) {
        return fail("MetadataFSM did not transition THINK_NEWLINE -> BPM_NAME");
    }

    std::fill(logits.begin(), logits.end(), 0.0f);
    fsm.apply_mask(logits.data());
    if (argmax(logits) != fsm.bpm_name[0]) {
        return fail("MetadataFSM did not whitelist first token of bpm: in BPM_NAME state");
    }

    fsm.reset();
    if (fsm.state != MetadataFSM::THINK_TAG) {
        return fail("MetadataFSM::reset did not restore THINK_TAG");
    }

    // Verify parse_cot_and_lyrics handles <think>\n...\n</think>\nlyrics cleanly
    AcePrompt parsed{};
    const bool ok = parse_cot_and_lyrics(
        "<think>\nbpm: 112\ncaption: Warm German acoustic folk song\nduration: 30\n"
        "keyscale: G major\nlanguage: de\ntimesignature: 4\n</think>\nDie Gedanken sind frei",
        &parsed);
    if (!ok || parsed.bpm != 112 || parsed.duration != 30.0f || parsed.keyscale != "G major" ||
        parsed.vocal_language != "de" || parsed.timesignature != "4" ||
        parsed.lyrics != "Die Gedanken sind frei") {
        return fail("parse_cot_and_lyrics failed to parse <think>-wrapped CoT output");
    }

    // Verify multi-line caption stops before \ngenres: (does not swallow genres/keyscale)
    AcePrompt parsed_genres{};
    const bool ok_genres = parse_cot_and_lyrics(
        "<think>\nbpm: 115\ncaption: Dramatic folk arrangement\n  with warm strings.\n"
        "genres: Folk, Acoustic\nkeyscale: D minor\nlanguage: de\ntimesignature: 4\n</think>\nTest",
        &parsed_genres);
    if (!ok_genres || parsed_genres.caption != "Dramatic folk arrangement with warm strings." ||
        parsed_genres.keyscale != "D minor" || parsed_genres.vocal_language != "de") {
        return fail("parse_cot_and_lyrics swallowed genres/fields into caption: '" + parsed_genres.caption + "'");
    }
    return true;
}

// 2b. MetadataFSM regressions proven from local E2E runs:
//     (a) YAML space-after-colon in value prefix trees and forced injections ("bpm: 115\n")
//     (b) Merged ".\n" BPE token ending CAPTION_VALUE must trigger caption_pending_newline
//     (c) Unrecognized "genres:" line after caption must not jam caption_ending forever
//     (d) LANGUAGE_VALUE rejects invalid language "zxx" after merged ".\n" + "genres:"
//     (e) Merged ": " token after field name must not emit double space on forced value
//     (f) Direct-conditioning task predicate matches upstream DIRECT_CONDITIONING_TASKS
bool test_metadata_fsm_yaml_spacing_and_merged_newline_regressions() {
    BPETokenizer bpe = make_byte_bpe();
    // Add realistic merged BPE tokens: ".\n" and ": "
    const int tok_dot_nl = static_cast<int>(bpe.id_to_str.size());
    const std::string dot_nl_sym = bpe.byte2str[static_cast<unsigned char>('.')] +
                                   bpe.byte2str[static_cast<unsigned char>('\n')];
    bpe.id_to_str.push_back(dot_nl_sym);
    bpe.vocab[dot_nl_sym] = tok_dot_nl;

    const int tok_colon_sp = static_cast<int>(bpe.id_to_str.size());
    const std::string colon_sp_sym = bpe.byte2str[static_cast<unsigned char>(':')] +
                                     bpe.byte2str[static_cast<unsigned char>(' ')];
    bpe.id_to_str.push_back(colon_sp_sym);
    bpe.vocab[colon_sp_sym] = tok_colon_sp;
    bpe.n_vocab = static_cast<int>(bpe.id_to_str.size());

    constexpr int V = TOKEN_THINK_END + 16;
    MetadataFSM fsm;
    fsm.init(bpe, V, 120);

    auto argmax = [](const std::vector<float>& v) -> int {
        return static_cast<int>(std::distance(v.begin(), std::max_element(v.begin(), v.end())));
    };
    auto step_forced = [&](int expected_tok, const char* label) -> bool {
        std::vector<float> logits(V, 0.0f);
        fsm.apply_mask(logits.data());
        int chosen = argmax(logits);
        if (chosen != expected_tok) {
            return fail(std::string(label) + ": expected token " + std::to_string(expected_tok) +
                        " ('" + fsm.decode_token(expected_tok) + "'), got " + std::to_string(chosen) +
                        " ('" + fsm.decode_token(chosen) + "')");
        }
        fsm.update(chosen);
        return true;
    };

    // Walk <think>\nbpm: 115\ncaption:
    if (!step_forced(TOKEN_THINK, "THINK_TAG")) return false;
    if (!step_forced(fsm.newline_tok, "THINK_NEWLINE")) return false;
    for (int t : fsm.bpm_name) {
        if (!step_forced(t, "BPM_NAME")) return false;
    }
    if (fsm.state != MetadataFSM::BPM_VALUE) {
        return fail("expected BPM_VALUE after bpm:");
    }
    // (a) First token in BPM_VALUE MUST be YAML space ' ', not digit '1'
    {
        std::vector<float> logits(V, 0.0f);
        fsm.apply_mask(logits.data());
        if (logits[static_cast<unsigned char>('1')] > -1e8f) {
            return fail("BPM_VALUE allowed digit without leading YAML space");
        }
        if (logits[static_cast<unsigned char>(' ')] < -1e8f) {
            return fail("BPM_VALUE rejected leading YAML space");
        }
    }
    for (char ch : std::string(" 115\n")) {
        fsm.update(static_cast<unsigned char>(ch));
    }
    if (fsm.state != MetadataFSM::CAPTION_NAME) {
        return fail("expected CAPTION_NAME after bpm: 115\\n");
    }
    for (int t : fsm.caption_name) {
        if (!step_forced(t, "CAPTION_NAME")) return false;
    }
    if (fsm.state != MetadataFSM::CAPTION_VALUE) {
        return fail("expected CAPTION_VALUE after caption:");
    }

    // (b) Feed caption ending with merged ".\n" token, followed by blank line "\n",
    //     followed by indented continuation "  more.\n", then "genres: Folk\n", then "language:"
    for (char ch : std::string(" Warm folk")) {
        fsm.update(static_cast<unsigned char>(ch));
    }
    fsm.update(tok_dot_nl);
    if (!fsm.caption_pending_newline) {
        return fail("merged '.\\n' token failed to set caption_pending_newline");
    }
    // Blank line should keep awaiting next field/continuation without entering caption_ending
    fsm.update(fsm.newline_tok);
    if (fsm.caption_ending || !fsm.caption_pending_newline) {
        return fail("blank line inside caption wrongly entered caption_ending");
    }
    // Indented continuation ending with merged ".\n"
    for (char ch : std::string("  strings")) {
        fsm.update(static_cast<unsigned char>(ch));
    }
    fsm.update(tok_dot_nl);
    if (!fsm.caption_pending_newline) {
        return fail("second merged '.\\n' token failed to set caption_pending_newline");
    }

    // (c) Unrecognized "genres: Folk\n" must recover cleanly back to CAPTION_VALUE
    for (char ch : std::string("genres: Folk\n")) {
        fsm.update(static_cast<unsigned char>(ch));
    }
    if (fsm.state != MetadataFSM::CAPTION_VALUE || fsm.caption_ending || !fsm.caption_pending_newline) {
        return fail("genres: line left MetadataFSM in invalid state");
    }

    // (d) Now "language:" must transition to LANGUAGE_VALUE and BLOCK 'z' (as in "zxx") after space
    for (char ch : std::string("language:")) {
        fsm.update(static_cast<unsigned char>(ch));
    }
    if (fsm.state != MetadataFSM::LANGUAGE_VALUE) {
        return fail("language: after genres: failed to enter LANGUAGE_VALUE");
    }
    fsm.update(static_cast<unsigned char>(' '));
    {
        std::vector<float> logits(V, 0.0f);
        fsm.apply_mask(logits.data());
        // 'z' is valid only for "zh", NOT "zxx"
        fsm.update(static_cast<unsigned char>('z'));
        std::fill(logits.begin(), logits.end(), 0.0f);
        fsm.apply_mask(logits.data());
        if (logits[static_cast<unsigned char>('x')] > -1e8f) {
            return fail("LANGUAGE_VALUE allowed invalid 'zxx' prefix ('zx')");
        }
        if (logits[static_cast<unsigned char>('h')] < -1e8f) {
            return fail("LANGUAGE_VALUE rejected valid 'zh' prefix");
        }
    }

    // (e) Forced duration injection after merged ": " token must NOT emit double space
    fsm.reset();
    fsm.force_field(bpe, MetadataFSM::DURATION_VALUE, "10");
    fsm.state = MetadataFSM::CAPTION_VALUE;
    fsm.update(tok_dot_nl);
    for (char ch : std::string("duration")) {
        fsm.update(static_cast<unsigned char>(ch));
    }
    fsm.update(tok_colon_sp);
    if (fsm.state != MetadataFSM::DURATION_VALUE) {
        return fail("duration + merged ': ' failed to enter DURATION_VALUE");
    }
    std::string injected;
    for (int step = 0; step < 3; ++step) {
        std::vector<float> logits(V, 0.0f);
        fsm.apply_mask(logits.data());
        int chosen = argmax(logits);
        injected += fsm.decode_token(chosen);
        fsm.update(chosen);
    }
    if (injected != "10\n" || fsm.state != MetadataFSM::KEYSCALE_NAME) {
        return fail("forced duration after merged ': ' emitted '" + injected + "' instead of '10\\n'");
    }

    // (f) Direct-conditioning task predicate parity
    if (!is_direct_conditioning_task("cover") || !is_direct_conditioning_task("cover-nofsq") ||
        !is_direct_conditioning_task("repaint") || !is_direct_conditioning_task("extract") ||
        !is_direct_conditioning_task("complete") || !is_direct_conditioning_task("lego") ||
        is_direct_conditioning_task("text2music")) {
        return fail("is_direct_conditioning_task mismatch with upstream DIRECT_CONDITIONING_TASKS");
    }
    return true;
}

// Helper to create and fill a small synthetic DiTGGML on CPU for real dit_ggml_generate tests.
struct SyntheticDiT {
    DiTGGML model{};
    ggml_context* wctx = nullptr;
    ggml_backend_buffer_t wbuf = nullptr;

    bool init(ggml_type nce_type = GGML_TYPE_BF16, bool use_flash_attn = false) {
        model = {};
        model.cfg.hidden_size = 64;
        model.cfg.intermediate_size = 128;
        model.cfg.n_heads = 2;
        model.cfg.n_kv_heads = 1;
        model.cfg.head_dim = 32;
        model.cfg.n_layers = 2;
        model.cfg.in_channels = 16;
        model.cfg.out_channels = 8;
        model.cfg.patch_size = 2;
        model.cfg.sliding_window = 2;
        model.cfg.rope_theta = 10000.0f;
        model.cfg.rms_norm_eps = 1e-6f;

        model.backend = ggml_backend_cpu_init();
        if (!model.backend) {
            return false;
        }
        model.cpu_backend = model.backend;
        model.use_flash_attn = use_flash_attn;
        ggml_backend_t backends[1] = {model.backend};
        model.sched = ggml_backend_sched_new(backends, nullptr, 1, 8192, false, false);
        if (!model.sched) {
            return false;
        }

        const int H = model.cfg.hidden_size;
        const int I = model.cfg.intermediate_size;
        const int Nh = model.cfg.n_heads;
        const int Nkv = model.cfg.n_kv_heads;
        const int D = model.cfg.head_dim;
        const int P = model.cfg.patch_size;
        const int in_ch = model.cfg.in_channels;
        const int out_ch = model.cfg.out_channels;

        size_t ctx_size = ggml_tensor_overhead() * 128 + 4096;
        ggml_init_params params{ctx_size, nullptr, true};
        wctx = ggml_init(params);
        if (!wctx) {
            return false;
        }

        auto make_1d = [&](int n, ggml_type t = GGML_TYPE_F32) {
            return ggml_new_tensor_1d(wctx, t, n);
        };
        auto make_2d = [&](int ne0, int ne1, ggml_type t = GGML_TYPE_F32) {
            return ggml_new_tensor_2d(wctx, t, ne0, ne1);
        };

        auto init_temb = [&](DiTGGMLTembWeights& tw) {
            tw.linear_1_w = make_2d(256, H);
            tw.linear_1_b = make_1d(H);
            tw.linear_2_w = make_2d(H, H);
            tw.linear_2_b = make_1d(H);
            tw.time_proj_w = make_2d(H, 6 * H);
            tw.time_proj_b = make_1d(6 * H);
        };
        init_temb(model.time_embed);
        init_temb(model.time_embed_r);

        model.proj_in_w = make_2d(in_ch * P, H);
        model.proj_in_b = make_1d(H);
        model.cond_emb_w = make_2d(H, H);
        model.cond_emb_b = make_1d(H);

        const int qkv_rows = (Nh + 2 * Nkv) * D;
        for (int l = 0; l < model.cfg.n_layers; ++l) {
            auto& ly = model.layers[l];
            ly.layer_type = (l == 0) ? 0 : 1;  // Layer 0 sliding window, Layer 1 full
            ly.self_attn_norm = make_1d(H);
            ly.sa_qkv = make_2d(H, qkv_rows);
            ly.sa_q_norm = make_1d(D);
            ly.sa_k_norm = make_1d(D);
            ly.sa_o_proj = make_2d(Nh * D, H);

            ly.cross_attn_norm = make_1d(H);
            ly.ca_qkv = make_2d(H, qkv_rows);
            ly.ca_q_norm = make_1d(D);
            ly.ca_k_norm = make_1d(D);
            ly.ca_o_proj = make_2d(Nh * D, H);

            ly.mlp_norm = make_1d(H);
            ly.gate_up = make_2d(H, 2 * I);
            ly.down_proj = make_2d(I, H);
            ly.scale_shift_table = make_2d(H, 6);
        }

        model.norm_out = make_1d(H);
        model.out_scale_shift = make_2d(H, 2);
        model.proj_out_w = make_2d(H, out_ch * P);
        model.proj_out_b = make_1d(out_ch * P);
        model.null_condition_emb = make_1d(H, nce_type);
        model.scalar_one = make_1d(1, GGML_TYPE_F32);

        wbuf = ggml_backend_alloc_ctx_tensors(wctx, model.backend);
        if (!wbuf) {
            return false;
        }

        std::mt19937 rng(777);
        std::normal_distribution<float> dist(0.0f, 0.08f);

        for (ggml_tensor* t = ggml_get_first_tensor(wctx); t != nullptr; t = ggml_get_next_tensor(wctx, t)) {
            const int64_t n = ggml_nelements(t);
            std::vector<float> vals(static_cast<size_t>(n));
            for (int64_t i = 0; i < n; ++i) {
                vals[static_cast<size_t>(i)] = (t == model.scalar_one) ? 1.0f : dist(rng);
            }
            if (t->type == GGML_TYPE_F32) {
                ggml_backend_tensor_set(t, vals.data(), 0, vals.size() * sizeof(float));
            } else if (t->type == GGML_TYPE_BF16) {
                std::vector<ggml_bf16_t> bf(static_cast<size_t>(n));
                ggml_fp32_to_bf16_row(vals.data(), bf.data(), n);
                ggml_backend_tensor_set(t, bf.data(), 0, bf.size() * sizeof(ggml_bf16_t));
            } else {
                const ggml_type_traits* tr = ggml_get_type_traits(t->type);
                if (!tr || !tr->from_float_ref) {
                    return false;
                }
                std::vector<uint8_t> qbuf(ggml_nbytes(t));
                tr->from_float_ref(vals.data(), qbuf.data(), n);
                ggml_backend_tensor_set(t, qbuf.data(), 0, qbuf.size());
            }
        }
        return true;
    }

    ~SyntheticDiT() {
        if (model.sched) ggml_backend_sched_free(model.sched);
        if (wbuf) ggml_backend_buffer_free(wbuf);
        if (wctx) ggml_free(wctx);
        if (model.backend) ggml_backend_free(model.backend);
    }
};

// 3. Synthetic DiT tests:
//    (a) Batched CFG vs 2-pass CFG parity (N=1 and N=2, sliding+full layers, BF16 null_condition_emb)
//    (b) cfg_interval_start/end evaluated on t_curr (1->0), not step progress (0->1)
//    (c) Q8_0 null_condition_emb safe dequantization
//    (d) DCW uses pre-step xt/vt at t_curr without the invented 20/num_steps multiplier
bool test_dit_cfg_interval_batch_parity_and_dcw() {
    SyntheticDiT dit;
    if (!dit.init(GGML_TYPE_BF16, false)) {
        return fail("failed to init synthetic DiT");
    }

    const int T = 8;
    const int Oc = dit.model.cfg.out_channels;
    const int ctx_ch = dit.model.cfg.in_channels - Oc;
    const int H = dit.model.cfg.hidden_size;
    const int enc_S = 5;

    auto make_inputs = [&](int N, std::vector<float>& noise, std::vector<float>& context,
                           std::vector<float>& enc, std::vector<int>& real_enc_S,
                           std::vector<int64_t>& seeds) {
        std::mt19937 rng(9001 + N);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        noise.resize(static_cast<size_t>(N) * T * Oc);
        context.resize(static_cast<size_t>(N) * T * ctx_ch);
        enc.resize(static_cast<size_t>(N) * enc_S * H);
        for (float& x : noise) x = nd(rng);
        for (float& x : context) x = nd(rng);
        for (float& x : enc) x = nd(rng);
        real_enc_S.assign(N, enc_S - 1);
        seeds.resize(N);
        for (int b = 0; b < N; ++b) seeds[b] = 100 + b;
    };

    auto run_dit = [&](DiTGGML* m, const std::vector<float>& noise, const std::vector<float>& context,
                       const std::vector<float>& enc, int N, const float* sched, int n_steps,
                       float guidance, std::vector<float>& out, const std::vector<int>& real_enc_S,
                       const std::vector<int64_t>& seeds, bool use_batch_cfg,
                       float dcw_s = 0.0f, float dcw_hs = 0.0f, const char* dcw_m = "double",
                       float cfg_start = 0.0f, float cfg_end = 1.0f) -> int {
        return dit_ggml_generate(
            m, noise.data(), context.data(), enc.data(), enc_S, T, N, n_steps, sched, out.data(),
            guidance, nullptr, nullptr, -1, nullptr, nullptr, nullptr, real_enc_S.data(),
            nullptr, nullptr, seeds.data(), use_batch_cfg, dcw_s, dcw_hs, dcw_m,
            "euler", 1, "euler", cfg_start, cfg_end);
    };

    // (a) Batched CFG vs 2-pass CFG parity for N=1 and N=2
    const float sched4[4] = {1.0f, 0.75f, 0.45f, 0.15f};
    for (int N : {1, 2}) {
        std::vector<float> noise, context, enc;
        std::vector<int> real_enc_S;
        std::vector<int64_t> seeds;
        make_inputs(N, noise, context, enc, real_enc_S, seeds);

        std::vector<float> out_batched(noise.size(), 0.0f);
        std::vector<float> out_twopass(noise.size(), 0.0f);

        int rc1 = run_dit(&dit.model, noise, context, enc, N, sched4, 4, 7.0f, out_batched, real_enc_S, seeds, true);
        int rc2 = run_dit(&dit.model, noise, context, enc, N, sched4, 4, 7.0f, out_twopass, real_enc_S, seeds, false);
        if (rc1 != 0 || rc2 != 0) {
            return fail("dit_ggml_generate failed in batched vs 2-pass CFG parity test (N=" + std::to_string(N) + ")");
        }
        float max_diff = 0.0f;
        for (size_t i = 0; i < out_batched.size(); ++i) {
            if (!std::isfinite(out_batched[i]) || !std::isfinite(out_twopass[i])) {
                return fail("non-finite output in batched vs 2-pass CFG parity test");
            }
            max_diff = std::max(max_diff, std::abs(out_batched[i] - out_twopass[i]));
        }
        if (max_diff > 1e-4f) {
            return fail("batched CFG diverged from 2-pass CFG (N=" + std::to_string(N) +
                        ", max_diff=" + std::to_string(max_diff) + ")");
        }
    }

    // (b) cfg_interval_start/end evaluated against t_curr (not step progress):
    // On a single step at t_curr = 0.2f, cfg_interval = [0.8f, 1.0f] must NOT apply CFG,
    // so the result must equal guidance_scale = 1.0f.
    {
        std::vector<float> noise, context, enc;
        std::vector<int> real_enc_S;
        std::vector<int64_t> seeds;
        make_inputs(1, noise, context, enc, real_enc_S, seeds);
        const float sched1[1] = {0.2f};
        std::vector<float> out_unguided(noise.size(), 0.0f);
        std::vector<float> out_interval_skip(noise.size(), 0.0f);
        std::vector<float> out_interval_apply(noise.size(), 0.0f);

        run_dit(&dit.model, noise, context, enc, 1, sched1, 1, 1.0f, out_unguided, real_enc_S, seeds, true,
                0.0f, 0.0f, "double", 0.0f, 1.0f);
        run_dit(&dit.model, noise, context, enc, 1, sched1, 1, 7.0f, out_interval_skip, real_enc_S, seeds, true,
                0.0f, 0.0f, "double", 0.8f, 1.0f);
        run_dit(&dit.model, noise, context, enc, 1, sched1, 1, 7.0f, out_interval_apply, real_enc_S, seeds, true,
                0.0f, 0.0f, "double", 0.0f, 0.5f);

        float diff_skip = 0.0f;
        float diff_apply = 0.0f;
        for (size_t i = 0; i < out_unguided.size(); ++i) {
            diff_skip = std::max(diff_skip, std::abs(out_interval_skip[i] - out_unguided[i]));
            diff_apply = std::max(diff_apply, std::abs(out_interval_apply[i] - out_unguided[i]));
        }
        if (diff_skip > 1e-4f) {
            return fail("cfg_interval [0.8, 1.0] wrongly applied CFG at t_curr=0.2 (diff=" +
                        std::to_string(diff_skip) + ")");
        }
        if (diff_apply < 1e-3f) {
            return fail("cfg_interval [0.0, 0.5] failed to apply CFG at t_curr=0.2");
        }
    }

    // (c) Q8_0 null_condition_emb dequantization must work safely without buffer overrun
    {
        SyntheticDiT dit_q8;
        if (!dit_q8.init(GGML_TYPE_Q8_0, false)) {
            return fail("failed to init synthetic DiT with Q8_0 null_condition_emb");
        }
        std::vector<float> noise, context, enc;
        std::vector<int> real_enc_S;
        std::vector<int64_t> seeds;
        make_inputs(1, noise, context, enc, real_enc_S, seeds);
        std::vector<float> out_q8(noise.size(), 0.0f);
        std::vector<float> out_bf16(noise.size(), 0.0f);

        const float sched2[2] = {1.0f, 0.5f};
        int rc_q8 = run_dit(&dit_q8.model, noise, context, enc, 1, sched2, 2, 7.0f, out_q8, real_enc_S, seeds, true);
        int rc_bf = run_dit(&dit.model, noise, context, enc, 1, sched2, 2, 7.0f, out_bf16, real_enc_S, seeds, true);
        if (rc_q8 != 0 || rc_bf != 0) {
            return fail("dit_ggml_generate failed with Q8_0 null_condition_emb");
        }
        float max_diff = 0.0f;
        for (size_t i = 0; i < out_q8.size(); ++i) {
            if (!std::isfinite(out_q8[i])) {
                return fail("non-finite output with Q8_0 null_condition_emb");
            }
            max_diff = std::max(max_diff, std::abs(out_q8[i] - out_bf16[i]));
        }
        if (max_diff > 5e-2f) {
            return fail("Q8_0 null_condition_emb diverged excessively from BF16 (max_diff=" +
                        std::to_string(max_diff) + ")");
        }
    }

    // (d) DCW formula parity: verify pix mode has NO 20/num_steps multiplier and uses
    //     denoised = xt_before_step - vt_before_step * t_curr.
    //     For 2 steps [t0=1.0, t1=0.5]:
    //       step 0: xt1_euler = x0 - vt0 * (t0 - t1)
    //               denoised  = x0 - vt0 * t0
    //               xt1_dcw   = xt1_euler + s * (xt1_euler - denoised) = xt1_euler + s * vt0 * t1
    //     If we run 1 step from xt1_dcw at t1=0.5, the output MUST match the 2-step DCW run!
    {
        std::vector<float> noise, context, enc;
        std::vector<int> real_enc_S;
        std::vector<int64_t> seeds;
        make_inputs(1, noise, context, enc, real_enc_S, seeds);

        // Step 0 velocity: run 1 step at t0=1.0 -> out0 = noise - vt0 * 1.0 => vt0 = noise - out0
        const float sched_t0[1] = {1.0f};
        std::vector<float> out0(noise.size(), 0.0f);
        run_dit(&dit.model, noise, context, enc, 1, sched_t0, 1, 1.0f, out0, real_enc_S, seeds, false);

        const float dcw_s = 0.05f;
        std::vector<float> xt1_expected(noise.size());
        for (size_t i = 0; i < noise.size(); ++i) {
            const float vt0 = noise[i] - out0[i];
            const float xt1_euler = noise[i] - vt0 * 0.5f;
            const float denoised = noise[i] - vt0 * 1.0f;  // == out0[i]
            xt1_expected[i] = xt1_euler + dcw_s * (xt1_euler - denoised);
        }

        // Run step 1 alone from xt1_expected at t1=0.5
        const float sched_t1[1] = {0.5f};
        std::vector<float> expected_final(noise.size(), 0.0f);
        run_dit(&dit.model, xt1_expected, context, enc, 1, sched_t1, 1, 1.0f, expected_final, real_enc_S, seeds, false);

        // Run full 2-step DCW with dcw_mode="pix", dcw_scaler=0.05f
        const float sched2[2] = {1.0f, 0.5f};
        std::vector<float> actual_final(noise.size(), 0.0f);
        run_dit(&dit.model, noise, context, enc, 1, sched2, 2, 1.0f, actual_final, real_enc_S, seeds, false,
                dcw_s, 0.0f, "pix");

        float max_diff = 0.0f;
        for (size_t i = 0; i < actual_final.size(); ++i) {
            max_diff = std::max(max_diff, std::abs(actual_final[i] - expected_final[i]));
        }
        if (max_diff > 1e-4f) {
            return fail("DCW 2-step pix output diverged from upstream formula (max_diff=" +
                        std::to_string(max_diff) + ")");
        }
    }

    return true;
}

}  // namespace

int main() {
    if (!test_fsq_encode_residual_fsq_parity()) return 1;
    if (!test_understand_prompt_and_metadata_fsm()) return 1;
    if (!test_metadata_fsm_yaml_spacing_and_merged_newline_regressions()) return 1;
    if (!test_dit_cfg_interval_batch_parity_and_dcw()) return 1;
    std::cout << "PASS: all audio quality regression tests passed\n";
    return 0;
}
