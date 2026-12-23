#include <acestep/engine.hpp>

#include "audio-resample.h"
#include "model-store.h"
#include "pipeline-lm.h"
#include "pipeline-synth.h"
#include "pipeline-understand.h"
#include "profile.h"
#include "request.h"
#include "task-types.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <sstream>
#include <utility>

namespace acestep {
namespace {

bool cancelled(void* data) {
    const auto* callback = static_cast<const CancelCallback*>(data);
    return callback && *callback && (*callback)();
}

bool valid_audio(const AudioBuffer& audio, std::string* error) {
    if (audio.interleaved_stereo.empty()) {
        return true;
    }
    if (audio.sample_rate <= 0) {
        *error = "audio sample_rate must be positive";
        return false;
    }
    if ((audio.interleaved_stereo.size() % 2) != 0) {
        *error = "stereo audio must contain an even number of samples";
        return false;
    }
    return true;
}

AudioBuffer resample_audio(const AudioBuffer& input) {
    if (input.interleaved_stereo.empty() || input.sample_rate <= 0 || input.sample_rate == 48000) {
        return input;
    }

    const size_t input_frames = input.interleaved_stereo.size() / 2;
    std::vector<float> planar_in(input_frames * 2);
    for (size_t frame = 0; frame < input_frames; ++frame) {
        planar_in[frame]                = input.interleaved_stereo[frame * 2];
        planar_in[input_frames + frame] = input.interleaved_stereo[frame * 2 + 1];
    }

    int out_frames = 0;
    float* planar_out = audio_resample(
        planar_in.data(), static_cast<int>(input_frames), input.sample_rate, 48000, 2, &out_frames);
    if (!planar_out || out_frames <= 0) {
        std::free(planar_out);
        return input;
    }

    AudioBuffer output;
    output.sample_rate = 48000;
    output.interleaved_stereo.resize(static_cast<size_t>(out_frames) * 2);
    for (int frame = 0; frame < out_frames; ++frame) {
        output.interleaved_stereo[static_cast<size_t>(frame) * 2] = planar_out[frame];
        output.interleaved_stereo[static_cast<size_t>(frame) * 2 + 1] =
            planar_out[static_cast<size_t>(out_frames) + frame];
    }
    std::free(planar_out);
    return output;
}

void copy_request(const GenerationRequest& source, AceRequest* target) {
    request_init(target);
    target->task_type = source.task_type;
    target->caption = source.caption;
    target->global_caption = source.global_caption;
    target->instruction = source.instruction;
    target->lyrics = source.lyrics;
    target->vocal_language = source.vocal_language;
    if (source.instrumental) {
        target->lyrics = "[Instrumental]";
        target->vocal_language = "unknown";
    }
    target->keyscale = source.keyscale;
    target->timesignature = source.timesignature;
    target->track = source.track;
    target->lm_mode = source.lm_mode;
    target->solver = source.solver;
    target->sampler_mode = source.sampler_mode;
    target->custom_timesteps = source.custom_timesteps;
    if (!source.timesteps.empty()) {
        std::ostringstream timesteps;
        for (size_t index = 0; index < source.timesteps.size(); ++index) {
            if (index > 0) {
                timesteps << ',';
            }
            timesteps << source.timesteps[index];
        }
        target->custom_timesteps = timesteps.str();
    }
    target->audio_codes = source.audio_codes;
    target->lm_negative_prompt = source.lm_negative_prompt;
    target->lm_seed = source.lm_seed;
    target->use_constrained_decoding = source.use_constrained_decoding;
    target->bpm = source.bpm;
    target->duration = source.duration_seconds;
    target->seed = source.seed;
    target->lm_batch_size = source.lm_batch_size;
    target->synth_batch_size = source.batch_size;
    target->inference_steps = source.inference_steps;
    target->guidance_scale = source.guidance_scale;
    target->cfg_interval_start = source.cfg_interval_start;
    target->cfg_interval_end = source.cfg_interval_end;
    target->velocity_norm_threshold = source.velocity_norm_threshold;
    target->velocity_ema_factor = source.velocity_ema_factor;
    target->shift = source.shift;
    target->dcw_scaler = source.dcw_enabled ? source.dcw_scaler : 0.0f;
    target->dcw_high_scaler = source.dcw_enabled ? source.dcw_high_scaler : 0.0f;
    target->dcw_mode = source.dcw_mode;
    target->audio_cover_strength = source.audio_cover_strength;
    target->cover_noise_strength = source.cover_noise_strength;
    target->repainting_start = source.repainting_start;
    target->repainting_end = source.repainting_end;
    target->chunk_mask_mode = source.chunk_mask_mode;
    target->repaint_latent_crossfade_frames = source.repaint_latent_crossfade_frames;
    target->repaint_wav_crossfade_sec = source.repaint_wav_crossfade_sec;
    target->repaint_mode = source.repaint_mode;
    target->repaint_strength = source.repaint_strength;
    target->latent_shift = source.latent_shift;
    target->latent_rescale = source.latent_rescale;
    target->retake_seed = source.retake_seed;
    target->retake_variance = source.retake_variance;
    target->lm_temperature = source.lm_temperature;
    target->lm_cfg_scale = source.lm_cfg_scale;
    target->lm_top_p = source.lm_top_p;
    target->lm_top_k = source.lm_top_k;
    target->use_cot_caption = source.use_cot_caption;
    target->use_cot_metas = source.use_cot_metas;
    target->use_cot_lyrics = source.use_cot_lyrics;
    target->use_cot_language = source.use_cot_language;
}

void apply_audio_postprocessing(const GenerationRequest& request, AceAudio* audio) {
    if (!audio || !audio->samples || audio->n_samples <= 0) {
        return;
    }
    const size_t sample_count = static_cast<size_t>(audio->n_samples) * 2;
    if (request.enable_normalization && std::isfinite(request.normalization_db)) {
        float peak = 0.0f;
        for (size_t index = 0; index < sample_count; ++index) {
            const float v = std::abs(audio->samples[index]);
            if (std::isfinite(v)) {
                peak = std::max(peak, v);
            }
        }
        if (peak >= 1.0e-6f) {
            const float clamped_db = std::clamp(request.normalization_db, -120.0f, 24.0f);
            const float target = std::pow(10.0f, clamped_db / 20.0f);
            const float scale = target / peak;
            if (std::isfinite(scale) && scale > 0.0f) {
                for (size_t index = 0; index < sample_count; ++index) {
                    audio->samples[index] *= scale;
                }
            }
        }
    }
    if (audio->sample_rate <= 0) {
        return;
    }
    auto safe_fade_samples = [&](float duration_sec) -> int {
        if (!std::isfinite(duration_sec) || duration_sec <= 0.0f) {
            return 0;
        }
        const double raw = static_cast<double>(duration_sec) * static_cast<double>(audio->sample_rate);
        if (raw >= static_cast<double>(audio->n_samples)) {
            return audio->n_samples;
        }
        return static_cast<int>(raw);
    };
    const int fade_in_samples = safe_fade_samples(request.fade_in_duration);
    const int fade_out_samples = safe_fade_samples(request.fade_out_duration);
    for (int frame = 0; frame < fade_in_samples; ++frame) {
        const float scale = static_cast<float>(frame) / std::max(fade_in_samples, 1);
        audio->samples[frame] *= scale;
        audio->samples[audio->n_samples + frame] *= scale;
    }
    for (int frame = 0; frame < fade_out_samples; ++frame) {
        const float scale = static_cast<float>(fade_out_samples - frame - 1) /
            std::max(fade_out_samples, 1);
        const int sample = audio->n_samples - fade_out_samples + frame;
        audio->samples[sample] *= scale;
        audio->samples[audio->n_samples + sample] *= scale;
    }
}

} // namespace

class Engine::Impl {
public:
    Impl(ModelPaths model_paths, EngineOptions engine_options)
        : paths(std::move(model_paths)), options(std::move(engine_options)) {}

    ~Impl() {
        if (understand) {
            ace_understand_free(understand);
        }
        if (synth) {
            ace_synth_free(synth);
        }
        if (lm) {
            ace_lm_free(lm);
        }
        if (store) {
            store_free(store);
        }
    }

    ModelPaths paths;
    EngineOptions options;
    ModelStore* store = nullptr;
    AceLm* lm = nullptr;
    AceSynth* synth = nullptr;
    AceUnderstand* understand = nullptr;
    bool loaded = false;
};

Engine::Engine(ModelPaths paths, EngineOptions options)
    : impl_(std::make_unique<Impl>(std::move(paths), std::move(options))) {}

Engine::~Engine() = default;
Engine::Engine(Engine&&) noexcept = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

std::expected<void, std::string> Engine::load() {
    ACESTEP_PROFILE_SCOPE("engine.load");
    if (impl_->loaded) {
        return {};
    }
    if (impl_->paths.lm.empty() || impl_->paths.text_encoder.empty() ||
        impl_->paths.dit.empty() || impl_->paths.vae.empty()) {
        return std::unexpected("all four model paths are required");
    }

    EvictPolicy policy = EVICT_STRICT;
    if (impl_->options.keep_loaded) {
        policy = EVICT_NEVER;
    } else {
        const unsigned retentionMask =
            (impl_->options.keep_vae_decoder_loaded ? 1u : 0u) |
            (impl_->options.keep_text_encoder_loaded ? 2u : 0u) |
            (impl_->options.keep_condition_encoder_loaded ? 4u : 0u);
        switch (retentionMask) {
            case 1u: policy = EVICT_VAE_DECODER; break;
            case 2u: policy = EVICT_TEXT_ENCODER; break;
            case 3u: policy = EVICT_TEXT_ENCODER_VAE_DECODER; break;
            case 4u: policy = EVICT_CONDITION_ENCODER; break;
            case 5u: policy = EVICT_VAE_DECODER_CONDITION_ENCODER; break;
            case 6u: policy = EVICT_TEXT_ENCODER_CONDITION_ENCODER; break;
            case 7u: policy = EVICT_TEXT_ENCODER_VAE_DECODER_CONDITION_ENCODER; break;
            default: break;
        }
    }
    impl_->store = store_create(policy);
    if (!impl_->store) {
        return std::unexpected("failed to create model store");
    }

    AceLmParams lm_params{};
    ace_lm_default_params(&lm_params);
    lm_params.model_path = impl_->paths.lm.c_str();
    lm_params.max_seq = impl_->options.max_sequence_length;
    lm_params.max_batch = impl_->options.max_batch;
    lm_params.use_fsm = impl_->options.use_constrained_decoding;
    lm_params.use_fa = impl_->options.use_flash_attention;
    lm_params.use_batch_cfg = impl_->options.use_batch_cfg;
    lm_params.clamp_fp16 = impl_->options.clamp_fp16;
    {
        ACESTEP_PROFILE_SCOPE("engine.load.language_model");
        impl_->lm = ace_lm_load(impl_->store, &lm_params);
    }
    if (!impl_->lm) {
        return std::unexpected("failed to load ACE-Step language model");
    }

    AceSynthParams synth_params{};
    ace_synth_default_params(&synth_params);
    synth_params.text_encoder_path = impl_->paths.text_encoder.c_str();
    synth_params.dit_path = impl_->paths.dit.c_str();
    synth_params.vae_path = impl_->paths.vae.c_str();
    synth_params.adapter_path = impl_->options.adapter_path.empty() ? nullptr : impl_->options.adapter_path.c_str();
    synth_params.adapter_scale = impl_->options.adapter_scale;
    synth_params.use_fa = impl_->options.use_flash_attention;
    synth_params.use_batch_cfg = impl_->options.use_batch_cfg;
    synth_params.clamp_fp16 = impl_->options.clamp_fp16;
    synth_params.vae_chunk = impl_->options.vae_chunk_size;
    synth_params.vae_overlap = impl_->options.vae_overlap_size;
    {
        ACESTEP_PROFILE_SCOPE("engine.load.synthesis_pipeline");
        impl_->synth = ace_synth_load(impl_->store, &synth_params);
    }
    if (!impl_->synth) {
        return std::unexpected("failed to load ACE-Step synthesis pipeline");
    }

    AceUnderstandParams understand_params{};
    ace_understand_default_params(&understand_params);
    understand_params.model_path = impl_->paths.lm.c_str();
    understand_params.dit_path = impl_->paths.dit.c_str();
    understand_params.vae_path = impl_->paths.vae.c_str();
    understand_params.max_seq = impl_->options.max_sequence_length;
    understand_params.max_batch = impl_->options.max_batch;
    understand_params.use_fa = impl_->options.use_flash_attention;
    understand_params.clamp_fp16 = impl_->options.clamp_fp16;
    understand_params.vae_chunk = impl_->options.vae_chunk_size;
    understand_params.vae_overlap = impl_->options.vae_overlap_size;
    {
        ACESTEP_PROFILE_SCOPE("engine.load.understanding_pipeline");
        impl_->understand = ace_understand_load(impl_->store, &understand_params);
    }
    if (!impl_->understand) {
        return std::unexpected("failed to load ACE-Step audio understanding pipeline");
    }

    impl_->loaded = true;
    return {};
}

std::expected<GenerationResult, std::string> Engine::generate(
    const GenerationRequest& request, CancelCallback cancel) {
    ACESTEP_PROFILE_SCOPE("engine.generate");
    if (request.batch_size < 1 || request.batch_size > impl_->options.max_batch) {
        return std::unexpected("batch_size is outside the configured range");
    }

    std::string audio_error;
    if (!valid_audio(request.reference_audio, &audio_error) ||
        !valid_audio(request.source_audio, &audio_error)) {
        return std::unexpected(audio_error);
    }
    if (request.dcw_enabled && request.dcw_wavelet != "haar") {
        return std::unexpected("only the Haar DCW wavelet is currently supported by the native sampler");
    }
    if (request.repaint_mode != "conservative" && request.repaint_mode != "balanced" &&
        request.repaint_mode != "aggressive") {
        return std::unexpected("repaint_mode must be conservative, balanced, or aggressive");
    }
    if (request.sampler_mode != "euler" && request.sampler_mode != "heun") {
        return std::unexpected("sampler_mode must be euler or heun");
    }
    if (request.solver != "euler" && request.solver != "sde" && request.solver != "dpm3m" &&
        request.solver != "stork4") {
        return std::unexpected("solver must be euler, sde, dpm3m, or stork4");
    }
    for (size_t index = 0; index < request.timesteps.size(); ++index) {
        if (!std::isfinite(request.timesteps[index]) || request.timesteps[index] < 0.0f ||
            request.timesteps[index] > 1.0f || (index > 0 && request.timesteps[index] >= request.timesteps[index - 1])) {
            return std::unexpected("timesteps must be finite, within [0,1], and strictly descending");
        }
    }
    if (!impl_->loaded) {
        auto loaded = load();
        if (!loaded) {
            return std::unexpected(loaded.error());
        }
    }

    AudioBuffer reference_audio;
    AudioBuffer source_audio;
    {
        ACESTEP_PROFILE_SCOPE("engine.generate.audio_resampling");
        reference_audio = resample_audio(request.reference_audio);
        source_audio = resample_audio(request.source_audio);
    }

    AceRequest base_request;
    std::vector<AceRequest> requests;
    {
        ACESTEP_PROFILE_SCOPE("engine.generate.request_setup");
        copy_request(request, &base_request);
        request_resolve_seed(&base_request);
        if (base_request.lm_seed < 0) {
            base_request.lm_seed = base_request.seed;
        } else {
            request_resolve_lm_seed(&base_request);
        }
        requests.assign(static_cast<size_t>(request.batch_size), base_request);
        if (!request.seeds.empty()) {
            if (request.seeds.size() > static_cast<size_t>(request.batch_size)) {
                return std::unexpected("seeds contains more entries than batch_size");
            }
            for (size_t index = 0; index < requests.size(); ++index) {
                if (index < request.seeds.size()) {
                    requests[index].seed = request.seeds[index];
                } else {
                    requests[index].seed = base_request.seed + static_cast<int64_t>(index);
                }
                if (requests[index].seed < 0) {
                    request_resolve_seed(&requests[index]);
                }
                requests[index].lm_seed = base_request.lm_seed;
            }
        }
    }
    const bool skip_lm = is_direct_conditioning_task(base_request.task_type);
    if (request.thinking && skip_lm) {
        fprintf(stderr, "[Engine] Skipping LM for direct-conditioning task_type='%s' - using DiT directly\n",
                base_request.task_type.c_str());
    }
    if (request.thinking && !skip_lm) {
        ACESTEP_PROFILE_SCOPE("engine.generate.language_model");
        const int lm_batch_size = std::clamp(
            request.lm_batch_size, 1, std::min(request.batch_size, impl_->options.max_batch));
        std::vector<AceRequest> lm_requests(static_cast<size_t>(lm_batch_size), base_request);
        int lm_mode = LM_MODE_GENERATE;
        if (request.lm_mode == LM_MODE_NAME_INSPIRE) {
            lm_mode = LM_MODE_INSPIRE;
        } else if (request.lm_mode == LM_MODE_NAME_FORMAT) {
            lm_mode = LM_MODE_FORMAT;
        }
        if (ace_lm_generate(impl_->lm, &base_request, lm_batch_size,
                            lm_requests.data(), nullptr, nullptr,
                            cancel ? cancelled : nullptr, &cancel, lm_mode) != 0) {
            return std::unexpected("ACE-Step language-model generation failed or was cancelled");
        }
        for (size_t index = 0; index < requests.size(); ++index) {
            requests[index] = lm_requests[index % lm_requests.size()];
            if (!request.seeds.empty()) {
                requests[index].seed = index < request.seeds.size()
                    ? request.seeds[index] : base_request.seed + static_cast<int64_t>(index);
                if (requests[index].seed < 0) {
                    request_resolve_seed(&requests[index]);
                }
            }
        }
    }

    const float* source = source_audio.interleaved_stereo.empty()
        ? nullptr : source_audio.interleaved_stereo.data();
    const float* reference = reference_audio.interleaved_stereo.empty()
        ? nullptr : reference_audio.interleaved_stereo.data();
    const int source_length = static_cast<int>(source_audio.interleaved_stereo.size() / 2);
    const int reference_length = static_cast<int>(reference_audio.interleaved_stereo.size() / 2);

    AceSynthJob* job = nullptr;
    {
        ACESTEP_PROFILE_SCOPE("engine.generate.diffusion");
        job = ace_synth_job_run_dit(
            impl_->synth, requests.data(), source, source_length, nullptr, 0,
            reference, reference_length, nullptr, 0, request.batch_size,
            cancel ? cancelled : nullptr, &cancel);
    }
    if (!job) {
        return std::unexpected("ACE-Step diffusion generation failed or was cancelled");
    }

    std::vector<AceAudio> audio(static_cast<size_t>(request.batch_size));
    int vae_result = 0;
    {
        ACESTEP_PROFILE_SCOPE("engine.generate.vae_decode");
        vae_result = ace_synth_job_run_vae(impl_->synth, job, audio.data(),
                                           cancel ? cancelled : nullptr, &cancel);
    }
    if (vae_result != 0) {
        ace_synth_job_free(job);
        return std::unexpected("ACE-Step VAE decoding failed or was cancelled");
    }

    GenerationResult result;
    result.audios.reserve(audio.size());
    {
        ACESTEP_PROFILE_SCOPE("engine.generate.output_postprocessing");
        for (size_t index = 0; index < audio.size(); ++index) {
            apply_audio_postprocessing(request, &audio[index]);
            GeneratedAudio output;
            output.sample_rate = audio[index].sample_rate;
            output.seed = static_cast<int>(requests[index].seed);
            output.lyrics = requests[index].lyrics;
            output.audio_codes = requests[index].audio_codes;
            output.planar_stereo.assign(audio[index].samples,
                                        audio[index].samples + audio[index].n_samples * 2);
            result.audios.push_back(std::move(output));
            ace_audio_free(&audio[index]);
        }
    }
    ace_synth_job_free(job);
    return result;
}

std::expected<UnderstandingResult, std::string> Engine::understand(
    const AudioBuffer& audio, CancelCallback cancel) {
    ACESTEP_PROFILE_SCOPE("engine.understand");
    if (!impl_->loaded) {
        auto loaded = load();
        if (!loaded) {
            return std::unexpected(loaded.error());
        }
    }
    std::string audio_error;
    if (!valid_audio(audio, &audio_error) || audio.interleaved_stereo.empty()) {
        return std::unexpected(audio_error.empty() ? "audio is required" : audio_error);
    }

    const AudioBuffer normalized_audio = resample_audio(audio);

    AceRequest input;
    request_init(&input);
    input.lm_temperature = 0.3f;
    input.lm_top_p = 1.0f;
    input.lm_top_k = 0;
    request_resolve_lm_seed(&input);
    AceRequest output;
    const int length = static_cast<int>(normalized_audio.interleaved_stereo.size() / 2);
    if (ace_understand_generate(impl_->understand, normalized_audio.interleaved_stereo.data(), length,
                                nullptr, 0, &input, &output, nullptr, nullptr,
                                cancel ? cancelled : nullptr, &cancel) != 0) {
        return std::unexpected("ACE-Step audio understanding failed or was cancelled");
    }

    UnderstandingResult result;
    result.caption = output.caption;
    result.lyrics = output.lyrics;
    result.vocal_language = output.vocal_language;
    result.keyscale = output.keyscale;
    result.timesignature = output.timesignature;
    result.audio_codes = output.audio_codes;
    result.bpm = output.bpm;
    result.duration_seconds = output.duration;
    return result;
}

const ModelPaths& Engine::model_paths() const noexcept {
    return impl_->paths;
}

} // namespace acestep
