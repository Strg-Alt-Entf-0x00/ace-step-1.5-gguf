#pragma once

#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace acestep {

struct ModelPaths {
    std::string lm;
    std::string text_encoder;
    std::string dit;
    std::string vae;
};

struct EngineOptions {
    bool keep_loaded = false;
    bool keep_text_encoder_loaded = false;
    bool keep_condition_encoder_loaded = false;
    bool keep_vae_decoder_loaded = false;
    bool use_flash_attention = true;
    bool use_batch_cfg = true;
    bool use_constrained_decoding = true;
    bool clamp_fp16 = false;
    int max_sequence_length = 32768;
    int max_batch = 8;
    int vae_chunk_size = 1024;
    int vae_overlap_size = 64;
    std::string adapter_path;
    float adapter_scale = 1.0f;
};

struct AudioBuffer {
    std::vector<float> interleaved_stereo;
    int sample_rate = 48000;
};

struct GenerationRequest {
    std::string task_type = "text2music";
    std::string caption;
    std::string global_caption;
    std::string lyrics;
    bool instrumental = false;
    std::string vocal_language;
    std::string keyscale;
    std::string timesignature;
    std::string instruction;
    std::string track;
    std::string lm_mode = "generate";
    std::string solver = "euler";
    std::string sampler_mode = "euler";
    std::string custom_timesteps;
    std::vector<float> timesteps;
    std::string audio_codes;
    std::string lm_negative_prompt = "NO USER INPUT";
    int64_t lm_seed = -1;
    int bpm = 0;
    float duration_seconds = -1.0f;
    int64_t seed = -1;
    std::vector<int64_t> seeds;
    int lm_batch_size = 1;
    int batch_size = 1;
    int inference_steps = 8;
    float guidance_scale = 7.0f;
    float cfg_interval_start = 0.0f;
    float cfg_interval_end = 1.0f;
    float velocity_norm_threshold = 0.0f;
    float velocity_ema_factor = 0.0f;
    float shift = 1.0f;
    bool dcw_enabled = true;
    std::string dcw_mode = "double";
    float dcw_scaler = 0.05f;
    float dcw_high_scaler = 0.02f;
    std::string dcw_wavelet = "haar";
    float audio_cover_strength = 1.0f;
    float cover_noise_strength = 0.0f;
    float repainting_start = 0.0f;
    float repainting_end = -1.0f;
    std::string chunk_mask_mode = "auto";
    int repaint_latent_crossfade_frames = 10;
    float repaint_wav_crossfade_sec = 0.0f;
    std::string repaint_mode = "balanced";
    float repaint_strength = 0.5f;
    float lm_temperature = 0.85f;
    float lm_cfg_scale = 2.0f;
    float lm_top_p = 0.9f;
    int lm_top_k = 0;
    bool thinking = true;
    bool use_cot_caption = true;
    bool use_cot_metas = true;
    bool use_cot_lyrics = false;
    bool use_cot_language = true;
    bool use_constrained_decoding = true;
    bool enable_normalization = true;
    float normalization_db = -1.0f;
    float fade_in_duration = 0.0f;
    float fade_out_duration = 0.0f;
    float latent_shift = 0.0f;
    float latent_rescale = 1.0f;
    int64_t retake_seed = -1;
    float retake_variance = 0.0f;
    AudioBuffer reference_audio;
    AudioBuffer source_audio;
};

struct GeneratedAudio {
    std::vector<float> planar_stereo;
    int sample_rate = 48000;
    int seed = -1;
    // Resolved lyric text from the LM planner for this specific take, when available.
    std::string lyrics;
    // Comma-separated audio-code IDs used for this take, when available.
    std::string audio_codes;
};

struct GenerationResult {
    std::vector<GeneratedAudio> audios;
    std::string error;
};

struct UnderstandingResult {
    std::string caption;
    std::string lyrics;
    std::string vocal_language;
    std::string keyscale;
    std::string timesignature;
    std::string audio_codes;
    int bpm = 0;
    float duration_seconds = 0.0f;
    std::string error;
};

using CancelCallback = std::function<bool()>;

struct ModelPaths;

class Engine {
public:
    explicit Engine(ModelPaths paths, EngineOptions options = {});
    ~Engine();

    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    Engine(Engine&&) noexcept;
    Engine& operator=(Engine&&) noexcept;

    std::expected<void, std::string> load();
    std::expected<GenerationResult, std::string> generate(
        const GenerationRequest& request, CancelCallback cancel = {});
    std::expected<UnderstandingResult, std::string> understand(
        const AudioBuffer& audio, CancelCallback cancel = {});
    const ModelPaths& model_paths() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace acestep
