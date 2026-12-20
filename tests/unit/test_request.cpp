#include "request.h"

#include <cassert>
#include <string>

int main() {
    AceRequest request;
    const char* json = R"({
        "audio_codes": "1,2,3",
        "retake_seed": 99,
        "retake_variance": 0.25,
        "chunk_mask_mode": "explicit",
        "repaint_latent_crossfade_frames": 12,
        "repaint_wav_crossfade_sec": 0.2,
        "repaint_mode": "conservative",
        "repaint_strength": 0.8,
        "global_caption": "full song context",
        "instruction": "Custom instruction",
        "lm_seed": 42,
        "lm_negative_prompt": "avoid noise",
        "cfg_interval_start": 0.2,
        "cfg_interval_end": 0.8,
        "velocity_norm_threshold": 2.0,
        "velocity_ema_factor": 0.1
        ,"use_cot_metas": false
        ,"use_cot_lyrics": true
        ,"use_cot_language": false
            ,"sampler_mode": "heun"
            ,"timesteps": [1.0, 0.5, 0.0]
    })";
    assert(request_parse_json(&request, json));
    assert(request.audio_codes == "1,2,3");
    assert(request.retake_seed == 99);
    assert(request.retake_variance == 0.25f);
    assert(request.chunk_mask_mode == "explicit");
    assert(request.repaint_latent_crossfade_frames == 12);
    assert(request.repaint_wav_crossfade_sec == 0.2f);
    assert(request.repaint_mode == "conservative");
    assert(request.repaint_strength == 0.8f);
    assert(request.global_caption == "full song context");
    assert(request.instruction == "Custom instruction");
    assert(request.lm_seed == 42);
    assert(request.lm_negative_prompt == "avoid noise");
    assert(request.cfg_interval_start == 0.2f);
    assert(request.cfg_interval_end == 0.8f);
    assert(request.velocity_norm_threshold == 2.0f);
    assert(request.velocity_ema_factor == 0.1f);
    assert(!request.use_cot_metas);
    assert(request.use_cot_lyrics);
    assert(!request.use_cot_language);
        assert(request.sampler_mode == "heun");
        assert(request.custom_timesteps == "1,0.5,0");

    const std::string roundtrip = request_to_json(&request, false);
    assert(roundtrip.find("audio_codes") != std::string::npos);
    assert(roundtrip.find("cfg_interval_start") != std::string::npos);
    assert(roundtrip.find("velocity_ema_factor") != std::string::npos);
    assert(roundtrip.find("retake_seed") != std::string::npos);
    assert(roundtrip.find("repaint_latent_crossfade_frames") != std::string::npos);

    AceRequest defaults;
    request_init(&defaults);
    assert(defaults.inference_steps == 8);
    assert(defaults.guidance_scale == 7.0f);
    assert(defaults.shift == 1.0f);
    assert(defaults.dcw_mode == "double");
    assert(defaults.dcw_scaler == 0.05f);
    assert(defaults.dcw_high_scaler == 0.02f);
    return 0;
}
