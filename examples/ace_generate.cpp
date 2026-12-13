#include <acestep/engine.hpp>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

struct WavData {
    std::vector<float> stereo;
    int sample_rate = 0;
};

template <typename T>
bool read_value(std::ifstream& file, T* value) {
    return static_cast<bool>(file.read(reinterpret_cast<char*>(value), sizeof(T)));
}

bool read_wav(const std::string& path, WavData* output) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return false;
    }

    char riff[4]{};
    char wave[4]{};
    uint32_t riff_size = 0;
    if (!file.read(riff, 4) || !read_value(file, &riff_size) ||
        !file.read(wave, 4) || std::string(riff, 4) != "RIFF" ||
        std::string(wave, 4) != "WAVE") {
        return false;
    }

    uint16_t channels = 0;
    uint16_t bits_per_sample = 0;
    uint16_t audio_format = 0;
    uint32_t sample_rate = 0;
    std::vector<uint8_t> pcm;
    while (file) {
        char chunk_id[4]{};
        uint32_t chunk_size = 0;
        if (!file.read(chunk_id, 4) || !read_value(file, &chunk_size)) {
            break;
        }
        if (std::string(chunk_id, 4) == "fmt ") {
            uint32_t byte_rate = 0;
            uint16_t block_align = 0;
            if (!read_value(file, &audio_format) || !read_value(file, &channels) ||
                !read_value(file, &sample_rate) || !read_value(file, &byte_rate) ||
                !read_value(file, &block_align) || !read_value(file, &bits_per_sample)) {
                return false;
            }
            if (chunk_size > 16) {
                file.seekg(static_cast<std::streamoff>(chunk_size - 16), std::ios::cur);
            }
        } else if (std::string(chunk_id, 4) == "data") {
            pcm.resize(chunk_size);
            if (!file.read(reinterpret_cast<char*>(pcm.data()), chunk_size)) {
                return false;
            }
        } else {
            file.seekg(static_cast<std::streamoff>(chunk_size), std::ios::cur);
        }
        if ((chunk_size & 1u) != 0) {
            file.seekg(1, std::ios::cur);
        }
    }

    if (audio_format != 1 || (channels != 1 && channels != 2) ||
        bits_per_sample != 16 || sample_rate == 0 || pcm.empty()) {
        return false;
    }

    const size_t frame_count = pcm.size() / (channels * sizeof(int16_t));
    std::vector<float> source(frame_count * 2);
    const auto* samples = reinterpret_cast<const int16_t*>(pcm.data());
    for (size_t frame = 0; frame < frame_count; ++frame) {
        const float left = samples[frame * channels] / 32768.0f;
        const float right = channels == 2 ? samples[frame * channels + 1] / 32768.0f : left;
        source[frame * 2] = left;
        source[frame * 2 + 1] = right;
    }

    output->stereo = std::move(source);
    output->sample_rate = static_cast<int>(sample_rate);
    return true;
}

void write_u16(std::ofstream& file, uint16_t value) {
    file.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

void write_u32(std::ofstream& file, uint32_t value) {
    file.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

bool write_wav(const std::string& path, const acestep::GeneratedAudio& audio) {
    if (audio.sample_rate <= 0 || audio.planar_stereo.empty() ||
        audio.planar_stereo.size() % 2 != 0) {
        return false;
    }
    const uint32_t frames = static_cast<uint32_t>(audio.planar_stereo.size() / 2);
    const uint32_t data_size = frames * 2 * sizeof(int16_t);
    std::ofstream file(path, std::ios::binary);
    if (!file) {
        return false;
    }
    file.write("RIFF", 4);
    write_u32(file, 36 + data_size);
    file.write("WAVEfmt ", 8);
    write_u32(file, 16);
    write_u16(file, 1);
    write_u16(file, 2);
    write_u32(file, static_cast<uint32_t>(audio.sample_rate));
    write_u32(file, static_cast<uint32_t>(audio.sample_rate * 2 * sizeof(int16_t)));
    write_u16(file, 2 * sizeof(int16_t));
    write_u16(file, 16);
    file.write("data", 4);
    write_u32(file, data_size);
    for (uint32_t frame = 0; frame < frames; ++frame) {
        for (int channel = 0; channel < 2; ++channel) {
            const float value = std::clamp(audio.planar_stereo[channel * frames + frame], -1.0f, 1.0f);
            const int16_t sample = static_cast<int16_t>(value * 32767.0f);
            write_u16(file, static_cast<uint16_t>(sample));
        }
    }
    return static_cast<bool>(file);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 7) {
        std::cerr << "usage: acestep_generate_example <lm.gguf> <dit.gguf> "
                     "<text-encoder.gguf> <vae.gguf> <reference.wav|-> <output.wav> "
                     "[caption] [lyrics] [sampler_mode] [language] [bpm] [key] [meter] [duration] [instrumental] [seed] [steps] [guidance] [shift] [thinking]\n";
        return 2;
    }

    WavData reference;
    const bool has_reference_audio = std::string(argv[5]) != "-";
    if (has_reference_audio && !read_wav(argv[5], &reference)) {
        std::cerr << "failed to read 16-bit PCM WAV reference: " << argv[5] << '\n';
        return 1;
    }

    acestep::ModelPaths paths{argv[1], argv[3], argv[2], argv[4]};
    acestep::EngineOptions options;
    options.keep_loaded = false;
    options.max_sequence_length = 4096;
    options.max_batch = 1;
    acestep::Engine engine(std::move(paths), options);

    acestep::GenerationRequest request;
    request.caption = argc > 7 ? argv[7] : "dramatic electronic song with a deep theatrical male vocal, dark character delivery, and aggressive energy";
    request.lyrics = argc > 8 ? argv[8] : "[Verse]\nA voice across the night\n[Chorus]\nWe rise into the light";
    request.duration_seconds = argc > 14 ? std::stof(argv[14]) : 30.0f;
    request.seed = argc > 16 ? std::stoll(argv[16]) : 123456;
    request.sampler_mode = argc > 9 ? argv[9] : "euler";
    request.inference_steps = argc > 17 ? std::stoi(argv[17]) : 8;
    request.guidance_scale = argc > 18 ? std::stof(argv[18]) : 7.0f;
    request.shift = argc > 19 ? std::stof(argv[19]) : 1.0f;
    request.vocal_language = argc > 10 ? argv[10] : "en";
    request.bpm = argc > 11 ? std::stoi(argv[11]) : 120;
    request.keyscale = argc > 12 ? argv[12] : "C major";
    request.timesignature = argc > 13 ? argv[13] : "4/4";
    if (argc > 15 && std::string(argv[15]) == "instrumental") {
        request.instrumental = true;
        request.lyrics = "[Instrumental]";
    }
    request.thinking = argc > 20 && std::string(argv[20]) == "thinking";
    request.lm_batch_size = 1;
    request.batch_size = 1;
    if (has_reference_audio) {
        request.reference_audio.interleaved_stereo = std::move(reference.stereo);
        request.reference_audio.sample_rate = reference.sample_rate;
    }

    const auto result = engine.generate(request);
    if (!result) {
        std::cerr << "generation failed: " << result.error() << '\n';
        return 1;
    }
    if (result->audios.empty() || !write_wav(argv[6], result->audios.front())) {
        std::cerr << "failed to write generated WAV: " << argv[6] << '\n';
        return 1;
    }
    std::cout << "generated " << argv[6] << " with seed " << result->audios.front().seed << '\n';
    return 0;
}
