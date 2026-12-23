#include <acestep/engine.hpp>

#include <yyjson.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct AudioFile {
    acestep::AudioBuffer audio;
    std::size_t frames = 0;
};

struct AudioMetrics {
    double duration_seconds = 0.0;
    double peak_abs = 0.0;
    double rms = 0.0;
    std::uint64_t sample_count = 0;
    std::uint64_t non_finite_samples = 0;
    std::uint64_t clipped_samples = 0;
};

std::uint16_t read_u16_le(const std::uint8_t* bytes) {
    return static_cast<std::uint16_t>(bytes[0]) |
           (static_cast<std::uint16_t>(bytes[1]) << 8);
}

std::uint32_t read_u32_le(const std::uint8_t* bytes) {
    return static_cast<std::uint32_t>(bytes[0]) |
           (static_cast<std::uint32_t>(bytes[1]) << 8) |
           (static_cast<std::uint32_t>(bytes[2]) << 16) |
           (static_cast<std::uint32_t>(bytes[3]) << 24);
}

void write_u16_le(std::ofstream& file, std::uint16_t value) {
    const char bytes[] = {
        static_cast<char>(value & 0xff),
        static_cast<char>((value >> 8) & 0xff),
    };
    file.write(bytes, sizeof(bytes));
}

void write_u32_le(std::ofstream& file, std::uint32_t value) {
    const char bytes[] = {
        static_cast<char>(value & 0xff),
        static_cast<char>((value >> 8) & 0xff),
        static_cast<char>((value >> 16) & 0xff),
        static_cast<char>((value >> 24) & 0xff),
    };
    file.write(bytes, sizeof(bytes));
}

AudioFile read_pcm16_wav(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("cannot open input WAV: " + path.string());
    }

    char riff[4]{};
    char wave[4]{};
    std::uint8_t size_bytes[4]{};
    if (!file.read(riff, 4) || !file.read(reinterpret_cast<char*>(size_bytes), 4) ||
        !file.read(wave, 4) || std::string(riff, 4) != "RIFF" ||
        std::string(wave, 4) != "WAVE") {
        throw std::runtime_error("input is not a RIFF/WAVE file: " + path.string());
    }

    std::uint16_t audio_format = 0;
    std::uint16_t channels = 0;
    std::uint16_t bits_per_sample = 0;
    std::uint16_t block_align = 0;
    std::uint32_t sample_rate = 0;
    std::vector<std::uint8_t> pcm;

    while (file) {
        char chunk_id[4]{};
        std::uint8_t chunk_size_bytes[4]{};
        if (!file.read(chunk_id, 4) ||
            !file.read(reinterpret_cast<char*>(chunk_size_bytes), 4)) {
            break;
        }
        const std::uint32_t chunk_size = read_u32_le(chunk_size_bytes);
        const auto chunk_start = file.tellg();
        if (chunk_start < 0) {
            throw std::runtime_error("invalid WAV chunk offset");
        }

        if (std::string(chunk_id, 4) == "fmt ") {
            if (chunk_size < 16) {
                throw std::runtime_error("WAV format chunk is too short");
            }
            std::uint8_t format_bytes[16]{};
            if (!file.read(reinterpret_cast<char*>(format_bytes), sizeof(format_bytes))) {
                throw std::runtime_error("truncated WAV format chunk");
            }
            audio_format = read_u16_le(format_bytes);
            channels = read_u16_le(format_bytes + 2);
            sample_rate = read_u32_le(format_bytes + 4);
            block_align = read_u16_le(format_bytes + 12);
            bits_per_sample = read_u16_le(format_bytes + 14);
        } else if (std::string(chunk_id, 4) == "data") {
            if (chunk_size > static_cast<std::uint32_t>(
                    (std::numeric_limits<std::streamsize>::max)())) {
                throw std::runtime_error("WAV data chunk is too large");
            }
            pcm.resize(chunk_size);
            if (!file.read(reinterpret_cast<char*>(pcm.data()),
                            static_cast<std::streamsize>(pcm.size()))) {
                throw std::runtime_error("truncated WAV data chunk");
            }
        }

        const auto next_chunk = chunk_start + static_cast<std::streamoff>(chunk_size) +
                                static_cast<std::streamoff>(chunk_size & 1u);
        file.clear();
        file.seekg(next_chunk);
        if (!file) {
            throw std::runtime_error("invalid WAV chunk size");
        }
    }

    if (audio_format != 1 || (channels != 1 && channels != 2) ||
        bits_per_sample != 16 || sample_rate == 0 ||
        block_align != channels * sizeof(std::int16_t) || pcm.empty()) {
        throw std::runtime_error("input WAV must be PCM16 mono or stereo");
    }
    const std::size_t frame_bytes = static_cast<std::size_t>(block_align);
    if (pcm.size() % frame_bytes != 0) {
        throw std::runtime_error("WAV data length is not frame-aligned");
    }

    AudioFile result;
    result.frames = pcm.size() / frame_bytes;
    result.audio.sample_rate = static_cast<int>(sample_rate);
    result.audio.interleaved_stereo.resize(result.frames * 2);
    for (std::size_t frame = 0; frame < result.frames; ++frame) {
        const std::size_t offset = frame * frame_bytes;
        const auto left_bits = read_u16_le(pcm.data() + offset);
        const auto left = static_cast<std::int16_t>(left_bits);
        const auto right = channels == 2
            ? static_cast<std::int16_t>(read_u16_le(pcm.data() + offset + 2))
            : left;
        result.audio.interleaved_stereo[frame * 2] =
            static_cast<float>(left) / 32768.0f;
        result.audio.interleaved_stereo[frame * 2 + 1] =
            static_cast<float>(right) / 32768.0f;
    }
    return result;
}

AudioMetrics measure_audio(const acestep::GeneratedAudio& audio) {
    if (audio.sample_rate <= 0 || audio.planar_stereo.empty() ||
        audio.planar_stereo.size() % 2 != 0) {
        throw std::runtime_error("engine returned an invalid stereo audio buffer");
    }

    AudioMetrics metrics;
    const std::size_t frames = audio.planar_stereo.size() / 2;
    metrics.duration_seconds = static_cast<double>(frames) / audio.sample_rate;
    metrics.sample_count = audio.planar_stereo.size();
    double sum_squares = 0.0;
    for (float sample : audio.planar_stereo) {
        if (!std::isfinite(sample)) {
            ++metrics.non_finite_samples;
            continue;
        }
        const double magnitude = std::abs(static_cast<double>(sample));
        metrics.peak_abs = std::max(metrics.peak_abs, magnitude);
        if (magnitude >= 1.0) {
            ++metrics.clipped_samples;
        }
        sum_squares += static_cast<double>(sample) * sample;
    }
    if (metrics.non_finite_samples == 0) {
        metrics.rms = std::sqrt(sum_squares / metrics.sample_count);
    }
    return metrics;
}

void write_pcm16_wav(const std::filesystem::path& path,
                     const acestep::GeneratedAudio& audio) {
    const std::size_t frames = audio.planar_stereo.size() / 2;
    const std::uint64_t data_bytes =
        static_cast<std::uint64_t>(frames) * 2 * sizeof(std::int16_t);
    if (data_bytes > std::numeric_limits<std::uint32_t>::max() - 36) {
        throw std::runtime_error("generated WAV exceeds RIFF size limit");
    }
    std::filesystem::create_directories(path.parent_path());
    std::ofstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("cannot create output WAV: " + path.string());
    }

    file.write("RIFF", 4);
    write_u32_le(file, static_cast<std::uint32_t>(36 + data_bytes));
    file.write("WAVEfmt ", 8);
    write_u32_le(file, 16);
    write_u16_le(file, 1);
    write_u16_le(file, 2);
    write_u32_le(file, static_cast<std::uint32_t>(audio.sample_rate));
    write_u32_le(file, static_cast<std::uint32_t>(audio.sample_rate * 4));
    write_u16_le(file, 4);
    write_u16_le(file, 16);
    file.write("data", 4);
    write_u32_le(file, static_cast<std::uint32_t>(data_bytes));

    for (std::size_t frame = 0; frame < frames; ++frame) {
        for (std::size_t channel = 0; channel < 2; ++channel) {
            const float sample = std::clamp(
                audio.planar_stereo[channel * frames + frame], -1.0f, 1.0f);
            const auto pcm = static_cast<std::int16_t>(sample * 32767.0f);
            write_u16_le(file, static_cast<std::uint16_t>(pcm));
        }
    }
    if (!file) {
        throw std::runtime_error("failed while writing output WAV: " + path.string());
    }
}

yyjson_val* object_value(yyjson_val* object, const char* key) {
    return object ? yyjson_obj_get(object, key) : nullptr;
}

std::string get_string(yyjson_val* object, const char* key,
                       const std::string& fallback = {}) {
    yyjson_val* value = object_value(object, key);
    if (!yyjson_is_str(value)) {
        return fallback;
    }
    return std::string(yyjson_get_str(value), yyjson_get_len(value));
}

double get_number(yyjson_val* object, const char* key, double fallback) {
    yyjson_val* value = object_value(object, key);
    return yyjson_is_num(value) ? yyjson_get_num(value) : fallback;
}

std::int64_t get_integer(yyjson_val* object, const char* key,
                         std::int64_t fallback) {
    yyjson_val* value = object_value(object, key);
    return yyjson_is_int(value) ? yyjson_get_sint(value) : fallback;
}

bool get_boolean(yyjson_val* object, const char* key, bool fallback) {
    yyjson_val* value = object_value(object, key);
    return yyjson_is_bool(value) ? yyjson_get_bool(value) : fallback;
}

std::string json_escape(const std::string& value) {
    std::string escaped;
    escaped.reserve(value.size() + 2);
    for (unsigned char ch : value) {
        switch (ch) {
        case '"': escaped += "\\\""; break;
        case '\\': escaped += "\\\\"; break;
        case '\b': escaped += "\\b"; break;
        case '\f': escaped += "\\f"; break;
        case '\n': escaped += "\\n"; break;
        case '\r': escaped += "\\r"; break;
        case '\t': escaped += "\\t"; break;
        default:
            if (ch < 0x20) {
                constexpr char hex[] = "0123456789abcdef";
                escaped += "\\u00";
                escaped += hex[ch >> 4];
                escaped += hex[ch & 0x0f];
            } else {
                escaped += static_cast<char>(ch);
            }
        }
    }
    return escaped;
}

void print_failure(const std::string& error) {
    std::cout << "RESULT {\"status\":\"failed\",\"technical_status\":\"failed\",\"quality_status\":\"not_assessed\",\"error\":\""
              << json_escape(error) << "\"}\n";
}

void print_generation_result(const std::string& case_id,
                             const std::string& task,
                             int sample_rate,
                             const AudioMetrics& metrics,
                             std::size_t audio_codes,
                             std::size_t lyric_characters,
                             double load_seconds,
                             double operation_seconds,
                             double expected_duration,
                             double requested_tolerance) {
    const double tolerance = requested_tolerance > 0.0
        ? requested_tolerance : std::max(0.6, expected_duration * 0.03);
    const bool duration_ok = expected_duration <= 0.0 ||
        std::abs(metrics.duration_seconds - expected_duration) <= tolerance;
    const bool audio_ok = metrics.non_finite_samples == 0 &&
        metrics.rms > 1.0e-5 && metrics.clipped_samples == 0 && duration_ok;
    const char* tech_status = audio_ok ? "passed" : "review";
    std::cout << std::fixed << std::setprecision(6)
              << "RESULT {\"status\":\"" << tech_status
              << "\",\"technical_status\":\"" << tech_status
              << "\",\"quality_status\":\"not_assessed\""
              << ",\"case_id\":\"" << json_escape(case_id)
              << "\",\"operation\":\"generate\",\"task_type\":\""
              << json_escape(task)
              << "\",\"duration_seconds\":" << metrics.duration_seconds
              << ",\"sample_rate_hz\":" << sample_rate
              << ",\"sample_count\":" << metrics.sample_count
              << ",\"peak_abs\":" << metrics.peak_abs
              << ",\"rms\":" << metrics.rms
              << ",\"non_finite_samples\":" << metrics.non_finite_samples
              << ",\"clipped_samples\":" << metrics.clipped_samples
              << ",\"audio_codes_count\":" << audio_codes
              << ",\"lyrics_characters\":" << lyric_characters
              << ",\"expected_duration_seconds\":" << expected_duration
              << ",\"duration_tolerance_seconds\":" << tolerance
              << ",\"load_seconds\":" << load_seconds
              << ",\"operation_seconds\":" << operation_seconds
              << ",\"duration_ok\":" << (duration_ok ? "true" : "false")
              << "}\n";
    if (!audio_ok) {
        std::cerr << "audio validation needs review: finite=" << metrics.non_finite_samples
                  << ", clipped=" << metrics.clipped_samples
                  << ", rms=" << metrics.rms
                  << ", duration_ok=" << (duration_ok ? "true" : "false") << '\n';
    }
}

void print_understand_result(const std::string& case_id,
                             const acestep::UnderstandingResult& result,
                             double load_seconds,
                             double operation_seconds) {
    std::size_t code_count = 0;
    if (!result.audio_codes.empty()) {
        code_count = 1 + static_cast<std::size_t>(
            std::count(result.audio_codes.begin(), result.audio_codes.end(), ','));
    }
    std::cout << std::fixed << std::setprecision(3)
              << "RESULT {\"status\":\"passed\",\"technical_status\":\"passed\",\"quality_status\":\"not_assessed\",\"case_id\":\""
              << json_escape(case_id)
              << "\",\"operation\":\"understand\",\"duration_seconds\":"
              << result.duration_seconds
              << ",\"bpm\":" << result.bpm
              << ",\"keyscale\":\"" << json_escape(result.keyscale)
              << "\",\"timesignature\":\"" << json_escape(result.timesignature)
              << "\",\"vocal_language\":\"" << json_escape(result.vocal_language)
              << "\",\"caption\":\"" << json_escape(result.caption)
              << "\",\"lyrics\":\"" << json_escape(result.lyrics)
              << "\",\"caption_characters\":" << result.caption.size()
              << ",\"lyrics_characters\":" << result.lyrics.size()
              << ",\"audio_codes_count\":" << code_count
              << ",\"load_seconds\":" << load_seconds
              << ",\"operation_seconds\":" << operation_seconds
              << "}\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "usage: acestep_engine_task_test <case.json> <gguf-root> "
                     "<input.wav|-> <output.wav|->\n";
        return 2;
    }

    yyjson_doc* case_document = nullptr;
    try {
        yyjson_read_err read_error{};
        case_document = yyjson_read_file(argv[1], 0, nullptr, &read_error);
        if (!case_document) {
            throw std::runtime_error(std::string("cannot read case JSON: ") +
                                     (read_error.msg ? read_error.msg : "unknown JSON error"));
        }
        yyjson_val* root = yyjson_doc_get_root(case_document);
        const std::string case_id = get_string(root, "id");
        const std::string operation = get_string(root, "operation", "generate");
        const std::string task = get_string(root, "task_type", "text2music");
        if (case_id.empty()) {
            throw std::runtime_error("case JSON is missing its id");
        }

        const std::filesystem::path model_root(argv[2]);
        yyjson_val* models = object_value(root, "models");
        const auto model_path = [&](const char* role, const char* folder) {
            const std::string name = get_string(models, role);
            if (name.empty()) {
                throw std::runtime_error(std::string("case JSON is missing model ") + role);
            }
            const std::filesystem::path path = model_root / folder / name;
            if (!std::filesystem::is_regular_file(path)) {
                throw std::runtime_error("model file not found: " + path.string());
            }
            return path.string();
        };

        acestep::ModelPaths paths{
            model_path("lm", "lm"),
            model_path("text_encoder", "text-encoder"),
            model_path("dit", "dit"),
            model_path("vae", "vae"),
        };
        acestep::EngineOptions options;
        options.max_sequence_length = static_cast<int>(
            get_integer(root, "max_sequence_length", 8192));
        options.max_batch = 1;
        options.keep_loaded = false;
        options.use_flash_attention = get_boolean(root, "use_flash_attention", true);
        options.use_batch_cfg = get_boolean(root, "use_batch_cfg", true);
        acestep::Engine engine(std::move(paths), options);

        const auto load_start = std::chrono::steady_clock::now();
        auto loaded = engine.load();
        const auto load_end = std::chrono::steady_clock::now();
        if (!loaded) {
            throw std::runtime_error("engine load failed: " + loaded.error());
        }
        const double load_seconds =
            std::chrono::duration<double>(load_end - load_start).count();

        const std::filesystem::path input_path(argv[3]);
        const bool has_input = std::string(argv[3]) != "-";
        AudioFile input;
        if (has_input) {
            input = read_pcm16_wav(input_path);
        }

        const auto operation_start = std::chrono::steady_clock::now();
        if (operation == "understand") {
            if (!has_input) {
                throw std::runtime_error("understand operation requires an input WAV");
            }
            auto understood = engine.understand(input.audio);
            const auto operation_end = std::chrono::steady_clock::now();
            if (!understood) {
                throw std::runtime_error("understand failed: " + understood.error());
            }
            print_understand_result(
                case_id, *understood, load_seconds,
                std::chrono::duration<double>(operation_end - operation_start).count());
            yyjson_doc_free(case_document);
            return 0;
        }
        if (operation != "generate") {
            throw std::runtime_error("unsupported operation: " + operation);
        }
        const bool use_source = get_boolean(root, "source_audio", false);
        const bool use_reference = get_boolean(root, "reference_audio", false);
        if ((use_source || use_reference) && !has_input) {
            throw std::runtime_error("case requires an input WAV but none was provided");
        }
        if (!use_source && !use_reference) {
            if (has_input) {
                throw std::runtime_error("unexpected input WAV for a text-only case");
            }
        }

        acestep::GenerationRequest request;
        request.task_type = task;
        request.caption = get_string(root, "caption");
        request.lyrics = get_string(root, "lyrics");
        request.instrumental = get_boolean(root, "instrumental", false);
        request.vocal_language = get_string(root, "vocal_language", "unknown");
        request.keyscale = get_string(root, "keyscale", "C major");
        request.timesignature = get_string(root, "timesignature", "4/4");
        request.track = get_string(root, "track");
        request.duration_seconds = static_cast<float>(
            get_number(root, "duration_seconds", 10.0));
        request.inference_steps = static_cast<int>(
            get_integer(root, "inference_steps", 8));
        request.guidance_scale = static_cast<float>(
            get_number(root, "guidance_scale", 1.0));
        request.shift = static_cast<float>(get_number(root, "shift", 3.0));
        request.seed = get_integer(root, "seed", 20261222);
        request.thinking = get_boolean(root, "thinking", false);
        request.dcw_enabled = get_boolean(root, "dcw_enabled", request.dcw_enabled);
        request.use_constrained_decoding =
            get_boolean(root, "use_constrained_decoding", true);
        request.audio_cover_strength = static_cast<float>(
            get_number(root, "audio_cover_strength", 1.0));
        request.cover_noise_strength = static_cast<float>(
            get_number(root, "cover_noise_strength", 0.0));
        request.repainting_start = static_cast<float>(
            get_number(root, "repainting_start", 0.0));
        request.repainting_end = static_cast<float>(
            get_number(root, "repainting_end", -1.0));
        request.chunk_mask_mode = get_string(root, "chunk_mask_mode", "auto");
        request.repaint_mode = get_string(root, "repaint_mode", "balanced");
        request.repaint_strength = static_cast<float>(
            get_number(root, "repaint_strength", 0.5));
        request.repaint_latent_crossfade_frames = static_cast<int>(
            get_integer(root, "repaint_latent_crossfade_frames", 10));
        request.repaint_wav_crossfade_sec = static_cast<float>(
            get_number(root, "repaint_wav_crossfade_sec", 0.0));
        if (use_source) {
            request.source_audio = input.audio;
        }
        if (use_reference) {
            request.reference_audio = input.audio;
        }

        const auto source_duration = has_input
            ? static_cast<double>(input.frames) / input.audio.sample_rate
            : 0.0;
        if (get_boolean(root, "repainting_start_from_source_end", false)) {
            if (!use_source) {
                throw std::runtime_error(
                    "repainting_start_from_source_end requires source audio");
            }
            request.repainting_start = static_cast<float>(source_duration);
            request.repainting_end = static_cast<float>(
                source_duration + get_number(root, "repainting_end_offset_seconds", 0.0));
        }
        double expected_duration = get_number(root, "expected_duration_seconds", -1.0);
        if (expected_duration < 0.0) {
            expected_duration = use_source ? source_duration : request.duration_seconds;
            if (task == "repaint" && request.repainting_end > expected_duration) {
                expected_duration = request.repainting_end;
            }
        }

        auto generated = engine.generate(request);
        const auto operation_end = std::chrono::steady_clock::now();
        if (!generated) {
            throw std::runtime_error("generation failed: " + generated.error());
        }
        if (generated->audios.size() != 1) {
            throw std::runtime_error("expected exactly one generated audio result");
        }

        const auto& audio = generated->audios.front();
        const AudioMetrics metrics = measure_audio(audio);
        const std::filesystem::path output_path(argv[4]);
        if (std::string(argv[4]) == "-") {
            throw std::runtime_error("generation operation requires an output WAV path");
        }
        write_pcm16_wav(output_path, audio);

        std::size_t code_count = 0;
        if (!audio.audio_codes.empty()) {
            code_count = 1 + static_cast<std::size_t>(
                std::count(audio.audio_codes.begin(), audio.audio_codes.end(), ','));
        }
        print_generation_result(
            case_id, task, audio.sample_rate, metrics, code_count, audio.lyrics.size(),
            load_seconds,
            std::chrono::duration<double>(operation_end - operation_start).count(),
            expected_duration,
            get_number(root, "duration_tolerance_seconds", -1.0));
        const bool review = metrics.non_finite_samples != 0 ||
            metrics.clipped_samples != 0 || metrics.rms <= 1.0e-5 ||
            (expected_duration > 0.0 &&
             std::abs(metrics.duration_seconds - expected_duration) >
                 (get_number(root, "duration_tolerance_seconds", -1.0) > 0.0
                    ? get_number(root, "duration_tolerance_seconds", -1.0)
                    : std::max(0.6, expected_duration * 0.03)));
        yyjson_doc_free(case_document);
        return review ? 1 : 0;
    } catch (const std::exception& error) {
        print_failure(error.what());
        if (case_document) {
            yyjson_doc_free(case_document);
        }
        return 1;
    }
}
