#include <acestep/engine.hpp>
#include "acestep/profile.h"
#include <yyjson.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

#ifndef ACESTEP_BENCHMARK_BACKEND
#define ACESTEP_BENCHMARK_BACKEND "unknown"
#endif
#ifndef ACESTEP_BENCHMARK_COMPILER
#define ACESTEP_BENCHMARK_COMPILER "unknown"
#endif
#ifndef ACESTEP_BENCHMARK_REVISION
#define ACESTEP_BENCHMARK_REVISION "unknown"
#endif
#ifndef ACESTEP_BENCHMARK_PROFILING
#define ACESTEP_BENCHMARK_PROFILING 0
#endif

namespace {

struct Arguments {
    std::string case_path;
    std::string lm_path;
    std::string text_encoder_path;
    std::string dit_path;
    std::string vae_path;
    std::string output_path;
    std::string save_wav_path;
    std::string residency = "keep-loaded";
    int runs = 3;
    int warmup_runs = 1;
    int threads = 0;
    int max_seq = 8192;
    bool use_flash_attention = true;
};

struct BenchmarkCase {
    std::string id;
    acestep::GenerationRequest request;
};

struct StageEvent {
    std::string stage;
    double elapsed_ms = 0.0;
};

struct AudioMetrics {
    double duration_seconds = 0.0;
    double peak_abs = 0.0;
    double rms = 0.0;
    int64_t non_finite_samples = 0;
    int64_t clipped_samples = 0;
    std::string pcm_fnv1a_64;
    int64_t audio_codes_count = 0;
};

struct Run {
    double seconds = 0.0;
    int64_t audio_samples = 0;
    int sample_rate = 0;
    int seed = -1;
    AudioMetrics audio_metrics;
    std::vector<StageEvent> stages;
};

struct ProfileCollector {
    std::mutex mutex;
    std::vector<StageEvent>* active_target = nullptr;

    void set_target(std::vector<StageEvent>* target) {
        std::lock_guard<std::mutex> lock(mutex);
        active_target = target;
    }

    static void sink(const char* operation, double elapsed_ms, void* user_data) {
        if (!operation || !user_data) {
            return;
        }
        auto* self = static_cast<ProfileCollector*>(user_data);
        std::lock_guard<std::mutex> lock(self->mutex);
        if (self->active_target) {
            self->active_target->push_back({operation, elapsed_ms});
        }
    }
};

void set_env_var(const char* name, const std::string& value) {
#if defined(_WIN32)
    _putenv_s(name, value.c_str());
#else
    setenv(name, value.c_str(), 1);
#endif
}

void print_usage(std::ostream& output) {
    output << "Usage: acestep-benchmark --case <json> --lm <gguf> "
              "--text-encoder <gguf> --dit <gguf> --vae <gguf> [options]\n"
              "\n"
              "Options:\n"
              "  --runs <count>          Measured generations (default: 3)\n"
              "  --warmup-runs <count>   Warmup generations (default: 1)\n"
              "  --residency <mode>      keep-loaded (default), strict, cache-vae,\n"
              "                          cache-text-vae, or cache-small\n"
              "  --threads <count>       Override ACESTEP_CPU_THREADS before init\n"
              "  --max-seq <tokens>      LM KV cache sequence length (default: 8192)\n"
              "  --no-flash-attention    Disable Flash Attention for A/B comparison\n"
              "  --save-wav <path>       Write run 1 stereo audio as 16-bit PCM WAV\n"
              "  --output <json>         Write report to a file instead of stdout\n"
              "  --help                  Show this help\n";
}

bool parse_positive_int(const std::string& value, const char* name, int* result,
                        std::string* error, bool allow_zero = false) {
    try {
        size_t parsed = 0;
        const long long number = std::stoll(value, &parsed);
        if (parsed != value.size() || number < (allow_zero ? 0 : 1) ||
            number > std::numeric_limits<int>::max()) {
            *error = std::string("Invalid value for ") + name + ": " + value;
            return false;
        }
        *result = static_cast<int>(number);
        return true;
    } catch (const std::exception&) {
        *error = std::string("Invalid value for ") + name + ": " + value;
        return false;
    }
}

bool parse_arguments(int argc, char** argv, Arguments* args, std::string* error) {
    for (int i = 1; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--help" || option == "-h") {
            print_usage(std::cout);
            return false;
        }
        if (option == "--no-flash-attention") {
            args->use_flash_attention = false;
            continue;
        }
        if (i + 1 >= argc) {
            *error = "Missing value for " + option;
            return false;
        }
        const std::string value = argv[++i];
        if (option == "--case") {
            args->case_path = value;
        } else if (option == "--lm") {
            args->lm_path = value;
        } else if (option == "--text-encoder") {
            args->text_encoder_path = value;
        } else if (option == "--dit") {
            args->dit_path = value;
        } else if (option == "--vae") {
            args->vae_path = value;
        } else if (option == "--output") {
            args->output_path = value;
        } else if (option == "--save-wav") {
            args->save_wav_path = value;
        } else if (option == "--residency") {
            if (value != "keep-loaded" && value != "strict" && value != "cache-vae" &&
                value != "cache-text-vae" && value != "cache-small") {
                *error = "Invalid value for --residency: " + value;
                return false;
            }
            args->residency = value;
        } else if (option == "--runs") {
            if (!parse_positive_int(value, "--runs", &args->runs, error)) {
                return false;
            }
        } else if (option == "--warmup-runs") {
            if (!parse_positive_int(value, "--warmup-runs", &args->warmup_runs, error, true)) {
                return false;
            }
        } else if (option == "--threads") {
            if (!parse_positive_int(value, "--threads", &args->threads, error)) {
                return false;
            }
        } else if (option == "--max-seq") {
            if (!parse_positive_int(value, "--max-seq", &args->max_seq, error)) {
                return false;
            }
        } else {
            *error = "Unknown option: " + option;
            return false;
        }
    }

    if (args->case_path.empty() || args->lm_path.empty() ||
        args->text_encoder_path.empty() || args->dit_path.empty() ||
        args->vae_path.empty()) {
        *error = "The --case, --lm, --text-encoder, --dit, and --vae options are required.";
        return false;
    }
    return true;
}

bool require_string(yyjson_val* object, const char* key, std::string* output,
                    std::string* error) {
    const yyjson_val* value = yyjson_obj_get(object, key);
    if (!value || !yyjson_is_str(value)) {
        *error = std::string("Benchmark case field '") + key + "' must be a string.";
        return false;
    }
    output->assign(yyjson_get_str(value), yyjson_get_len(value));
    return true;
}

bool require_number(yyjson_val* object, const char* key, double* output,
                    std::string* error) {
    const yyjson_val* value = yyjson_obj_get(object, key);
    if (!value || !yyjson_is_num(value)) {
        *error = std::string("Benchmark case field '") + key + "' must be numeric.";
        return false;
    }
    *output = yyjson_get_num(value);
    if (!std::isfinite(*output)) {
        *error = std::string("Benchmark case field '") + key + "' must be finite.";
        return false;
    }
    return true;
}

bool require_integer(yyjson_val* object, const char* key, int64_t* output,
                     std::string* error) {
    const yyjson_val* value = yyjson_obj_get(object, key);
    if (!value || !yyjson_is_int(value)) {
        *error = std::string("Benchmark case field '") + key + "' must be an integer.";
        return false;
    }
    *output = yyjson_get_sint(value);
    return true;
}

bool require_bool(yyjson_val* object, const char* key, bool* output,
                  std::string* error) {
    const yyjson_val* value = yyjson_obj_get(object, key);
    if (!value || !yyjson_is_bool(value)) {
        *error = std::string("Benchmark case field '") + key + "' must be boolean.";
        return false;
    }
    *output = yyjson_get_bool(value);
    return true;
}

bool load_case(const std::string& path, BenchmarkCase* benchmark_case,
               std::string* error) {
    yyjson_read_err read_error{};
    yyjson_doc* document = yyjson_read_file(path.c_str(), 0, nullptr, &read_error);
    if (!document) {
        *error = "Could not read benchmark case '" + path + "': " + read_error.msg;
        return false;
    }

    const auto release_document = [&document]() { yyjson_doc_free(document); };
    yyjson_val* root = yyjson_doc_get_root(document);
    if (!root || !yyjson_is_obj(root)) {
        *error = "Benchmark case root must be a JSON object.";
        release_document();
        return false;
    }

    int64_t integer = 0;
    double value = 0.0;
    auto& request = benchmark_case->request;
    bool valid = require_integer(root, "schema_version", &integer, error);
    if (valid && integer != 1) {
        *error = "Unsupported benchmark case schema_version.";
        valid = false;
    }
    valid = valid &&
        require_string(root, "case_id", &benchmark_case->id, error) &&
        require_string(root, "task_type", &request.task_type, error) &&
        require_string(root, "caption", &request.caption, error) &&
        require_string(root, "lyrics", &request.lyrics, error) &&
        require_string(root, "vocal_language", &request.vocal_language, error) &&
        require_string(root, "keyscale", &request.keyscale, error) &&
        require_string(root, "timesignature", &request.timesignature, error) &&
        require_integer(root, "bpm", &integer, error);
    if (valid) {
        if (integer < std::numeric_limits<int>::min() ||
            integer > std::numeric_limits<int>::max()) {
            *error = "Benchmark case field 'bpm' is outside the supported integer range.";
            valid = false;
        } else {
            request.bpm = static_cast<int>(integer);
        }
    }
    valid = valid && require_number(root, "duration", &value, error);
    if (valid) {
        request.duration_seconds = static_cast<float>(value);
        if (!std::isfinite(request.duration_seconds)) {
            *error = "Benchmark case field 'duration' is outside the supported numeric range.";
            valid = false;
        }
    }
    valid = valid && require_integer(root, "seed", &integer, error);
    if (valid) {
        request.seed = integer;
        request.lm_seed = integer;
    }
    valid = valid && require_integer(root, "inference_steps", &integer, error);
    if (valid) {
        if (integer < std::numeric_limits<int>::min() ||
            integer > std::numeric_limits<int>::max()) {
            *error = "Benchmark case field 'inference_steps' is outside the supported integer range.";
            valid = false;
        } else {
            request.inference_steps = static_cast<int>(integer);
        }
    }
    valid = valid && require_number(root, "guidance_scale", &value, error);
    if (valid) {
        request.guidance_scale = static_cast<float>(value);
        if (!std::isfinite(request.guidance_scale)) {
            *error = "Benchmark case field 'guidance_scale' is outside the supported numeric range.";
            valid = false;
        }
    }
    valid = valid && require_number(root, "shift", &value, error);
    if (valid) {
        request.shift = static_cast<float>(value);
        if (!std::isfinite(request.shift)) {
            *error = "Benchmark case field 'shift' is outside the supported numeric range.";
            valid = false;
        }
    }
    valid = valid && require_number(root, "lm_temperature", &value, error);
    if (valid) {
        request.lm_temperature = static_cast<float>(value);
        if (!std::isfinite(request.lm_temperature)) {
            *error = "Benchmark case field 'lm_temperature' is outside the supported numeric range.";
            valid = false;
        }
    }
    valid = valid && require_number(root, "lm_cfg_scale", &value, error);
    if (valid) {
        request.lm_cfg_scale = static_cast<float>(value);
        if (!std::isfinite(request.lm_cfg_scale)) {
            *error = "Benchmark case field 'lm_cfg_scale' is outside the supported numeric range.";
            valid = false;
        }
    }
    valid = valid && require_bool(root, "thinking", &request.thinking, error) &&
        require_bool(root, "use_cot_caption", &request.use_cot_caption, error) &&
        require_bool(root, "use_cot_metas", &request.use_cot_metas, error) &&
        require_bool(root, "use_cot_language", &request.use_cot_language, error) &&
        require_bool(root, "use_constrained_decoding", &request.use_constrained_decoding, error);

    release_document();
    if (!valid) {
        return false;
    }
    if (benchmark_case->id.empty() || request.task_type != "text2music" ||
        request.caption.empty() || request.duration_seconds <= 0.0f ||
        request.duration_seconds > 600.0f || request.inference_steps <= 0 ||
        request.inference_steps > 100 || request.shift <= 0.0f ||
        request.guidance_scale < 0.0f || request.seed < -1 ||
        request.lm_temperature < 0.0f || request.lm_temperature > 2.0f ||
        request.lm_cfg_scale < 0.0f || request.bpm < 0 || request.bpm > 1000) {
        *error = "Benchmark case has an unsupported task or invalid ID, caption, duration, steps, shift, LM settings, or BPM.";
        return false;
    }
    request.lm_mode = "generate";
    return true;
}

int64_t count_csv_items(const std::string& csv) {
    if (csv.empty()) {
        return 0;
    }
    int64_t count = 1;
    for (char c : csv) {
        if (c == ',') {
            ++count;
        }
    }
    return count;
}

AudioMetrics compute_audio_metrics(const acestep::GeneratedAudio& audio) {
    AudioMetrics m;
    const size_t frames = audio.planar_stereo.size() / 2;
    if (audio.sample_rate > 0) {
        m.duration_seconds = static_cast<double>(frames) / static_cast<double>(audio.sample_rate);
    }
    m.audio_codes_count = count_csv_items(audio.audio_codes);

    double sum_sq = 0.0;
    size_t finite_count = 0;
    uint64_t hash = 14695981039346656037ULL;
    for (float sample : audio.planar_stereo) {
        uint32_t bits = 0;
        std::memcpy(&bits, &sample, sizeof(bits));
        for (int b = 0; b < 4; ++b) {
            hash ^= static_cast<uint64_t>((bits >> (b * 8)) & 0xFFu);
            hash *= 1099511628211ULL;
        }
        if (!std::isfinite(sample)) {
            ++m.non_finite_samples;
            continue;
        }
        const double abs_s = std::abs(static_cast<double>(sample));
        if (abs_s > m.peak_abs) {
            m.peak_abs = abs_s;
        }
        if (abs_s > 1.0) {
            ++m.clipped_samples;
        }
        sum_sq += abs_s * abs_s;
        ++finite_count;
    }
    if (finite_count > 0) {
        m.rms = std::sqrt(sum_sq / static_cast<double>(finite_count));
    }
    std::ostringstream hex;
    hex << std::hex << std::setw(16) << std::setfill('0') << hash;
    m.pcm_fnv1a_64 = hex.str();
    return m;
}

bool write_wav_pcm16(const std::string& path, const acestep::GeneratedAudio& audio, std::string* error) {
    const uint32_t frames = static_cast<uint32_t>(audio.planar_stereo.size() / 2);
    const uint16_t channels = 2;
    const uint16_t bits_per_sample = 16;
    const uint32_t sample_rate = static_cast<uint32_t>(audio.sample_rate > 0 ? audio.sample_rate : 48000);
    const uint32_t byte_rate = sample_rate * channels * (bits_per_sample / 8);
    const uint16_t block_align = channels * (bits_per_sample / 8);
    const uint32_t data_bytes = frames * block_align;
    const uint32_t riff_size = 36 + data_bytes;

    std::ofstream out(path, std::ios::binary);
    if (!out) {
        *error = "Could not open WAV path for writing: " + path;
        return false;
    }
    auto write_u16 = [&](uint16_t v) { out.write(reinterpret_cast<const char*>(&v), 2); };
    auto write_u32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };

    out.write("RIFF", 4);
    write_u32(riff_size);
    out.write("WAVE", 4);
    out.write("fmt ", 4);
    write_u32(16);
    write_u16(1);
    write_u16(channels);
    write_u32(sample_rate);
    write_u32(byte_rate);
    write_u16(block_align);
    write_u16(bits_per_sample);
    out.write("data", 4);
    write_u32(data_bytes);

    std::vector<int16_t> interleaved(static_cast<size_t>(frames) * 2);
    for (uint32_t i = 0; i < frames; ++i) {
        for (int ch = 0; ch < 2; ++ch) {
            float v = audio.planar_stereo[static_cast<size_t>(ch) * frames + i];
            if (!std::isfinite(v)) {
                v = 0.0f;
            }
            v = std::clamp(v, -1.0f, 1.0f);
            interleaved[static_cast<size_t>(i) * 2 + ch] = static_cast<int16_t>(std::lrintf(v * 32767.0f));
        }
    }
    out.write(reinterpret_cast<const char*>(interleaved.data()), static_cast<std::streamsize>(data_bytes));
    if (!out) {
        *error = "Failed while writing WAV data: " + path;
        return false;
    }
    return true;
}

std::string json_escape(const std::string& value) {
    std::ostringstream escaped;
    for (const unsigned char character : value) {
        switch (character) {
        case '"': escaped << "\\\""; break;
        case '\\': escaped << "\\\\"; break;
        case '\b': escaped << "\\b"; break;
        case '\f': escaped << "\\f"; break;
        case '\n': escaped << "\\n"; break;
        case '\r': escaped << "\\r"; break;
        case '\t': escaped << "\\t"; break;
        default:
            if (character < 0x20) {
                escaped << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                        << static_cast<int>(character) << std::dec;
            } else {
                escaped << static_cast<char>(character);
            }
        }
    }
    return escaped.str();
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const size_t middle = values.size() / 2;
    if (values.size() % 2 != 0) {
        return values[middle];
    }
    return (values[middle - 1] + values[middle]) / 2.0;
}

struct StageAggregate {
    std::string stage;
    double calls_per_run = 0.0;
    double mean_ms = 0.0;
    double median_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
    double share_of_total_pct = 0.0;
};

std::vector<StageAggregate> aggregate_stages(const std::vector<Run>& runs, double mean_total_ms) {
    std::map<std::string, std::vector<double>> per_run_totals;
    std::map<std::string, int64_t> total_calls;
    for (const Run& run : runs) {
        std::map<std::string, double> run_sum;
        for (const StageEvent& ev : run.stages) {
            run_sum[ev.stage] += ev.elapsed_ms;
            total_calls[ev.stage] += 1;
        }
        for (const auto& kv : run_sum) {
            per_run_totals[kv.first].push_back(kv.second);
        }
    }

    std::vector<StageAggregate> summary;
    summary.reserve(per_run_totals.size());
    const double run_count = static_cast<double>(std::max<size_t>(1, runs.size()));
    for (const auto& kv : per_run_totals) {
        const auto& vals = kv.second;
        const double mean_ms = std::accumulate(vals.begin(), vals.end(), 0.0) / static_cast<double>(vals.size());
        StageAggregate agg;
        agg.stage = kv.first;
        agg.calls_per_run = static_cast<double>(total_calls[kv.first]) / run_count;
        agg.mean_ms = mean_ms;
        agg.median_ms = median(vals);
        agg.min_ms = *std::min_element(vals.begin(), vals.end());
        agg.max_ms = *std::max_element(vals.begin(), vals.end());
        agg.share_of_total_pct = mean_total_ms > 0.0 ? (mean_ms * 100.0 / mean_total_ms) : 0.0;
        summary.push_back(std::move(agg));
    }
    std::sort(summary.begin(), summary.end(), [](const StageAggregate& a, const StageAggregate& b) {
        return a.median_ms > b.median_ms;
    });
    return summary;
}

void print_stage_table(const std::vector<StageAggregate>& summary, double median_total_ms) {
    if (summary.empty()) {
        return;
    }
    std::fprintf(stderr, "\n[Benchmark] Stage breakdown (inclusive wall-clock, sorted by median ms; total median=%.1f ms):\n",
                 median_total_ms);
    std::fprintf(stderr, "  %-38s %6s %9s %9s %9s %7s\n",
                 "stage", "calls", "median", "mean", "min..max", "share%");
    for (const StageAggregate& s : summary) {
        char minmax[32];
        std::snprintf(minmax, sizeof(minmax), "%.1f..%.1f", s.min_ms, s.max_ms);
        std::fprintf(stderr, "  %-38s %6.1f %8.1fms %8.1fms %15s %6.1f%%\n",
                     s.stage.c_str(), s.calls_per_run, s.median_ms, s.mean_ms, minmax, s.share_of_total_pct);
    }
    std::fprintf(stderr, "\n");
}

std::string make_report(const Arguments& args, const BenchmarkCase& benchmark_case,
                        double load_seconds, const std::vector<double>& warmup_seconds,
                        const std::vector<Run>& runs,
                        const std::vector<StageAggregate>& stage_summary) {
    std::vector<double> durations;
    durations.reserve(runs.size());
    for (const Run& run : runs) {
        durations.push_back(run.seconds);
    }
    const double mean = std::accumulate(durations.begin(), durations.end(), 0.0) /
        static_cast<double>(durations.size());

    std::ostringstream output;
    output << std::setprecision(9)
           << "{\n"
           << "  \"schema_version\": 1,\n"
           << "  \"benchmark\": \"acestep.native\",\n"
           << "  \"case_id\": \"" << json_escape(benchmark_case.id) << "\",\n"
           << "  \"build\": {\"backend\": \"" << ACESTEP_BENCHMARK_BACKEND
           << "\", \"compiler\": \"" << json_escape(ACESTEP_BENCHMARK_COMPILER)
           << "\", \"revision\": \"" << ACESTEP_BENCHMARK_REVISION
           << "\", \"profiling_enabled\": " << (ACESTEP_BENCHMARK_PROFILING ? "true" : "false") << "},\n"
           << "  \"load_seconds\": " << load_seconds << ",\n"
           << "  \"warmup_seconds\": [";
    for (size_t i = 0; i < warmup_seconds.size(); ++i) {
        output << (i == 0 ? "" : ", ") << warmup_seconds[i];
    }
    output << "],\n"
           << "  \"runs\": [\n";
    for (size_t i = 0; i < runs.size(); ++i) {
        const Run& run = runs[i];
        output << "    {\"index\": " << i + 1
               << ", \"generation_seconds\": " << run.seconds
               << ", \"audio_samples\": " << run.audio_samples
               << ", \"sample_rate\": " << run.sample_rate
               << ", \"seed\": " << run.seed
               << ", \"audio_metrics\": {"
               << "\"duration_seconds\": " << run.audio_metrics.duration_seconds
               << ", \"peak_abs\": " << run.audio_metrics.peak_abs
               << ", \"rms\": " << run.audio_metrics.rms
               << ", \"non_finite_samples\": " << run.audio_metrics.non_finite_samples
               << ", \"clipped_samples\": " << run.audio_metrics.clipped_samples
               << ", \"audio_codes_count\": " << run.audio_metrics.audio_codes_count
               << ", \"pcm_fnv1a_64\": \"" << run.audio_metrics.pcm_fnv1a_64 << "\"}";
        if (!run.stages.empty()) {
            output << ", \"stages\": [";
            for (size_t s = 0; s < run.stages.size(); ++s) {
                output << (s == 0 ? "" : ", ")
                       << "{\"stage\": \"" << json_escape(run.stages[s].stage)
                       << "\", \"elapsed_ms\": " << run.stages[s].elapsed_ms << "}";
            }
            output << "]";
        }
        output << "}" << (i + 1 == runs.size() ? "\n" : ",\n");
    }
    output << "  ],\n";
    if (!stage_summary.empty()) {
        output << "  \"stage_summary\": [\n";
        for (size_t i = 0; i < stage_summary.size(); ++i) {
            const StageAggregate& s = stage_summary[i];
            output << "    {\"stage\": \"" << json_escape(s.stage)
                   << "\", \"calls_per_run\": " << s.calls_per_run
                   << ", \"mean_ms\": " << s.mean_ms
                   << ", \"median_ms\": " << s.median_ms
                   << ", \"min_ms\": " << s.min_ms
                   << ", \"max_ms\": " << s.max_ms
                   << ", \"share_of_total_pct\": " << s.share_of_total_pct << "}"
                   << (i + 1 == stage_summary.size() ? "\n" : ",\n");
        }
        output << "  ],\n";
    }
    output << "  \"summary\": {\"mean_generation_seconds\": " << mean
           << ", \"median_generation_seconds\": " << median(durations)
           << ", \"min_generation_seconds\": "
           << *std::min_element(durations.begin(), durations.end())
           << ", \"max_generation_seconds\": "
           << *std::max_element(durations.begin(), durations.end()) << "},\n"
           << "  \"configuration\": {\"runs\": " << args.runs
           << ", \"warmup_runs\": " << args.warmup_runs
           << ", \"residency\": \"" << json_escape(args.residency) << "\""
           << ", \"threads\": " << args.threads
           << ", \"max_seq\": " << args.max_seq
           << ", \"use_flash_attention\": " << (args.use_flash_attention ? "true" : "false")
           << ", \"task_type\": \"" << json_escape(benchmark_case.request.task_type)
           << "\""
           << ", \"duration_seconds\": " << benchmark_case.request.duration_seconds
           << ", \"inference_steps\": " << benchmark_case.request.inference_steps
           << ", \"seed\": " << benchmark_case.request.seed
           << ", \"bpm\": " << benchmark_case.request.bpm
           << ", \"guidance_scale\": " << benchmark_case.request.guidance_scale
           << ", \"shift\": " << benchmark_case.request.shift
           << ", \"thinking\": "
           << (benchmark_case.request.thinking ? "true" : "false")
           << ", \"use_cot_caption\": "
           << (benchmark_case.request.use_cot_caption ? "true" : "false")
           << ", \"use_cot_metas\": "
           << (benchmark_case.request.use_cot_metas ? "true" : "false")
           << ", \"use_cot_language\": "
           << (benchmark_case.request.use_cot_language ? "true" : "false") << "}\n"
           << "}\n";
    return output.str();
}

} // namespace

int main(int argc, char** argv) {
    Arguments args;
    std::string error;
    if (!parse_arguments(argc, argv, &args, &error)) {
        if (!error.empty()) {
            std::cerr << "Error: " << error << '\n';
            print_usage(std::cerr);
            return 2;
        }
        return 0;
    }

    if (args.threads > 0) {
        set_env_var("ACESTEP_CPU_THREADS", std::to_string(args.threads));
    }

    BenchmarkCase benchmark_case;
    if (!load_case(args.case_path, &benchmark_case, &error)) {
        std::cerr << "Error: " << error << '\n';
        return 2;
    }
    for (const std::string* model_path :
         {&args.lm_path, &args.text_encoder_path, &args.dit_path, &args.vae_path}) {
        std::error_code file_error;
        if (!std::filesystem::is_regular_file(*model_path, file_error)) {
            std::cerr << "Error: Model path is not a readable regular file: "
                      << *model_path;
            if (file_error) {
                std::cerr << " (" << file_error.message() << ")";
            }
            std::cerr << '\n';
            return 2;
        }
    }

    acestep::EngineOptions options;
    options.max_sequence_length = args.max_seq;
    options.use_flash_attention = args.use_flash_attention;
    if (args.residency == "keep-loaded") {
        options.keep_loaded = true;
        options.keep_text_encoder_loaded = true;
        options.keep_condition_encoder_loaded = true;
        options.keep_vae_decoder_loaded = true;
    } else if (args.residency == "strict") {
        options.keep_loaded = false;
        options.keep_text_encoder_loaded = false;
        options.keep_condition_encoder_loaded = false;
        options.keep_vae_decoder_loaded = false;
    } else if (args.residency == "cache-vae") {
        options.keep_loaded = false;
        options.keep_vae_decoder_loaded = true;
    } else if (args.residency == "cache-text-vae") {
        options.keep_loaded = false;
        options.keep_text_encoder_loaded = true;
        options.keep_vae_decoder_loaded = true;
    } else if (args.residency == "cache-small") {
        options.keep_loaded = false;
        options.keep_text_encoder_loaded = true;
        options.keep_condition_encoder_loaded = true;
        options.keep_vae_decoder_loaded = true;
    }

    ProfileCollector collector;
    acestep::detail::set_profile_sink(&ProfileCollector::sink, &collector);

    acestep::Engine engine(
        {args.lm_path, args.text_encoder_path, args.dit_path, args.vae_path}, options);

    std::fprintf(stderr, "[Benchmark] phase=engine_load residency=%s max_seq=%d fa=%s\n",
                 args.residency.c_str(), args.max_seq, args.use_flash_attention ? "on" : "off");
    const auto load_start = std::chrono::steady_clock::now();
    const auto loaded = engine.load();
    const auto load_end = std::chrono::steady_clock::now();
    std::fprintf(stderr, "[Benchmark] phase=ready\n");
    if (!loaded) {
        acestep::detail::set_profile_sink(nullptr, nullptr);
        std::cerr << "Error: Model loading failed: " << loaded.error() << '\n';
        return 1;
    }
    const double load_seconds =
        std::chrono::duration<double>(load_end - load_start).count();

    std::vector<double> warmup_seconds;
    warmup_seconds.reserve(static_cast<size_t>(args.warmup_runs));
    for (int i = 0; i < args.warmup_runs; ++i) {
        std::fprintf(stderr, "[Benchmark] phase=warmup index=%d\n", i + 1);
        collector.set_target(nullptr);
        const auto start = std::chrono::steady_clock::now();
        const auto result = engine.generate(benchmark_case.request);
        const auto end = std::chrono::steady_clock::now();
        if (!result) {
            acestep::detail::set_profile_sink(nullptr, nullptr);
            std::cerr << "Error: Warmup generation failed: " << result.error() << '\n';
            return 1;
        }
        if (result->audios.empty()) {
            acestep::detail::set_profile_sink(nullptr, nullptr);
            std::cerr << "Error: Warmup generation returned no audio output.\n";
            return 1;
        }
        warmup_seconds.push_back(std::chrono::duration<double>(end - start).count());
    }

    std::vector<Run> runs;
    runs.reserve(static_cast<size_t>(args.runs));
    for (int i = 0; i < args.runs; ++i) {
        std::fprintf(stderr, "[Benchmark] phase=measurement index=%d\n", i + 1);
        std::vector<StageEvent> run_stages;
        collector.set_target(&run_stages);
        const auto start = std::chrono::steady_clock::now();
        const auto result = engine.generate(benchmark_case.request);
        const auto end = std::chrono::steady_clock::now();
        collector.set_target(nullptr);
        if (!result) {
            acestep::detail::set_profile_sink(nullptr, nullptr);
            std::cerr << "Error: Generation run " << i + 1
                      << " failed: " << result.error() << '\n';
            return 1;
        }
        if (result->audios.empty()) {
            acestep::detail::set_profile_sink(nullptr, nullptr);
            std::cerr << "Error: Generation run " << i + 1
                      << " returned no audio output.\n";
            return 1;
        }
        const auto& audio = result->audios.front();
        if (i == 0 && !args.save_wav_path.empty()) {
            if (!write_wav_pcm16(args.save_wav_path, audio, &error)) {
                acestep::detail::set_profile_sink(nullptr, nullptr);
                std::cerr << "Error: " << error << '\n';
                return 2;
            }
            std::fprintf(stderr, "[Benchmark] Saved WAV: %s\n", args.save_wav_path.c_str());
        }
        Run run;
        run.seconds = std::chrono::duration<double>(end - start).count();
        run.audio_samples = static_cast<int64_t>(audio.planar_stereo.size() / 2);
        run.sample_rate = audio.sample_rate;
        run.seed = audio.seed;
        run.audio_metrics = compute_audio_metrics(audio);
        run.stages = std::move(run_stages);
        runs.push_back(std::move(run));
    }

    acestep::detail::set_profile_sink(nullptr, nullptr);

    std::vector<double> durations;
    durations.reserve(runs.size());
    for (const Run& r : runs) {
        durations.push_back(r.seconds);
    }
    const double mean_total_ms =
        (std::accumulate(durations.begin(), durations.end(), 0.0) / static_cast<double>(durations.size())) * 1000.0;
    const double median_total_ms = median(durations) * 1000.0;
    const auto stage_summary = aggregate_stages(runs, mean_total_ms);
    print_stage_table(stage_summary, median_total_ms);

    const std::string report =
        make_report(args, benchmark_case, load_seconds, warmup_seconds, runs, stage_summary);
    if (args.output_path.empty()) {
        std::cout << report;
    } else {
        std::ofstream output(args.output_path, std::ios::binary);
        if (!output) {
            std::cerr << "Error: Could not write report: " << args.output_path << '\n';
            return 2;
        }
        output << report;
        if (!output) {
            std::cerr << "Error: Failed while writing report: " << args.output_path << '\n';
            return 2;
        }
    }
    return 0;
}
