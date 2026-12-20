#include <acestep/engine.hpp>
#include <yyjson.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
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
    int runs = 3;
    int warmup_runs = 1;
};

struct BenchmarkCase {
    std::string id;
    acestep::GenerationRequest request;
};

struct Run {
    double seconds = 0.0;
    int64_t audio_samples = 0;
    int sample_rate = 0;
    int seed = -1;
};

void print_usage(std::ostream& output) {
    output << "Usage: acestep-benchmark --case <json> --lm <gguf> "
              "--text-encoder <gguf> --dit <gguf> --vae <gguf> [options]\n"
              "\n"
              "Options:\n"
              "  --runs <count>          Measured generations (default: 3)\n"
              "  --warmup-runs <count>   Warmup generations (default: 1)\n"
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
        } else if (option == "--runs") {
            if (!parse_positive_int(value, "--runs", &args->runs, error)) {
                return false;
            }
        } else if (option == "--warmup-runs") {
            if (!parse_positive_int(value, "--warmup-runs", &args->warmup_runs, error, true)) {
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

std::string make_report(const Arguments& args, const BenchmarkCase& benchmark_case,
                        double load_seconds, const std::vector<double>& warmup_seconds,
                        const std::vector<Run>& runs) {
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
               << ", \"seed\": " << run.seed << "}"
               << (i + 1 == runs.size() ? "\n" : ",\n");
    }
    output << "  ],\n"
           << "  \"summary\": {\"mean_generation_seconds\": " << mean
           << ", \"median_generation_seconds\": " << median(durations)
           << ", \"min_generation_seconds\": "
           << *std::min_element(durations.begin(), durations.end())
           << ", \"max_generation_seconds\": "
           << *std::max_element(durations.begin(), durations.end()) << "},\n"
           << "  \"configuration\": {\"runs\": " << args.runs
           << ", \"warmup_runs\": " << args.warmup_runs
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
    options.keep_loaded = true;
    options.keep_text_encoder_loaded = true;
    options.keep_condition_encoder_loaded = true;
    options.keep_vae_decoder_loaded = true;
    acestep::Engine engine(
        {args.lm_path, args.text_encoder_path, args.dit_path, args.vae_path}, options);

    std::fprintf(stderr, "[Benchmark] phase=engine_load\n");
    const auto load_start = std::chrono::steady_clock::now();
    const auto loaded = engine.load();
    const auto load_end = std::chrono::steady_clock::now();
    std::fprintf(stderr, "[Benchmark] phase=ready\n");
    if (!loaded) {
        std::cerr << "Error: Model loading failed: " << loaded.error() << '\n';
        return 1;
    }
    const double load_seconds =
        std::chrono::duration<double>(load_end - load_start).count();

    std::vector<double> warmup_seconds;
    warmup_seconds.reserve(static_cast<size_t>(args.warmup_runs));
    for (int i = 0; i < args.warmup_runs; ++i) {
        std::fprintf(stderr, "[Benchmark] phase=warmup index=%d\n", i + 1);
        const auto start = std::chrono::steady_clock::now();
        const auto result = engine.generate(benchmark_case.request);
        const auto end = std::chrono::steady_clock::now();
        if (!result) {
            std::cerr << "Error: Warmup generation failed: " << result.error() << '\n';
            return 1;
        }
        if (result->audios.empty()) {
            std::cerr << "Error: Warmup generation returned no audio output.\n";
            return 1;
        }
        warmup_seconds.push_back(std::chrono::duration<double>(end - start).count());
    }

    std::vector<Run> runs;
    runs.reserve(static_cast<size_t>(args.runs));
    for (int i = 0; i < args.runs; ++i) {
        std::fprintf(stderr, "[Benchmark] phase=measurement index=%d\n", i + 1);
        const auto start = std::chrono::steady_clock::now();
        const auto result = engine.generate(benchmark_case.request);
        const auto end = std::chrono::steady_clock::now();
        if (!result) {
            std::cerr << "Error: Generation run " << i + 1
                      << " failed: " << result.error() << '\n';
            return 1;
        }
        if (result->audios.empty()) {
            std::cerr << "Error: Generation run " << i + 1
                      << " returned no audio output.\n";
            return 1;
        }
        const auto& audio = result->audios.front();
        runs.push_back({
            std::chrono::duration<double>(end - start).count(),
            static_cast<int64_t>(audio.planar_stereo.size() / 2),
            audio.sample_rate,
            audio.seed
        });
    }

    const std::string report =
        make_report(args, benchmark_case, load_seconds, warmup_seconds, runs);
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
