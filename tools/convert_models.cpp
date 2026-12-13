#include <acestep/model_converter.hpp>

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fs = std::filesystem;

struct Job {
    std::string model_name;
    acestep::ConverterQuantization quantization;
};

std::string path_utf8(const fs::path &path) {
    auto native_path = path;
    native_path.make_preferred();
    const auto value = native_path.u8string();
    return std::string(reinterpret_cast<const char *>(value.data()), value.size());
}

fs::path path_from_utf8(std::string_view value) {
    std::u8string encoded;
    encoded.reserve(value.size());
    for (const auto byte : value) {
        encoded.push_back(static_cast<char8_t>(static_cast<unsigned char>(byte)));
    }
    return fs::path(encoded);
}

acestep::ConverterQuantization parse_quantization(std::string_view name) {
    if (name == "f32") return acestep::ConverterQuantization::f32;
    if (name == "f16") return acestep::ConverterQuantization::f16;
    if (name == "bf16") return acestep::ConverterQuantization::bf16;
    if (name == "q2_k") return acestep::ConverterQuantization::q2_k;
    if (name == "q3_k") return acestep::ConverterQuantization::q3_k;
    if (name == "q4_0") return acestep::ConverterQuantization::q4_0;
    if (name == "q4_1") return acestep::ConverterQuantization::q4_1;
    if (name == "q8_0") return acestep::ConverterQuantization::q8_0;
    if (name == "q5_0") return acestep::ConverterQuantization::q5_0;
    if (name == "q5_1") return acestep::ConverterQuantization::q5_1;
    if (name == "q4_k") return acestep::ConverterQuantization::q4_k;
    if (name == "q5_k") return acestep::ConverterQuantization::q5_k;
    if (name == "q6_k") return acestep::ConverterQuantization::q6_k;
    throw std::invalid_argument("unsupported quantization: " + std::string(name));
}

void print_help() {
    std::cout << "Convert ACE-Step Safetensors checkpoints to GGUF.\n\n"
        << "Usage: acestep-gguf-convert [--input DIR] [--output DIR] [--model NAME | --preset NAME]\n"
        << "       [--quantization f32|f16|bf16|q2_k|q3_k|q4_0|q4_1|q5_0|q5_1|q8_0|q4_k|q5_k|q6_k]\n"
        << "       [--force] [--list]\n\n"
        << "Options:\n"
        << "  --input DIR          Source checkpoint root (default: .models/py)\n"
        << "  --output DIR         GGUF output root (default: .models/gguf)\n"
        << "  --model NAME         Convert one model or all supported models\n"
        << "  --preset NAME        recommended, studio, xl-studio, or lite\n"
        << "  --quantization TYPE  Uniform output type (default: bf16)\n"
        << "  --force              Replace existing outputs\n"
        << "  --list               Print selected paths without converting\n"
        << "  --help               Show this help\n";
}

int run(int argc, char **argv) {
    fs::path input_root = fs::path(ACESTEP_PROJECT_ROOT) / ".models" / "py";
    fs::path output_root = fs::path(ACESTEP_PROJECT_ROOT) / ".models" / "gguf";
    std::string model_name;
    std::string preset_name;
    auto quantization = acestep::ConverterQuantization::bf16;
    bool quantization_was_set = false;
    bool force = false;
    bool list_only = false;

    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        auto value = [&](const char *option) -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(std::string("missing value for ") + option);
            return argv[++i];
        };
        if (argument == "--help" || argument == "-h") {
            print_help();
            return 0;
        } else if (argument == "--input") {
            input_root = path_from_utf8(value("--input"));
        } else if (argument == "--output") {
            output_root = path_from_utf8(value("--output"));
        } else if (argument == "--model") {
            model_name = value("--model");
        } else if (argument == "--preset") {
            preset_name = value("--preset");
        } else if (argument == "--quantization") {
            quantization = parse_quantization(value("--quantization"));
            quantization_was_set = true;
        } else if (argument == "--force") {
            force = true;
        } else if (argument == "--list") {
            list_only = true;
        } else {
            throw std::invalid_argument("unknown option: " + argument);
        }
    }
    if (!model_name.empty() && !preset_name.empty()) {
        throw std::invalid_argument("--model cannot be combined with --preset");
    }
    if (!preset_name.empty() && quantization_was_set) {
        throw std::invalid_argument("--quantization cannot be combined with --preset");
    }

    std::vector<Job> jobs;
    if (!preset_name.empty()) {
        auto selected = acestep::converter_preset_jobs(preset_name);
        if (!selected) throw std::invalid_argument(selected.error());
        for (const auto &entry : *selected) {
            jobs.push_back({entry.model_name, entry.quantization});
        }
    } else if (model_name.empty() || model_name == "all") {
        for (const auto &model : acestep::converter_models()) {
            jobs.push_back({model.name, quantization});
        }
    } else {
        const auto models = acestep::converter_models();
        if (std::none_of(models.begin(), models.end(), [&](const auto &entry) { return entry.name == model_name; })) {
            throw std::invalid_argument("unknown model: " + model_name);
        }
        jobs.push_back({model_name, quantization});
    }

    std::cout << "Input:  " << path_utf8(input_root) << '\n'
              << "Output: " << path_utf8(output_root) << '\n';
    if (!preset_name.empty()) std::cout << "Preset: " << preset_name << '\n';
    const auto models = acestep::converter_models();
    for (const auto &job : jobs) {
        const auto model = std::find_if(models.begin(), models.end(), [&](const auto &entry) {
            return entry.name == job.model_name;
        });
        const auto output_path = acestep::converter_output_path(
            job.model_name, output_root, job.quantization);
        if (!output_path) throw std::runtime_error(output_path.error());
        const auto source = input_root / path_from_utf8(model->source_relative_path);
        std::cout << "[" << model->role << "] " << job.model_name << " ("
                  << acestep::converter_quantization_name(job.quantization) << "): "
                  << path_utf8(source) << " -> " << path_utf8(*output_path) << '\n';
    }
    if (list_only) return 0;

    std::size_t converted = 0;
    std::size_t failed = 0;
    const auto log = [](acestep::ConverterLogLevel level, std::string_view message) {
        std::ostream &stream = level == acestep::ConverterLogLevel::warning ? std::cerr : std::cout;
        stream << (level == acestep::ConverterLogLevel::warning ? "[WARN] " : "[INFO] ")
               << message << '\n';
    };
    for (const auto &job : jobs) {
        acestep::ConverterOptions options;
        options.model_name = job.model_name;
        options.input_root = input_root;
        options.output_root = output_root;
        options.quantization = job.quantization;
        options.force = force;
        options.log = log;
        auto result = acestep::convert_model(options);
        if (!result) {
            std::cerr << "[ERROR] " << job.model_name << ": " << result.error() << '\n';
            ++failed;
        } else {
            ++converted;
        }
    }
    std::cout << "Completed: " << converted << " converted/available, " << failed << " missing or failed.\n";
    return failed == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char **argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception &error) {
        std::cerr << "[ERROR] " << error.what() << '\n';
        return 2;
    }
}
