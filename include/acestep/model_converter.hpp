#pragma once

#include <expected>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace acestep {

enum class ConverterQuantization {
    bf16,
    q8_0,
    q4_k,
    q5_k,
    q6_k,
    f32,
    f16,
    q2_k,
    q3_k,
    q4_0,
    q4_1,
    q5_0,
    q5_1,
};

enum class ConverterLogLevel {
    info,
    warning,
};

struct ConverterModelInfo {
    std::string name;
    std::string role;
    std::string source_relative_path;
};

struct ConverterPresetJob {
    std::string model_name;
    ConverterQuantization quantization = ConverterQuantization::bf16;
};

struct ConverterOptions {
    std::string model_name;
    std::filesystem::path input_root;
    std::filesystem::path output_root;
    ConverterQuantization quantization = ConverterQuantization::bf16;
    bool force = false;
    // The message view is valid only for the duration of the callback.
    std::function<void(ConverterLogLevel, std::string_view)> log;
    std::function<void(std::size_t completed_tensors, std::size_t total_tensors)> progress;
};

struct ConverterResult {
    std::filesystem::path output_path;
    bool converted = false;
    std::size_t tensor_count = 0;
};

std::string_view converter_quantization_name(ConverterQuantization quantization) noexcept;
std::vector<ConverterModelInfo> converter_models();
std::vector<std::string> converter_presets();
std::expected<std::vector<ConverterPresetJob>, std::string> converter_preset_jobs(
    std::string_view preset);
std::expected<std::filesystem::path, std::string> converter_output_path(
    std::string_view model_name,
    const std::filesystem::path& output_root,
    ConverterQuantization quantization);
std::expected<ConverterResult, std::string> convert_model(const ConverterOptions& options);

}  // namespace acestep
