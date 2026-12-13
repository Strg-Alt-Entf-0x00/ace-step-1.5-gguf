#include <acestep/model_converter.hpp>
#include <gguf.h>

#include <bit>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void write_u64_le(std::ostream &output, std::uint64_t value) {
    for (unsigned int shift = 0; shift < 64; shift += 8) {
        output.put(static_cast<char>((value >> shift) & 0xff));
    }
}

void write_checkpoint(const std::filesystem::path &model_dir) {
    std::filesystem::create_directories(model_dir);
    {
        std::ofstream config(model_dir / "config.json", std::ios::binary);
        config << R"({"hidden_size":32})";
        if (!config) throw std::runtime_error("cannot write fixture config");
    }

    const std::string header =
        R"({"weight":{"dtype":"F32","shape":[2,32],"data_offsets":[0,256]}})";
    std::ofstream checkpoint(model_dir / "model.safetensors", std::ios::binary);
    write_u64_le(checkpoint, header.size());
    checkpoint.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (std::uint32_t i = 0; i < 64; ++i) {
        const float value = static_cast<float>(i) / 64.0f;
        const auto bits = std::bit_cast<std::uint32_t>(value);
        for (unsigned int shift = 0; shift < 32; shift += 8) {
            checkpoint.put(static_cast<char>((bits >> shift) & 0xff));
        }
    }
    if (!checkpoint) throw std::runtime_error("cannot write fixture Safetensors");
}

void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

}  // namespace

int main() {
    const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto root = std::filesystem::temp_directory_path() /
        ("acestep-converter-api-test-" + std::to_string(suffix));
    const auto input_root = root / "python";
    const auto output_root = root / "gguf";
    try {
        write_checkpoint(input_root / "core" / "vae");

        const auto output_path = acestep::converter_output_path(
            "vae", output_root, acestep::ConverterQuantization::q8_0);
        require(output_path.has_value(), "converter did not return the model output path");

        std::size_t progress_count = 0;
        acestep::ConverterOptions options;
        options.model_name = "vae";
        options.input_root = input_root;
        options.output_root = output_root;
        options.quantization = acestep::ConverterQuantization::q8_0;
        options.progress = [&](std::size_t completed, std::size_t total) {
            require(completed == 1 && total == 1, "unexpected converter progress values");
            ++progress_count;
        };
        const auto conversion = acestep::convert_model(options);
        require(conversion.has_value(), "native conversion failed");
        require(conversion->converted, "native conversion did not create a model");
        require(conversion->tensor_count == 1, "native conversion returned the wrong tensor count");
        require(conversion->output_path == *output_path, "native conversion returned the wrong output path");
        require(progress_count == 1, "native conversion did not report progress");

        gguf_init_params params{};
        params.no_alloc = true;
        ggml_context *tensor_context = nullptr;
        params.ctx = &tensor_context;
        const auto output_utf8 = output_path->string();
        auto *model = gguf_init_from_file(output_utf8.c_str(), params);
        require(model != nullptr, "native output is not a readable GGUF");
        const auto architecture_key = gguf_find_key(model, "general.architecture");
        require(architecture_key >= 0, "GGUF architecture metadata is missing");
        require(std::string(gguf_get_val_str(model, architecture_key)) == "acestep-vae",
            "GGUF architecture metadata is incorrect");
        require(gguf_get_n_tensors(model) == 1, "GGUF tensor count is incorrect");
        require(gguf_get_tensor_type(model, 0) == GGML_TYPE_Q8_0, "GGUF tensor was not quantized to Q8_0");
        gguf_free(model);
        if (tensor_context) ggml_free(tensor_context);

        options.input_root = root / "missing-source";
        options.progress = {};
        const auto reused = acestep::convert_model(options);
        require(reused.has_value(), "converter failed to reuse an existing GGUF");
        require(!reused->converted, "converter attempted to reconvert an existing GGUF");
        require(reused->output_path == *output_path, "reused GGUF path is incorrect");

        const auto invalid = acestep::converter_preset_jobs("unknown");
        require(!invalid.has_value(), "unknown preset was accepted");
        std::filesystem::remove_all(root);
    } catch (const std::exception &error) {
        std::error_code cleanup_error;
        std::filesystem::remove_all(root, cleanup_error);
        std::cerr << "Converter API test failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
