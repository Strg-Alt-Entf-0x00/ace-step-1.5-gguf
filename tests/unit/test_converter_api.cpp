#include <acestep/model_converter.hpp>
#include <gguf.h>

#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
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
        R"({"weight":{"dtype":"F32","shape":[2,256],"data_offsets":[0,2048]},"conv.weight":{"dtype":"F32","shape":[1,1,4,4],"data_offsets":[2048,2112]}})";
    std::ofstream checkpoint(model_dir / "model.safetensors", std::ios::binary);
    write_u64_le(checkpoint, header.size());
    checkpoint.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (std::uint32_t i = 0; i < 528; ++i) {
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

void verify_gguf(
    const std::filesystem::path &path,
    ggml_type expected_matrix_type,
    std::optional<ggml_type> expected_conv_type,
    std::string_view expected_profile) {
    gguf_init_params params{};
    params.no_alloc = true;
    ggml_context *tensor_context = nullptr;
    params.ctx = &tensor_context;
    const auto path_utf8 = path.string();
    auto *model = gguf_init_from_file(path_utf8.c_str(), params);
    require(model != nullptr, "native output is not a readable GGUF");
    const auto architecture_key = gguf_find_key(model, "general.architecture");
    const auto profile_key = gguf_find_key(model, "acestep.converter.quantization");
    const bool architecture_valid = architecture_key >= 0 &&
        std::string(gguf_get_val_str(model, architecture_key)) == "acestep-vae";
    const bool profile_valid = profile_key >= 0 &&
        gguf_get_kv_type(model, profile_key) == GGUF_TYPE_STRING &&
        std::string(gguf_get_val_str(model, profile_key)) == expected_profile;
    bool matrix_valid = false;
    bool conv_valid = !expected_conv_type.has_value();
    const auto tensor_count = gguf_get_n_tensors(model);
    bool tensor_count_valid = tensor_count == (expected_conv_type ? 2 : 1);
    for (std::int64_t i = 0; i < tensor_count; ++i) {
        const auto *name = gguf_get_tensor_name(model, i);
        if (std::string(name) == "weight") {
            matrix_valid = gguf_get_tensor_type(model, i) == expected_matrix_type;
        } else if (std::string(name) == "conv.weight" && expected_conv_type) {
            conv_valid = gguf_get_tensor_type(model, i) == *expected_conv_type;
        } else {
            tensor_count_valid = false;
        }
    }
    gguf_free(model);
    if (tensor_context) ggml_free(tensor_context);
    require(architecture_valid, "GGUF architecture metadata is incorrect");
    require(profile_valid, "GGUF conversion profile metadata is incorrect");
    require(tensor_count_valid && matrix_valid && conv_valid, "GGUF tensor type is incorrect");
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
            require(completed == progress_count + 1 && total == 2, "unexpected converter progress values");
            ++progress_count;
        };
        const auto conversion = acestep::convert_model(options);
        require(conversion.has_value(), "native conversion failed");
        require(conversion->converted, "native conversion did not create a model");
        require(conversion->tensor_count == 2, "native conversion returned the wrong tensor count");
        require(conversion->output_path == *output_path, "native conversion returned the wrong output path");
        require(progress_count == 2, "native conversion did not report progress");
        verify_gguf(*output_path, GGML_TYPE_Q8_0, GGML_TYPE_BF16, "q8_0");

        const std::array<std::pair<acestep::ConverterQuantization, ggml_type>, 2> storage_types{{
            {acestep::ConverterQuantization::f16, GGML_TYPE_F16},
            {acestep::ConverterQuantization::f32, GGML_TYPE_F32},
        }};
        options.progress = {};
        for (const auto &[quantization, expected_type] : storage_types) {
            options.quantization = quantization;
            const auto storage_path = acestep::converter_output_path(
                "vae", output_root, quantization);
            require(storage_path.has_value(), "converter did not return a storage-precision output path");
            const auto storage_conversion = acestep::convert_model(options);
            require(storage_conversion.has_value(), "storage-precision conversion failed");
            require(storage_conversion->converted, "storage-precision model was not created");
            verify_gguf(
                *storage_path, expected_type, expected_type,
                acestep::converter_quantization_name(quantization));
        }

        const std::array<std::pair<acestep::ConverterQuantization, ggml_type>, 9> block_types{{
            {acestep::ConverterQuantization::q2_k, GGML_TYPE_Q2_K},
            {acestep::ConverterQuantization::q3_k, GGML_TYPE_Q3_K},
            {acestep::ConverterQuantization::q4_0, GGML_TYPE_Q4_0},
            {acestep::ConverterQuantization::q4_1, GGML_TYPE_Q4_1},
            {acestep::ConverterQuantization::q5_0, GGML_TYPE_Q5_0},
            {acestep::ConverterQuantization::q5_1, GGML_TYPE_Q5_1},
            {acestep::ConverterQuantization::q4_k, GGML_TYPE_Q4_K},
            {acestep::ConverterQuantization::q5_k, GGML_TYPE_Q5_K},
            {acestep::ConverterQuantization::q6_k, GGML_TYPE_Q6_K},
        }};
        for (const auto &[quantization, expected_type] : block_types) {
            options.quantization = quantization;
            const auto quantized_path = acestep::converter_output_path(
                "vae", output_root, quantization);
            require(quantized_path.has_value(), "converter did not return a quantized output path");
            const auto quantized_conversion = acestep::convert_model(options);
            require(quantized_conversion.has_value(), "GGML quantization conversion failed");
            require(quantized_conversion->converted, "GGML quantization output was not created");
            verify_gguf(
                *quantized_path, expected_type, GGML_TYPE_BF16,
                acestep::converter_quantization_name(quantization));
        }

        options.input_root = root / "missing-source";
        options.quantization = acestep::ConverterQuantization::q8_0;
        const auto reused = acestep::convert_model(options);
        require(reused.has_value(), "converter failed to reuse an existing GGUF");
        require(!reused->converted, "converter attempted to reconvert an existing GGUF");
        require(reused->output_path == *output_path, "reused GGUF path is incorrect");
        require(reused->tensor_count == 2, "reused GGUF returned the wrong tensor count");

        {
            std::ofstream corrupt(*output_path, std::ios::binary | std::ios::trunc);
            corrupt << "not a GGUF";
            if (!corrupt) throw std::runtime_error("cannot write corrupt-output fixture");
        }
        const auto invalid_reuse = acestep::convert_model(options);
        require(!invalid_reuse, "converter reused an invalid GGUF output");
        require(std::filesystem::file_size(*output_path) == 10,
            "converter modified an invalid existing output");
        options.input_root = input_root;
        options.force = true;
        const auto repaired = acestep::convert_model(options);
        require(repaired.has_value() && repaired->converted,
            "force did not replace an invalid existing GGUF");
        verify_gguf(*output_path, GGML_TYPE_Q8_0, GGML_TYPE_BF16, "q8_0");

        // 3D-only (VAE-like) checkpoint must reject K-quant/block-quant rather than silently
        // emitting a 100% BF16 file under a quantized filename, and BF16 conversion must use RTNE.
        {
            const auto conv_only_root = root / "python-conv-only";
            const auto conv_only_out  = root / "gguf-conv-only";
            const auto conv_dir       = conv_only_root / "core" / "vae";
            std::filesystem::create_directories(conv_dir);
            {
                std::ofstream config(conv_dir / "config.json", std::ios::binary);
                config << R"({"hidden_size":32})";
            }
            const std::string hdr =
                R"({"conv.weight":{"dtype":"F32","shape":[1,1,4],"data_offsets":[0,16]}})";
            std::ofstream st(conv_dir / "model.safetensors", std::ios::binary);
            write_u64_le(st, hdr.size());
            st.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
            // 0x3f80c000 = 1.0 + 0.75 * bf16_ulp -> truncation gives 0x3f80, RTNE gives 0x3f81
            // 0x3f808000 = 1.0 + 0.5  * bf16_ulp -> tie to even gives 0x3f80
            // 0x3f818000 = 1.0078125 + 0.5 * bf16_ulp -> tie to even gives 0x3f82
            const std::array<std::uint32_t, 4> f32_bits{
                0x3f80c000u, 0x3f808000u, 0x3f818000u, 0xbf80c000u};
            for (std::uint32_t bits : f32_bits) {
                for (unsigned int shift = 0; shift < 32; shift += 8) {
                    st.put(static_cast<char>((bits >> shift) & 0xff));
                }
            }
            st.close();

            acestep::ConverterOptions conv_opts;
            conv_opts.model_name   = "vae";
            conv_opts.input_root   = conv_only_root;
            conv_opts.output_root  = conv_only_out;
            conv_opts.quantization = acestep::ConverterQuantization::q4_k;
            const auto q4k_path = acestep::converter_output_path(
                "vae", conv_only_out, acestep::ConverterQuantization::q4_k);
            require(q4k_path.has_value(), "converter did not return q4_k path");
            const auto rejected = acestep::convert_model(conv_opts);
            require(!rejected.has_value(), "converter silently emitted quantized file with 0 quantized tensors");
            require(!std::filesystem::exists(*q4k_path), "rejected conversion left an output file on disk");

            // Verify BF16 RTNE rounding
            conv_opts.quantization = acestep::ConverterQuantization::bf16;
            const auto bf16_res = acestep::convert_model(conv_opts);
            require(bf16_res.has_value() && bf16_res->converted, "bf16 conversion of 3D-only fixture failed");

            gguf_init_params gp{};
            gp.no_alloc = false;
            ggml_context *gctx = nullptr;
            gp.ctx = &gctx;
            const std::string bf16_path = bf16_res->output_path.string();
            gguf_context *gf = gguf_init_from_file(bf16_path.c_str(), gp);
            require(gf != nullptr && gctx != nullptr, "cannot read back bf16 GGUF");
            ggml_tensor *t = ggml_get_tensor(gctx, "conv.weight");
            require(t != nullptr && t->type == GGML_TYPE_BF16, "conv.weight is not BF16");
            std::array<std::uint16_t, 4> got_bf16{};
            std::memcpy(got_bf16.data(), t->data, sizeof(got_bf16));
            gguf_free(gf);
            ggml_free(gctx);
            require(got_bf16[0] == 0x3f81u, "BF16 conversion truncated instead of RTNE rounding up (+0.75 ulp)");
            require(got_bf16[1] == 0x3f80u, "BF16 RTNE tie-to-even failed on even LSB");
            require(got_bf16[2] == 0x3f82u, "BF16 RTNE tie-to-even failed on odd LSB");
            require(got_bf16[3] == 0xbf81u, "BF16 RTNE failed on negative value");
        }

        // Verify Q8_0 keeps 1D norm/bias vectors in BF16 while quantizing 2D matrices to Q8_0
        {
            const auto norm_root = root / "python-norm-1d";
            const auto norm_out  = root / "gguf-norm-1d";
            const auto norm_dir  = norm_root / "core" / "vae";
            std::filesystem::create_directories(norm_dir);
            {
                std::ofstream config(norm_dir / "config.json", std::ios::binary);
                config << R"({"hidden_size":64})";
            }
            const std::string hdr =
                R"({"weight":{"dtype":"F32","shape":[2,64],"data_offsets":[0,512]},"norm.weight":{"dtype":"F32","shape":[64],"data_offsets":[512,768]}})";
            std::ofstream st(norm_dir / "model.safetensors", std::ios::binary);
            write_u64_le(st, hdr.size());
            st.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
            for (std::uint32_t i = 0; i < 192; ++i) {
                const float value = 1.0f + static_cast<float>(i) / 128.0f;
                const auto bits = std::bit_cast<std::uint32_t>(value);
                for (unsigned int shift = 0; shift < 32; shift += 8) {
                    st.put(static_cast<char>((bits >> shift) & 0xff));
                }
            }
            st.close();

            acestep::ConverterOptions q8_opts;
            q8_opts.model_name   = "vae";
            q8_opts.input_root   = norm_root;
            q8_opts.output_root  = norm_out;
            q8_opts.quantization = acestep::ConverterQuantization::q8_0;
            const auto q8_res = acestep::convert_model(q8_opts);
            require(q8_res.has_value() && q8_res->converted, "q8_0 conversion of 1D norm fixture failed");

            gguf_init_params gp{};
            gp.no_alloc = true;
            ggml_context *gctx = nullptr;
            gp.ctx = &gctx;
            const std::string q8_path = q8_res->output_path.string();
            gguf_context *gf = gguf_init_from_file(q8_path.c_str(), gp);
            require(gf != nullptr, "cannot read back q8_0 1D norm GGUF");
            bool found_weight = false;
            bool found_norm = false;
            for (std::int64_t i = 0; i < gguf_get_n_tensors(gf); ++i) {
                const std::string name = gguf_get_tensor_name(gf, i);
                if (name == "weight") {
                    found_weight = (gguf_get_tensor_type(gf, i) == GGML_TYPE_Q8_0);
                } else if (name == "norm.weight") {
                    found_norm = (gguf_get_tensor_type(gf, i) == GGML_TYPE_BF16);
                }
            }
            gguf_free(gf);
            if (gctx) ggml_free(gctx);
            require(found_weight, "2D matrix was not quantized to Q8_0");
            require(found_norm, "1D norm.weight was not kept in BF16 under Q8_0");
        }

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
