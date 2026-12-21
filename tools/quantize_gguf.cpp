#include <ggml.h>
#include <gguf.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <io.h>
#else
#include <sys/types.h>
#endif

namespace {

struct TensorInfo {
    std::string name;
    ggml_type source_type;
    size_t source_offset;
    size_t source_size;
    std::array<int64_t, GGML_MAX_DIMS> ne;
    bool quantize = false;
};

FILE * open_file(const std::filesystem::path & path, const char * mode) {
#ifdef _WIN32
    FILE * file = nullptr;
    if (_wfopen_s(&file, path.c_str(), std::wstring(mode, mode + std::char_traits<char>::length(mode)).c_str()) != 0) {
        return nullptr;
    }
    return file;
#else
    return std::fopen(path.c_str(), mode);
#endif
}

bool seek_file(FILE * file, uint64_t offset) {
#ifdef _WIN32
    return _fseeki64(file, static_cast<__int64>(offset), SEEK_SET) == 0;
#else
    return fseeko(file, static_cast<off_t>(offset), SEEK_SET) == 0;
#endif
}

uint64_t tell_file(FILE * file) {
#ifdef _WIN32
    const auto offset = _ftelli64(file);
#else
    const auto offset = ftello(file);
#endif
    if (offset < 0) {
        throw std::runtime_error("failed to query output GGUF position");
    }
    return static_cast<uint64_t>(offset);
}

void read_exact(std::ifstream & stream, std::vector<uint8_t> & data) {
    stream.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(data.size()));
    if (stream.gcount() != static_cast<std::streamsize>(data.size())) {
        throw std::runtime_error("unexpected end of input GGUF tensor data");
    }
}

void copy_tensor(
    std::ifstream & input,
    FILE * output,
    uint64_t source_offset,
    uint64_t output_offset,
    size_t size
) {
    if (!seek_file(output, output_offset)) {
        throw std::runtime_error("failed to seek output GGUF");
    }
    input.clear();
    input.seekg(static_cast<std::streamoff>(source_offset), std::ios::beg);
    if (!input) {
        throw std::runtime_error("failed to seek input GGUF tensor data");
    }

    std::vector<char> buffer(1024 * 1024);
    size_t remaining = size;
    while (remaining > 0) {
        const size_t chunk = std::min(remaining, buffer.size());
        input.read(buffer.data(), static_cast<std::streamsize>(chunk));
        if (input.gcount() != static_cast<std::streamsize>(chunk)) {
            throw std::runtime_error("unexpected end of input GGUF tensor data");
        }
        if (std::fwrite(buffer.data(), 1, chunk, output) != chunk) {
            throw std::runtime_error("failed to write output GGUF tensor data");
        }
        remaining -= chunk;
    }
}

ggml_type parse_type(const std::string & name) {
    if (name == "q4_k") {
        return GGML_TYPE_Q4_K;
    }
    if (name == "q5_k") {
        return GGML_TYPE_Q5_K;
    }
    if (name == "q6_k") {
        return GGML_TYPE_Q6_K;
    }
    throw std::invalid_argument("unsupported quantization: " + name);
}

std::string target_profile_name(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_K: return "q4_k";
        case GGML_TYPE_Q5_K: return "q5_k";
        case GGML_TYPE_Q6_K: return "q6_k";
        default: throw std::invalid_argument("unsupported quantization type");
    }
}

void quantize_file(
    const std::filesystem::path & input_path,
    const std::filesystem::path & output_path,
    ggml_type target_type
) {
    const auto normalized_input = std::filesystem::absolute(input_path).lexically_normal();
    const auto normalized_output = std::filesystem::absolute(output_path).lexically_normal();
    std::error_code equivalent_error;
    if (normalized_input == normalized_output ||
        (std::filesystem::exists(output_path, equivalent_error) &&
         !equivalent_error && std::filesystem::equivalent(input_path, output_path, equivalent_error) &&
         !equivalent_error)) {
        throw std::invalid_argument("input and output paths must be different");
    }

    ggml_context * tensor_context = nullptr;
    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx = &tensor_context;
    FILE * metadata_file = open_file(input_path, "rb");
    if (metadata_file == nullptr) {
        throw std::runtime_error("failed to open input GGUF metadata");
    }
    gguf_context * model = gguf_init_from_file_ptr(metadata_file, params);
    std::fclose(metadata_file);
    if (model == nullptr) {
        throw std::runtime_error("failed to read input GGUF metadata");
    }
    const uint64_t input_data_offset = gguf_get_data_offset(model);

    FILE * output = nullptr;
    try {
        const int64_t tensor_count = gguf_get_n_tensors(model);
        std::vector<TensorInfo> tensors;
        tensors.reserve(static_cast<size_t>(tensor_count));

        size_t eligible_count = 0;
        for (int64_t i = 0; i < tensor_count; ++i) {
            TensorInfo info;
            info.name = gguf_get_tensor_name(model, i);
            info.source_type = gguf_get_tensor_type(model, i);
            info.source_offset = gguf_get_tensor_offset(model, i);
            info.source_size = gguf_get_tensor_size(model, i);
            const int64_t * ne = gguf_get_tensor_ne(model, i);
            for (int dim = 0; dim < GGML_MAX_DIMS; ++dim) {
                info.ne[static_cast<size_t>(dim)] = ne[dim];
            }

            const bool is_2d_matrix = info.ne[1] > 1 && info.ne[2] == 1 && info.ne[3] == 1;
            if (info.name != "null_condition_emb" && info.source_type == GGML_TYPE_BF16 &&
                is_2d_matrix && info.ne[0] > 0 &&
                info.ne[0] % ggml_blck_size(target_type) == 0) {
                if (ggml_quantize_requires_imatrix(target_type)) {
                    throw std::runtime_error("selected quantization requires an importance matrix");
                }
                info.quantize = true;
                ++eligible_count;
            }
            tensors.push_back(std::move(info));
        }

        if (eligible_count == 0) {
            throw std::runtime_error("no eligible BF16 tensors for the selected quantization");
        }
        const std::string profile_name = target_profile_name(target_type);
        gguf_set_val_str(model, "acestep.converter.quantization", profile_name.c_str());
        for (const TensorInfo & tensor : tensors) {
            if (tensor.quantize) {
                gguf_set_tensor_type(model, tensor.name.c_str(), target_type);
            }
        }

        output = open_file(output_path, "wb");
        if (output == nullptr) {
            throw std::runtime_error("failed to create output GGUF");
        }
        if (!gguf_write_to_file_ptr(model, output, true)) {
            throw std::runtime_error("failed to write output GGUF metadata");
        }

        std::ifstream input(input_path, std::ios::binary);
        if (!input) {
            throw std::runtime_error("failed to open input GGUF tensor data");
        }
        // Tensor-type changes do not update the source data offset in the context.
        const uint64_t output_data_offset = tell_file(output);
        size_t quantized_count = 0;
        size_t retained_count = 0;

        for (int64_t i = 0; i < tensor_count; ++i) {
            const TensorInfo & tensor = tensors[static_cast<size_t>(i)];
            const uint64_t output_offset =
                output_data_offset + gguf_get_tensor_offset(model, i);
            if (tensor.quantize) {
                const int64_t row_size = tensor.ne[0];
                int64_t row_count = 1;
                for (int dim = 1; dim < GGML_MAX_DIMS; ++dim) {
                    const int64_t dimension = tensor.ne[static_cast<size_t>(dim)];
                    if (dimension <= 0 ||
                        row_count > std::numeric_limits<int64_t>::max() / dimension) {
                        throw std::runtime_error("tensor dimensions overflow");
                    }
                    row_count *= dimension;
                }
                if (row_count <= 0 ||
                    static_cast<uint64_t>(row_count) >
                        std::numeric_limits<size_t>::max() / static_cast<size_t>(row_size)) {
                    throw std::runtime_error("tensor size overflow");
                }
                const size_t element_count =
                    static_cast<size_t>(row_count) * static_cast<size_t>(row_size);
                if (element_count > std::numeric_limits<size_t>::max() / sizeof(ggml_bf16_t)) {
                    throw std::runtime_error("tensor source buffer size overflow");
                }
                if (tensor.source_size != element_count * sizeof(ggml_bf16_t)) {
                    throw std::runtime_error("unexpected BF16 tensor byte size");
                }
                const size_t quantized_row_size = ggml_row_size(target_type, row_size);
                if (static_cast<uint64_t>(row_count) >
                    std::numeric_limits<size_t>::max() / quantized_row_size) {
                    throw std::runtime_error("tensor output buffer size overflow");
                }
                const size_t max_chunk_elements = 4 * 1024 * 1024;
                const int64_t chunk_rows = std::max<int64_t>(
                    1,
                    std::min<int64_t>(
                        256,
                        static_cast<int64_t>(max_chunk_elements / static_cast<size_t>(row_size))
                    )
                );
                for (int64_t first_row = 0; first_row < row_count; first_row += chunk_rows) {
                    const int64_t current_rows = std::min(chunk_rows, row_count - first_row);
                    const size_t current_elements =
                        static_cast<size_t>(current_rows) * static_cast<size_t>(row_size);
                    std::vector<uint8_t> source(current_elements * sizeof(ggml_bf16_t));
                    input.clear();
                    input.seekg(
                        static_cast<std::streamoff>(
                            input_data_offset + tensor.source_offset +
                            static_cast<uint64_t>(first_row) * static_cast<uint64_t>(row_size) *
                                sizeof(ggml_bf16_t)
                        ),
                        std::ios::beg
                    );
                    if (!input) {
                        throw std::runtime_error("failed to seek input GGUF tensor data");
                    }
                    read_exact(input, source);

                    std::vector<float> values(current_elements);
                    const auto * bf16 = reinterpret_cast<const ggml_bf16_t *>(source.data());
                    ggml_bf16_to_fp32_row(bf16, values.data(), static_cast<int64_t>(current_elements));

                    const size_t quantized_size =
                        quantized_row_size * static_cast<size_t>(current_rows);
                    std::vector<uint8_t> quantized(quantized_size);
                    const size_t written = ggml_quantize_chunk(
                        target_type,
                        values.data(),
                        quantized.data(),
                        0,
                        current_rows,
                        row_size,
                        nullptr
                    );
                    if (written != quantized_size) {
                        throw std::runtime_error("ggml quantizer wrote an unexpected tensor size");
                    }
                    const uint64_t chunk_output_offset =
                        output_offset + static_cast<uint64_t>(first_row) * quantized_row_size;
                    if (!seek_file(output, chunk_output_offset) ||
                        std::fwrite(quantized.data(), 1, quantized.size(), output) != quantized.size()) {
                        throw std::runtime_error("failed to write quantized tensor");
                    }
                }
                ++quantized_count;
            } else {
                const uint64_t source_offset =
                    input_data_offset + tensor.source_offset;
                const size_t output_size = gguf_get_tensor_size(model, i);
                if (output_size != tensor.source_size) {
                    throw std::runtime_error("unexpected size change for retained tensor");
                }
                copy_tensor(
                    input,
                    output,
                    source_offset,
                    output_offset,
                    tensor.source_size
                );
                ++retained_count;
            }
        }

        if (quantized_count != eligible_count) {
            throw std::runtime_error("not all eligible BF16 tensors were quantized");
        }
        if (tensor_count > 0) {
            const uint64_t alignment = static_cast<uint64_t>(gguf_get_alignment(model));
            const int64_t last_idx = tensor_count - 1;
            const uint64_t last_end = output_data_offset +
                static_cast<uint64_t>(gguf_get_tensor_offset(model, last_idx)) +
                static_cast<uint64_t>(gguf_get_tensor_size(model, last_idx));
            const uint64_t rem = alignment > 0 ? (last_end - output_data_offset) % alignment : 0;
            if (rem != 0) {
                const size_t pad = static_cast<size_t>(alignment - rem);
                std::vector<uint8_t> zeros(pad, 0);
                if (!seek_file(output, last_end) ||
                    std::fwrite(zeros.data(), 1, zeros.size(), output) != zeros.size()) {
                    throw std::runtime_error("failed to write GGUF trailing alignment padding");
                }
            }
        }
        if (std::fflush(output) != 0) {
            throw std::runtime_error("failed to flush output GGUF");
        }
        std::fclose(output);
        output = nullptr;
        gguf_free(model);
        ggml_free(tensor_context);
        std::cout << "Quantized " << quantized_count << " tensor(s) to "
                  << ggml_type_name(target_type) << "; retained " << retained_count
                  << " tensor(s) in their original formats.\n";
    } catch (...) {
        if (output != nullptr) {
            std::fclose(output);
        }
        gguf_free(model);
        if (tensor_context != nullptr) {
            ggml_free(tensor_context);
        }
        std::error_code error;
        std::filesystem::remove(output_path, error);
        throw;
    }
}

} // namespace

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::cerr << "Usage: acestep-gguf-quantize <input.gguf> <output.gguf> <q4_k|q5_k|q6_k>\n";
        return 2;
    }

    try {
        quantize_file(argv[1], argv[2], parse_type(argv[3]));
    } catch (const std::exception & error) {
        std::cerr << "Quantization failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
