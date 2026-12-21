#include <ggml.h>
#include <gguf.h>
#include <yyjson.h>
#include <acestep/model_converter.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#ifdef ACESTEP_HAS_ZLIB
#include <zlib.h>
#endif

#ifdef _WIN32
#include <io.h>
#else
#include <sys/types.h>
#endif

namespace acestep {
namespace {

namespace fs = std::filesystem;
using LogCallback = std::function<void(ConverterLogLevel, std::string_view)>;

constexpr std::uint64_t kMaxJsonBytes = 64ull * 1024ull * 1024ull;
constexpr std::uint64_t kMaxHeaderBytes = 64ull * 1024ull * 1024ull;

struct ModelSpec {
    const char *name;
    const char *role;
    const char *relative_path;
};

constexpr ModelSpec kModels[] = {
    {"acestep-5Hz-lm-0.6B", "lm", "lm-0.6B"},
    {"acestep-5Hz-lm-1.7B", "lm", "core/acestep-5Hz-lm-1.7B"},
    {"acestep-5Hz-lm-4B", "lm", "lm-4B"},
    {"acestep-v15-turbo", "dit", "core/acestep-v15-turbo"},
    {"acestep-v15-base", "dit", "dit-base"},
    {"acestep-v15-sft", "dit", "dit-sft"},
    {"acestep-v15-turbo-shift1", "dit", "dit-shift1"},
    {"acestep-v15-turbo-shift3", "dit", "dit-shift3"},
    {"acestep-v15-turbo-continuous", "dit", "dit-continuous"},
    {"acestep-v15-xl-base", "dit", "dit-xl-base"},
    {"acestep-v15-xl-sft", "dit", "dit-xl-sft"},
    {"acestep-v15-xl-turbo", "dit", "dit-xl-turbo"},
    {"Qwen3-Embedding-0.6B", "text-encoder", "core/Qwen3-Embedding-0.6B"},
    {"vae", "vae", "core/vae"},
};

struct TensorInfo {
    std::string name;
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::uint64_t data_begin = 0;
    std::uint64_t data_end = 0;
    std::uint64_t file_data_offset = 0;
    fs::path file;
    ggml_type output_type = GGML_TYPE_BF16;
    std::string output_name;
};

struct SafetensorsFile {
    fs::path path;
    std::uint64_t data_offset = 0;
    std::vector<TensorInfo> tensors;
};

struct JsonDocumentDeleter {
    void operator()(yyjson_doc *document) const {
        yyjson_doc_free(document);
    }
};

using JsonDocument = std::unique_ptr<yyjson_doc, JsonDocumentDeleter>;

void log_message(
    const LogCallback &callback,
    ConverterLogLevel level,
    const std::string &message) {
    if (callback) {
        callback(level, message);
    }
}

ggml_type ggml_quantization_type(ConverterQuantization quantization) {
    switch (quantization) {
        case ConverterQuantization::f32: return GGML_TYPE_F32;
        case ConverterQuantization::f16: return GGML_TYPE_F16;
        case ConverterQuantization::bf16: return GGML_TYPE_BF16;
        case ConverterQuantization::q2_k: return GGML_TYPE_Q2_K;
        case ConverterQuantization::q3_k: return GGML_TYPE_Q3_K;
        case ConverterQuantization::q4_0: return GGML_TYPE_Q4_0;
        case ConverterQuantization::q4_1: return GGML_TYPE_Q4_1;
        case ConverterQuantization::q8_0: return GGML_TYPE_Q8_0;
        case ConverterQuantization::q5_0: return GGML_TYPE_Q5_0;
        case ConverterQuantization::q5_1: return GGML_TYPE_Q5_1;
        case ConverterQuantization::q4_k: return GGML_TYPE_Q4_K;
        case ConverterQuantization::q5_k: return GGML_TYPE_Q5_K;
        case ConverterQuantization::q6_k: return GGML_TYPE_Q6_K;
    }
    throw std::invalid_argument("invalid converter quantization");
}

[[noreturn]] void fail(const fs::path &path, const std::string &message) {
    throw std::runtime_error(path.string() + ": " + message);
}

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

std::string json_string(const yyjson_val *value, const fs::path &path, std::string_view field) {
    if (!yyjson_is_str(value)) {
        fail(path, std::string(field) + " must be a string");
    }
    return std::string(yyjson_get_str(value), yyjson_get_len(value));
}

std::uint64_t json_u64(const yyjson_val *value, const fs::path &path, std::string_view field) {
    if (!yyjson_is_int(value)) {
        fail(path, std::string(field) + " must be a non-negative integer");
    }
    const auto number = yyjson_get_sint(value);
    if (number < 0) {
        fail(path, std::string(field) + " must be non-negative");
    }
    return static_cast<std::uint64_t>(number);
}

JsonDocument read_json(const fs::path &path) {
    std::error_code error;
    const auto size = fs::file_size(path, error);
    if (error || size == 0 || size > kMaxJsonBytes ||
        size > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::runtime_error("Cannot read JSON file '" + path_utf8(path) +
            "': file is empty or exceeds the 64 MiB limit");
    }
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Cannot open JSON file '" + path_utf8(path) + "'");
    }
    std::string text(static_cast<std::size_t>(size), '\0');
    input.read(text.data(), static_cast<std::streamsize>(text.size()));
    if (input.gcount() != static_cast<std::streamsize>(text.size())) {
        fail(path, "truncated JSON file");
    }
    yyjson_read_err error_info{};
    auto *document = yyjson_read_opts(text.data(), text.size(), YYJSON_READ_NOFLAG, nullptr, &error_info);
    if (!document) {
        fail(path, std::string("invalid JSON: ") + error_info.msg);
    }
    return JsonDocument(document);
}

std::uint64_t dtype_size(const std::string &dtype, const fs::path &path) {
    if (dtype == "F32") return 4;
    if (dtype == "F16" || dtype == "BF16") return 2;
    fail(path, "unsupported tensor dtype '" + dtype + "' (supported: BF16, F16, F32)");
}

std::uint64_t tensor_byte_size(
    const std::vector<std::uint64_t> &shape,
    std::uint64_t element_size,
    const fs::path &path,
    const std::string &name) {
    std::uint64_t elements = 1;
    for (const auto dimension : shape) {
        if (dimension != 0 && elements > std::numeric_limits<std::uint64_t>::max() / dimension) {
            fail(path, "tensor '" + name + "' shape overflows");
        }
        elements *= dimension;
    }
    if (elements != 0 && elements > std::numeric_limits<std::uint64_t>::max() / element_size) {
        fail(path, "tensor '" + name + "' byte size overflows");
    }
    return elements * element_size;
}

SafetensorsFile read_safetensors(const fs::path &path) {
    std::error_code error;
    const auto native_size = fs::file_size(path, error);
    if (error || native_size < 8) {
        fail(path, "truncated or unreadable Safetensors file");
    }
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        fail(path, "cannot open Safetensors file");
    }
    std::array<unsigned char, 8> prefix{};
    input.read(reinterpret_cast<char *>(prefix.data()), static_cast<std::streamsize>(prefix.size()));
    if (!input) {
        fail(path, "truncated 8-byte header length");
    }
    std::uint64_t header_size = 0;
    for (std::size_t i = 0; i < prefix.size(); ++i) {
        header_size |= static_cast<std::uint64_t>(prefix[i]) << (8 * i);
    }
    if (header_size == 0 || header_size > kMaxHeaderBytes || header_size > native_size - 8 ||
        header_size > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        fail(path, "invalid or oversized Safetensors header");
    }
    std::string header(static_cast<std::size_t>(header_size), '\0');
    input.read(header.data(), static_cast<std::streamsize>(header.size()));
    if (input.gcount() != static_cast<std::streamsize>(header.size())) {
        fail(path, "truncated Safetensors header");
    }
    yyjson_read_err json_error{};
    JsonDocument document(yyjson_read_opts(
        header.data(), header.size(), YYJSON_READ_NOFLAG, nullptr, &json_error));
    if (!document || !yyjson_is_obj(yyjson_doc_get_root(document.get()))) {
        fail(path, std::string("invalid Safetensors JSON header: ") +
            (document ? "root must be an object" : json_error.msg));
    }

    SafetensorsFile result;
    result.path = path;
    result.data_offset = 8 + header_size;
    const auto payload_size = native_size - result.data_offset;
    auto *root = yyjson_doc_get_root(document.get());
    yyjson_obj_iter iterator;
    yyjson_obj_iter_init(root, &iterator);
    while (auto *key = yyjson_obj_iter_next(&iterator)) {
        const auto name = std::string(yyjson_get_str(key), yyjson_get_len(key));
        if (name == "__metadata__") {
            continue;
        }
        auto *entry = yyjson_obj_iter_get_val(key);
        if (name.empty() || !yyjson_is_obj(entry)) {
            fail(path, "tensor entries must have non-empty names and object values");
        }
        TensorInfo tensor;
        tensor.name = name;
        tensor.file = path;
        tensor.file_data_offset = result.data_offset;
        tensor.dtype = json_string(yyjson_obj_get(entry, "dtype"), path, name + ".dtype");
        const auto element_size = dtype_size(tensor.dtype, path);
        auto *shape = yyjson_obj_get(entry, "shape");
        auto *offsets = yyjson_obj_get(entry, "data_offsets");
        if (!yyjson_is_arr(shape) || !yyjson_is_arr(offsets) || yyjson_arr_size(offsets) != 2) {
            fail(path, "tensor '" + name + "' has invalid shape or data_offsets");
        }
        for (std::size_t i = 0; i < yyjson_arr_size(shape); ++i) {
            const auto dimension = json_u64(yyjson_arr_get(shape, i), path, "shape dimension");
            if (dimension == 0 || dimension > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
                fail(path, "tensor '" + name + "' has an invalid shape dimension");
            }
            tensor.shape.push_back(dimension);
        }
        if (tensor.shape.size() > GGML_MAX_DIMS) {
            fail(path, "tensor '" + name + "' has too many dimensions");
        }
        tensor.data_begin = json_u64(yyjson_arr_get(offsets, 0), path, "data offset");
        tensor.data_end = json_u64(yyjson_arr_get(offsets, 1), path, "data offset");
        if (tensor.data_begin > tensor.data_end || tensor.data_end > payload_size) {
            fail(path, "tensor '" + name + "' data range exceeds the payload");
        }
        if (tensor.data_end - tensor.data_begin != tensor_byte_size(tensor.shape, element_size, path, name)) {
            fail(path, "tensor '" + name + "' shape and dtype do not match its byte range");
        }
        result.tensors.push_back(std::move(tensor));
    }
    if (result.tensors.empty()) {
        fail(path, "checkpoint contains no tensors");
    }
    auto ranges = result.tensors;
    std::sort(ranges.begin(), ranges.end(), [](const auto &left, const auto &right) {
        return left.data_begin < right.data_begin;
    });
    std::uint64_t previous_end = 0;
    for (const auto &tensor : ranges) {
        if (tensor.data_begin < previous_end) {
            fail(path, "tensor data ranges overlap");
        }
        previous_end = tensor.data_end;
    }
    return result;
}

fs::path resolve_shard(const fs::path &root, const std::string &relative, const fs::path &index_path) {
    const auto relative_path = path_from_utf8(relative);
    if (relative_path.empty() || relative_path.is_absolute() ||
        relative_path.has_root_name() || relative_path.has_root_directory()) {
        fail(index_path, "shard path must be relative to the model directory");
    }
    for (const auto &part : relative_path) {
        if (part == "..") {
            fail(index_path, "shard path must not escape the model directory");
        }
    }
    std::error_code error;
    const auto canonical_root = fs::canonical(root, error);
    if (error) {
        throw std::runtime_error("Cannot resolve model directory '" + path_utf8(root) + "': " + error.message());
    }
    const auto candidate = fs::canonical(root / relative_path, error);
    if (error || !fs::is_regular_file(candidate, error)) {
        throw std::runtime_error("Cannot resolve Safetensors shard '" + path_utf8(root / relative_path) + "'");
    }
    const auto relative_to_root = candidate.lexically_relative(canonical_root);
    if (relative_to_root.empty() || relative_to_root.is_absolute()) {
        fail(index_path, "shard resolves outside the model directory");
    }
    for (const auto &part : relative_to_root) {
        if (part == "..") {
            fail(index_path, "shard resolves outside the model directory");
        }
    }
    return candidate;
}

std::vector<SafetensorsFile> find_safetensors(const fs::path &model_dir) {
    const auto single = model_dir / "model.safetensors";
    const auto index = model_dir / "model.safetensors.index.json";
    const auto diffusers = model_dir / "diffusion_pytorch_model.safetensors";
    if (fs::exists(single)) {
        return {read_safetensors(single)};
    }
    if (fs::exists(index)) {
        auto document = read_json(index);
        auto *weight_map = yyjson_obj_get(yyjson_doc_get_root(document.get()), "weight_map");
        if (!yyjson_is_obj(weight_map) || yyjson_obj_size(weight_map) == 0) {
            fail(index, "'weight_map' must be a non-empty object");
        }
        std::set<std::string> shard_names;
        yyjson_obj_iter iterator;
        yyjson_obj_iter_init(weight_map, &iterator);
        while (auto *key = yyjson_obj_iter_next(&iterator)) {
            const auto *value = yyjson_obj_iter_get_val(key);
            shard_names.insert(json_string(value, index, "weight_map shard path"));
        }
        std::vector<SafetensorsFile> files;
        std::map<std::string, fs::path> expected_shards;
        for (const auto &name : shard_names) {
            const auto shard = resolve_shard(model_dir, name, index);
            files.push_back(read_safetensors(shard));
        }
        yyjson_obj_iter_init(weight_map, &iterator);
        while (auto *key = yyjson_obj_iter_next(&iterator)) {
            const auto tensor_name = std::string(yyjson_get_str(key), yyjson_get_len(key));
            const auto shard_name = json_string(yyjson_obj_iter_get_val(key), index, "weight_map shard path");
            expected_shards.emplace(tensor_name, resolve_shard(model_dir, shard_name, index));
        }
        std::set<std::string> found;
        for (const auto &file : files) {
            for (const auto &tensor : file.tensors) {
                const auto expected = expected_shards.find(tensor.name);
                if (expected == expected_shards.end() || expected->second != file.path) {
                    fail(index, "shard contains unindexed tensor or tensor is in the wrong shard: '" + tensor.name + "'");
                }
                if (!found.insert(tensor.name).second) {
                    fail(index, "duplicate tensor across shards: '" + tensor.name + "'");
                }
            }
        }
        if (found.size() != expected_shards.size()) {
            fail(index, "index references tensors missing from its shards");
        }
        return files;
    }
    if (fs::exists(diffusers)) {
        return {read_safetensors(diffusers)};
    }
    return {};
}

std::string tensor_name_for_role(const std::string &name, const std::string &role) {
    if (role == "lm" && !name.starts_with("model.")) {
        return "model." + name;
    }
    if (role == "text-encoder" && name.starts_with("model.")) {
        return name.substr(6);
    }
    return name;
}

void set_u32_if_present(gguf_context *context, const yyjson_val *config, const char *source, const std::string &key) {
    const auto *value = yyjson_obj_get(config, source);
    if (value) {
        if (yyjson_is_arr(value)) {
            std::vector<std::uint32_t> numbers;
            numbers.reserve(yyjson_arr_size(value));
            for (std::size_t i = 0; i < yyjson_arr_size(value); ++i) {
                const auto number = json_u64(yyjson_arr_get(value, i), "<config>", source);
                if (number > std::numeric_limits<std::uint32_t>::max()) {
                    throw std::runtime_error(std::string("config field '") + source + "' exceeds uint32");
                }
                numbers.push_back(static_cast<std::uint32_t>(number));
            }
            if (!numbers.empty()) {
                gguf_set_arr_data(context, key.c_str(), GGUF_TYPE_UINT32, numbers.data(), numbers.size());
            }
        } else {
            const auto number = json_u64(value, "<config>", source);
            if (number > std::numeric_limits<std::uint32_t>::max()) {
                throw std::runtime_error(std::string("config field '") + source + "' exceeds uint32");
            }
            gguf_set_val_u32(context, key.c_str(), static_cast<std::uint32_t>(number));
        }
    }
}

void add_metadata(gguf_context *context, const yyjson_val *config, const std::string &role, const std::string &config_json) {
    const std::string architecture = "acestep-" + role;
    gguf_set_val_str(context, "general.architecture", architecture.c_str());
    const std::pair<const char *, const char *> integer_fields[] = {
        {"num_hidden_layers", "block_count"},
        {"hidden_size", "embedding_length"},
        {"intermediate_size", "feed_forward_length"},
        {"num_attention_heads", "attention.head_count"},
        {"num_key_value_heads", "attention.head_count_kv"},
        {"head_dim", "attention.key_length"},
        {"vocab_size", "vocab_size"},
        {"max_position_embeddings", "context_length"},
    };
    for (const auto &[source, target] : integer_fields) {
        set_u32_if_present(context, config, source, architecture + "." + target);
    }
    const auto *rms_epsilon = yyjson_obj_get(config, "rms_norm_eps");
    if (rms_epsilon) {
        if (!yyjson_is_num(rms_epsilon)) {
            throw std::runtime_error("config field 'rms_norm_eps' must be numeric");
        }
        gguf_set_val_f32(context, (architecture + ".attention.layer_norm_rms_epsilon").c_str(),
            static_cast<float>(yyjson_get_num(rms_epsilon)));
    }
    const auto *rope_theta = yyjson_obj_get(config, "rope_theta");
    if (rope_theta && yyjson_get_num(rope_theta) != 0.0) {
        if (!yyjson_is_num(rope_theta)) {
            throw std::runtime_error("config field 'rope_theta' must be numeric");
        }
        gguf_set_val_f32(context, (architecture + ".rope.freq_base").c_str(),
            static_cast<float>(yyjson_get_num(rope_theta)));
    }
    const auto *tie_embeddings = yyjson_obj_get(config, "tie_word_embeddings");
    if (role == "lm" && tie_embeddings && yyjson_get_bool(tie_embeddings)) {
        gguf_set_val_bool(context, "acestep.tie_word_embeddings", true);
    }
    if (role == "dit") {
        constexpr const char *fields[] = {
            "in_channels", "audio_acoustic_hidden_dim", "patch_size", "sliding_window",
            "fsq_dim", "text_hidden_dim", "timbre_hidden_dim",
            "num_lyric_encoder_hidden_layers", "num_timbre_encoder_hidden_layers",
            "num_audio_decoder_hidden_layers", "num_attention_pooler_hidden_layers",
            "encoder_hidden_size", "encoder_intermediate_size",
            "encoder_num_attention_heads", "encoder_num_key_value_heads",
        };
        for (const auto *field : fields) {
            set_u32_if_present(context, config, field, std::string("acestep.") + field);
        }
        const auto *is_turbo = yyjson_obj_get(config, "is_turbo");
        if (is_turbo && yyjson_get_bool(is_turbo)) {
            gguf_set_val_bool(context, "acestep.is_turbo", true);
        }
        const auto *levels = yyjson_obj_get(config, "fsq_input_levels");
        if (levels) {
            if (!yyjson_is_arr(levels)) {
                throw std::runtime_error("config field 'fsq_input_levels' must be an array");
            }
            std::vector<std::uint32_t> values;
            values.reserve(yyjson_arr_size(levels));
            for (std::size_t i = 0; i < yyjson_arr_size(levels); ++i) {
                const auto number = json_u64(yyjson_arr_get(levels, i), "<config>", "fsq_input_levels");
                if (number > std::numeric_limits<std::uint32_t>::max()) {
                    throw std::runtime_error("config field 'fsq_input_levels' exceeds uint32");
                }
                values.push_back(static_cast<std::uint32_t>(number));
            }
            if (!values.empty()) {
                gguf_set_arr_data(context, "acestep.fsq_input_levels", GGUF_TYPE_UINT32,
                    values.data(), values.size());
            }
        }
    }
    gguf_set_val_str(context, "acestep.config_json", config_json.c_str());
}

void add_tokenizer(gguf_context *context, const fs::path &model_dir) {
    const auto vocab_path = model_dir / "vocab.json";
    const auto merges_path = model_dir / "merges.txt";
    if (!fs::exists(vocab_path) || !fs::exists(merges_path)) {
        return;
    }
    auto vocab_document = read_json(vocab_path);
    auto *vocab = yyjson_doc_get_root(vocab_document.get());
    if (!yyjson_is_obj(vocab)) {
        fail(vocab_path, "vocabulary must be a JSON object");
    }
    std::vector<std::string> tokens(yyjson_obj_size(vocab));
    std::vector<bool> assigned(tokens.size(), false);
    yyjson_obj_iter iterator;
    yyjson_obj_iter_init(vocab, &iterator);
    while (auto *key = yyjson_obj_iter_next(&iterator)) {
        const auto id = json_u64(yyjson_obj_iter_get_val(key), vocab_path, "token id");
        if (id >= tokens.size() || assigned[static_cast<std::size_t>(id)]) {
            fail(vocab_path, "token ids must be unique and densely indexed");
        }
        tokens[static_cast<std::size_t>(id)] =
            std::string(yyjson_get_str(key), yyjson_get_len(key));
        assigned[static_cast<std::size_t>(id)] = true;
    }
    if (std::find(assigned.begin(), assigned.end(), false) != assigned.end()) {
        fail(vocab_path, "token ids must be densely indexed");
    }
    std::ifstream merges_file(merges_path, std::ios::binary);
    if (!merges_file) {
        fail(merges_path, "cannot open tokenizer merges");
    }
    std::vector<std::string> merges;
    std::string line;
    while (std::getline(merges_file, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (!line.empty() && !line.starts_with("#version:")) {
            merges.push_back(line);
        }
    }
    std::vector<const char *> token_pointers;
    std::vector<const char *> merge_pointers;
    token_pointers.reserve(tokens.size());
    merge_pointers.reserve(merges.size());
    for (const auto &token : tokens) token_pointers.push_back(token.c_str());
    for (const auto &merge : merges) merge_pointers.push_back(merge.c_str());
    gguf_set_val_str(context, "tokenizer.ggml.model", "gpt2");
    gguf_set_arr_str(context, "tokenizer.ggml.tokens", token_pointers.data(), token_pointers.size());
    gguf_set_arr_str(context, "tokenizer.ggml.merges", merge_pointers.data(), merge_pointers.size());
}

std::uint16_t read_u16(const unsigned char *data) {
    return static_cast<std::uint16_t>(data[0] | (static_cast<std::uint16_t>(data[1]) << 8));
}

std::uint32_t read_u32(const unsigned char *data) {
    return static_cast<std::uint32_t>(data[0]) |
        (static_cast<std::uint32_t>(data[1]) << 8) |
        (static_cast<std::uint32_t>(data[2]) << 16) |
        (static_cast<std::uint32_t>(data[3]) << 24);
}

#ifdef ACESTEP_HAS_ZLIB
std::optional<std::vector<float>> read_silence_latent(const fs::path &path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        fail(path, "cannot open silence_latent.pt");
    }
    input.seekg(0, std::ios::end);
    const auto length = input.tellg();
    if (length < 22) {
        fail(path, "invalid ZIP archive");
    }
    const auto tail_size = static_cast<std::size_t>(std::min<std::streamoff>(length, 65557));
    std::vector<unsigned char> tail(tail_size);
    input.seekg(length - static_cast<std::streamoff>(tail_size), std::ios::beg);
    input.read(reinterpret_cast<char *>(tail.data()), static_cast<std::streamsize>(tail.size()));
    if (!input) {
        fail(path, "cannot read ZIP directory");
    }
    std::optional<std::size_t> eocd;
    for (std::size_t i = tail.size() - 22;; --i) {
        if (read_u32(tail.data() + i) == 0x06054b50u) {
            eocd = i;
            break;
        }
        if (i == 0) break;
    }
    if (!eocd) {
        fail(path, "ZIP central directory not found");
    }
    const auto *end = tail.data() + *eocd;
    const auto entry_count = read_u16(end + 10);
    const auto directory_size = read_u32(end + 12);
    const auto directory_offset = read_u32(end + 16);
    if (directory_offset == 0xffffffffu || directory_size == 0xffffffffu) {
        fail(path, "ZIP64 silence archives are not supported");
    }
    input.clear();
    input.seekg(directory_offset, std::ios::beg);
    for (std::uint32_t i = 0; i < entry_count; ++i) {
        std::array<unsigned char, 46> header{};
        input.read(reinterpret_cast<char *>(header.data()), static_cast<std::streamsize>(header.size()));
        if (!input || read_u32(header.data()) != 0x02014b50u) {
            fail(path, "invalid ZIP central directory entry");
        }
        const auto method = read_u16(header.data() + 10);
        const auto compressed_size = read_u32(header.data() + 20);
        const auto uncompressed_size = read_u32(header.data() + 24);
        const auto name_size = read_u16(header.data() + 28);
        const auto extra_size = read_u16(header.data() + 30);
        const auto comment_size = read_u16(header.data() + 32);
        const auto local_offset = read_u32(header.data() + 42);
        std::string name(name_size, '\0');
        input.read(name.data(), static_cast<std::streamsize>(name.size()));
        if (!input) fail(path, "truncated ZIP filename");
        if (name.ends_with("/data/0") || name == "data/0") {
            constexpr std::uint64_t expected_bytes = 64ull * 15000ull * sizeof(float);
            if (method != 0 && method != 8) {
                fail(path, "unsupported compression method for silence_latent.pt");
            }
            if (static_cast<std::uint64_t>(local_offset) + 30ull > static_cast<std::uint64_t>(length)) {
                fail(path, "invalid ZIP local file header offset");
            }
            input.seekg(static_cast<std::streamoff>(local_offset), std::ios::beg);
            std::array<unsigned char, 30> local{};
            input.read(reinterpret_cast<char *>(local.data()), static_cast<std::streamsize>(local.size()));
            if (!input || read_u32(local.data()) != 0x04034b50u) {
                fail(path, "invalid ZIP local file header");
            }
            const auto local_name_size = read_u16(local.data() + 26);
            const auto local_extra_size = read_u16(local.data() + 28);
            const auto data_offset = static_cast<std::uint64_t>(local_offset) + 30 + local_name_size + local_extra_size;
            if (data_offset > static_cast<std::uint64_t>(length) ||
                static_cast<std::uint64_t>(compressed_size) > static_cast<std::uint64_t>(length) - data_offset) {
                fail(path, "truncated silence_latent.pt tensor");
            }
            if (method == 0 && compressed_size != expected_bytes) {
                fail(path, "silence latent must contain exactly 64x15000 float32 values");
            }
            if (method == 8 && uncompressed_size != expected_bytes) {
                fail(path, "silence latent must contain exactly 64x15000 float32 values");
            }
            input.seekg(static_cast<std::streamoff>(data_offset), std::ios::beg);
            std::vector<unsigned char> compressed(compressed_size);
            input.read(reinterpret_cast<char *>(compressed.data()), static_cast<std::streamsize>(compressed.size()));
            if (!input) fail(path, "truncated silence_latent.pt tensor");
            if (method == 0) {
                std::vector<float> transposed(64ull * 15000ull);
                for (std::size_t row = 0; row < 15000; ++row) {
                    for (std::size_t column = 0; column < 64; ++column) {
                        std::memcpy(&transposed[row * 64 + column],
                            compressed.data() + (column * 15000 + row) * sizeof(float), sizeof(float));
                    }
                }
                return transposed;
            }
            std::vector<unsigned char> output(uncompressed_size);
            z_stream stream{};
            stream.next_in = compressed.data();
            stream.avail_in = static_cast<uInt>(compressed.size());
            stream.next_out = output.data();
            stream.avail_out = static_cast<uInt>(output.size());
            if (inflateInit2(&stream, -MAX_WBITS) != Z_OK) {
                fail(path, "cannot initialize ZIP decompressor");
            }
            const auto status = inflate(&stream, Z_FINISH);
            inflateEnd(&stream);
            if (status != Z_STREAM_END || stream.total_out != uncompressed_size) {
                fail(path, "cannot decompress silence_latent.pt tensor");
            }
            std::vector<float> transposed(64ull * 15000ull);
            for (std::size_t row = 0; row < 15000; ++row) {
                for (std::size_t column = 0; column < 64; ++column) {
                    std::memcpy(&transposed[row * 64 + column],
                        output.data() + (column * 15000 + row) * sizeof(float), sizeof(float));
                }
            }
            return transposed;
        }
        input.seekg(static_cast<std::streamoff>(extra_size + comment_size), std::ios::cur);
    }
    return std::nullopt;
}

std::optional<std::vector<float>> add_silence_latent(
    gguf_context *context,
    const fs::path &model_dir,
    ggml_context *tensor_context,
    const LogCallback &logger) {
    const auto path = model_dir / "silence_latent.pt";
    if (!fs::exists(path)) return std::nullopt;
    log_message(logger, ConverterLogLevel::info, "including optional silence_latent.pt");
    auto transposed = read_silence_latent(path);
    if (!transposed) return std::nullopt;
    constexpr std::size_t rows = 64;
    constexpr std::size_t columns = 15000;
    const std::int64_t dimensions[] = {static_cast<std::int64_t>(rows), static_cast<std::int64_t>(columns)};
    auto *tensor = ggml_new_tensor(tensor_context, GGML_TYPE_F32, 2, dimensions);
    std::memcpy(tensor->name, "silence_latent", sizeof("silence_latent"));
    gguf_add_tensor(context, tensor);
    return transposed;
}
#else
std::optional<std::vector<float>> add_silence_latent(
    gguf_context *, const fs::path &model_dir, ggml_context *, const LogCallback &logger) {
    if (fs::exists(model_dir / "silence_latent.pt")) {
        log_message(logger, ConverterLogLevel::warning,
            "zlib is unavailable; skipping optional silence_latent.pt");
    }
    return std::nullopt;
}
#endif

std::string compact_json(const yyjson_val *root, const fs::path &path) {
    std::size_t length = 0;
    char *text = yyjson_val_write(root, YYJSON_WRITE_NOFLAG, &length);
    if (!text) {
        fail(path, "cannot serialize configuration JSON");
    }
    std::string result(text, length);
    std::free(text);
    return result;
}

FILE *open_file(const fs::path &path, const wchar_t *wide_mode, const char *mode) {
#ifdef _WIN32
    (void)mode;
    FILE *file = nullptr;
    if (_wfopen_s(&file, path.c_str(), wide_mode) != 0) return nullptr;
    return file;
#else
    (void)wide_mode;
    return std::fopen(path.c_str(), mode);
#endif
}

bool seek_file(FILE *file, std::uint64_t offset) {
#ifdef _WIN32
    return _fseeki64(file, static_cast<__int64>(offset), SEEK_SET) == 0;
#else
    return fseeko(file, static_cast<off_t>(offset), SEEK_SET) == 0;
#endif
}

std::uint64_t tell_file(FILE *file) {
#ifdef _WIN32
    const auto offset = _ftelli64(file);
#else
    const auto offset = ftello(file);
#endif
    if (offset < 0) {
        throw std::runtime_error("failed to query output GGUF position");
    }
    return static_cast<std::uint64_t>(offset);
}

std::vector<float> decode_float_values(const std::vector<unsigned char> &raw, const std::string &dtype) {
    const auto count = raw.size() / (dtype == "F32" ? sizeof(float) : sizeof(std::uint16_t));
    std::vector<float> values(count);
    if (dtype == "F32") {
        std::memcpy(values.data(), raw.data(), raw.size());
    } else if (dtype == "F16") {
        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(raw.data()), values.data(),
            static_cast<std::int64_t>(count));
    } else {
        ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(raw.data()), values.data(),
            static_cast<std::int64_t>(count));
    }
    return values;
}

void fp32_to_bf16_round(const std::vector<float> &values, std::vector<unsigned char> &output) {
    output.resize(values.size() * sizeof(ggml_bf16_t));
    ggml_fp32_to_bf16_row(
        values.data(),
        reinterpret_cast<ggml_bf16_t *>(output.data()),
        static_cast<std::int64_t>(values.size()));
}

std::uint64_t source_element_size(const std::string &dtype) {
    return dtype == "F32" ? 4 : 2;
}

void write_tensor_data(
    FILE *output,
    const TensorInfo &tensor,
    std::uint64_t output_offset,
    std::uint64_t output_size,
    std::uint64_t row_size,
    std::uint64_t row_count) {
    std::ifstream input(tensor.file, std::ios::binary);
    if (!input) {
        fail(tensor.file, "cannot reopen Safetensors file");
    }
    const auto source_bytes = tensor.data_end - tensor.data_begin;
    const auto source_start = tensor.file_data_offset + tensor.data_begin;
    if (row_count == 0 || row_size == 0 || row_count > std::numeric_limits<std::uint64_t>::max() / row_size ||
        row_count * row_size > std::numeric_limits<std::uint64_t>::max() / source_element_size(tensor.dtype) ||
        row_count * row_size * source_element_size(tensor.dtype) != source_bytes) {
        fail(tensor.file, "tensor dimensions do not match the payload");
    }
    const bool quantized = ggml_is_quantized(tensor.output_type);
    const auto source_row_bytes = row_size * source_element_size(tensor.dtype);
    const auto target_row_bytes = ggml_row_size(tensor.output_type, static_cast<std::int64_t>(row_size));
    const std::uint64_t max_chunk_elements = 4ull * 1024ull * 1024ull;
    const auto chunk_rows = std::max<std::uint64_t>(1, std::min<std::uint64_t>(
        256, max_chunk_elements / row_size));
    std::uint64_t written = 0;
    for (std::uint64_t first_row = 0; first_row < row_count; first_row += chunk_rows) {
        const auto current_rows = std::min(chunk_rows, row_count - first_row);
        const auto source_size = current_rows * source_row_bytes;
        if (source_size > std::numeric_limits<std::size_t>::max()) {
            fail(tensor.file, "tensor chunk is too large for this platform");
        }
        std::vector<unsigned char> source(static_cast<std::size_t>(source_size));
        input.clear();
        input.seekg(static_cast<std::streamoff>(source_start + first_row * source_row_bytes), std::ios::beg);
        input.read(reinterpret_cast<char *>(source.data()), static_cast<std::streamsize>(source.size()));
        if (input.gcount() != static_cast<std::streamsize>(source.size())) {
            fail(tensor.file, "truncated tensor data for '" + tensor.name + "'");
        }
        std::vector<unsigned char> converted;
        if (!quantized &&
            ((tensor.output_type == GGML_TYPE_BF16 && tensor.dtype == "BF16") ||
             (tensor.output_type == GGML_TYPE_F16 && tensor.dtype == "F16") ||
             (tensor.output_type == GGML_TYPE_F32 && tensor.dtype == "F32"))) {
            converted = std::move(source);
        } else {
            const auto values = decode_float_values(source, tensor.dtype);
            if (quantized) {
                const auto output_bytes = static_cast<std::size_t>(current_rows * target_row_bytes);
                converted.resize(output_bytes);
                const auto count = ggml_quantize_chunk(
                    tensor.output_type, values.data(), converted.data(), 0,
                    static_cast<std::int64_t>(current_rows), static_cast<std::int64_t>(row_size), nullptr);
                if (count != output_bytes) {
                    fail(tensor.file, "ggml quantizer wrote an unexpected size for '" + tensor.name + "'");
                }
            } else if (tensor.output_type == GGML_TYPE_F32) {
                converted.resize(values.size() * sizeof(float));
                std::memcpy(converted.data(), values.data(), converted.size());
            } else if (tensor.output_type == GGML_TYPE_F16) {
                converted.resize(values.size() * sizeof(ggml_fp16_t));
                ggml_fp32_to_fp16_row(
                    values.data(),
                    reinterpret_cast<ggml_fp16_t *>(converted.data()),
                    static_cast<std::int64_t>(values.size()));
            } else {
                fp32_to_bf16_round(values, converted);
            }
        }
        if (written > output_size || converted.size() > output_size - written ||
            !seek_file(output, output_offset + written) ||
            std::fwrite(converted.data(), 1, converted.size(), output) != converted.size()) {
            fail(tensor.file, "failed to write tensor '" + tensor.name + "'");
        }
        written += converted.size();
    }
    if (written != output_size) {
        fail(tensor.file, "converted tensor size mismatch for '" + tensor.name + "'");
    }
}

void set_tensor_type(
    TensorInfo &tensor,
    ConverterQuantization quantization,
    const LogCallback &logger) {
    const auto target = ggml_quantization_type(quantization);
    if (target == GGML_TYPE_F32 || target == GGML_TYPE_F16 || target == GGML_TYPE_BF16) {
        tensor.output_type = target;
        return;
    }

    if (tensor.shape.empty()) {
        tensor.output_type = GGML_TYPE_BF16;
        return;
    }
    if (tensor.shape.size() > 2) {
        log_message(logger, ConverterLogLevel::info,
            tensor.name + ": kept BF16 (non-matrix tensors are not block-quantized)");
        tensor.output_type = GGML_TYPE_BF16;
        return;
    }
    if (quantization != ConverterQuantization::q8_0 && tensor.shape.size() == 1) {
        log_message(logger, ConverterLogLevel::info,
            tensor.name + ": kept BF16 (K-quant leaves vectors in BF16)");
        tensor.output_type = GGML_TYPE_BF16;
        return;
    }
    const auto row_size = tensor.shape.back();
    const auto block = static_cast<std::uint64_t>(ggml_blck_size(target));
    if (row_size % block != 0) {
        log_message(logger, ConverterLogLevel::info,
            tensor.name + ": kept BF16 (row size is not divisible by " + std::to_string(block) + ")");
        tensor.output_type = GGML_TYPE_BF16;
        return;
    }
    if (ggml_quantize_requires_imatrix(target)) {
        throw std::runtime_error(
            "selected quantization '" + std::string(converter_quantization_name(quantization)) +
            "' requires an importance matrix");
    }
    tensor.output_type = target;
}

std::size_t validate_existing_output(
    const fs::path &path,
    const ModelSpec &model,
    ConverterQuantization quantization) {
    gguf_init_params params{};
    params.no_alloc = true;
    ggml_context *tensor_context = nullptr;
    params.ctx = &tensor_context;
    auto *raw_file = open_file(path, L"rb", "rb");
    if (!raw_file) {
        throw std::runtime_error("cannot open existing GGUF: " + path_utf8(path));
    }
    std::unique_ptr<FILE, decltype(&std::fclose)> file(raw_file, std::fclose);
    auto *raw_gguf = gguf_init_from_file_ptr(file.get(), params);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(raw_gguf, gguf_free);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> tensors(tensor_context, ggml_free);
    if (!gguf) {
        throw std::runtime_error(
            "existing output is not a readable GGUF: " + path_utf8(path) + " (use force to replace it)");
    }

    const auto architecture_key = gguf_find_key(gguf.get(), "general.architecture");
    const auto name_key = gguf_find_key(gguf.get(), "general.name");
    const auto profile_key = gguf_find_key(gguf.get(), "acestep.converter.quantization");
    const auto expected_architecture = std::string("acestep-") + model.role;
    const auto expected_profile = converter_quantization_name(quantization);
    if (architecture_key < 0 || name_key < 0 ||
        gguf_get_kv_type(gguf.get(), architecture_key) != GGUF_TYPE_STRING ||
        gguf_get_kv_type(gguf.get(), name_key) != GGUF_TYPE_STRING ||
        std::string(gguf_get_val_str(gguf.get(), architecture_key)) != expected_architecture ||
        std::string(gguf_get_val_str(gguf.get(), name_key)) != model.name) {
        throw std::runtime_error(
            "existing GGUF is not the requested ACE-Step model: " + path_utf8(path) +
            " (use force to replace it)");
    }
    if (profile_key >= 0 &&
        (gguf_get_kv_type(gguf.get(), profile_key) != GGUF_TYPE_STRING ||
         std::string(gguf_get_val_str(gguf.get(), profile_key)) != expected_profile)) {
        throw std::runtime_error(
            "existing GGUF uses a different converter profile: " + path_utf8(path) +
            " (use force to replace it)");
    }

    const auto tensor_count = gguf_get_n_tensors(gguf.get());
    if (tensor_count <= 0) {
        throw std::runtime_error("existing GGUF contains no tensors: " + path_utf8(path));
    }
    std::error_code error;
    const auto file_size_native = fs::file_size(path, error);
    if (error) {
        throw std::runtime_error(
            "cannot determine existing GGUF size '" + path_utf8(path) + "': " + error.message());
    }
    const auto file_size = static_cast<std::uint64_t>(file_size_native);
    const auto data_offset = static_cast<std::uint64_t>(gguf_get_data_offset(gguf.get()));
    if (data_offset > file_size) {
        throw std::runtime_error("existing GGUF tensor data is truncated: " + path_utf8(path));
    }

    const auto expected_type = ggml_quantization_type(quantization);
    const bool precision_profile = expected_type == GGML_TYPE_F32 ||
        expected_type == GGML_TYPE_F16 || expected_type == GGML_TYPE_BF16;
    bool expected_quantized_tensor_found = false;
    for (std::int64_t i = 0; i < tensor_count; ++i) {
        const auto tensor_offset = static_cast<std::uint64_t>(gguf_get_tensor_offset(gguf.get(), i));
        const auto tensor_size = static_cast<std::uint64_t>(gguf_get_tensor_size(gguf.get(), i));
        if (tensor_offset > file_size - data_offset ||
            tensor_size > file_size - data_offset - tensor_offset) {
            throw std::runtime_error("existing GGUF tensor data is truncated: " + path_utf8(path));
        }

        const auto type = gguf_get_tensor_type(gguf.get(), i);
        if (precision_profile) {
            const auto *tensor_name = gguf_get_tensor_name(gguf.get(), i);
            const bool bf16_special_tensor = tensor_name &&
                std::string_view(tensor_name) == "null_condition_emb" &&
                type == GGML_TYPE_BF16;
            const bool silence_latent = tensor_name &&
                std::string_view(tensor_name) == "silence_latent" &&
                type == GGML_TYPE_F32;
            if (type != expected_type && !bf16_special_tensor && !silence_latent) {
                throw std::runtime_error(
                    "existing GGUF tensor precision does not match the requested profile: " +
                    path_utf8(path) + " (use force to replace it)");
            }
        } else if (type == expected_type) {
            expected_quantized_tensor_found = true;
        } else if (type != GGML_TYPE_BF16 && type != GGML_TYPE_F16 && type != GGML_TYPE_F32) {
            throw std::runtime_error(
                "existing GGUF contains an incompatible tensor type: " + path_utf8(path) +
                " (use force to replace it)");
        }
    }
    if (!precision_profile && !expected_quantized_tensor_found) {
        throw std::runtime_error(
            "existing GGUF does not contain tensors using the requested quantization: " +
            path_utf8(path) + " (use force to replace it)");
    }
    return static_cast<std::size_t>(tensor_count);
}

ConverterResult convert_model_impl(
    const ModelSpec &model,
    const fs::path &input_root,
    const fs::path &output_root,
    ConverterQuantization quantization,
    bool force,
    const LogCallback &logger,
    const std::function<void(std::size_t, std::size_t)> &progress) {
    auto quantization_text = std::string(converter_quantization_name(quantization));
    std::transform(quantization_text.begin(), quantization_text.end(), quantization_text.begin(),
        [](unsigned char ch) { return static_cast<char>(std::toupper(ch)); });
    const auto output_path = output_root / model.role /
        path_from_utf8(std::string(model.name) + "-" + std::string(quantization_text) + ".gguf");
    if (fs::exists(output_path) && !force) {
        const auto tensor_count = validate_existing_output(output_path, model, quantization);
        log_message(logger, ConverterLogLevel::info, "output already exists: " + path_utf8(output_path));
        return {output_path, false, tensor_count};
    }

    const auto model_dir = input_root / path_from_utf8(model.relative_path);
    const auto config_path = model_dir / "config.json";
    if (!fs::is_directory(model_dir) || !fs::exists(config_path)) {
        throw std::runtime_error("source model not found: " + path_utf8(model_dir));
    }
    auto files = find_safetensors(model_dir);
    if (files.empty()) {
        throw std::runtime_error("no complete Safetensors checkpoint found in " + path_utf8(model_dir));
    }
    auto config_document = read_json(config_path);
    auto *config = yyjson_doc_get_root(config_document.get());
    if (!yyjson_is_obj(config)) {
        fail(config_path, "config must be a JSON object");
    }
    const auto config_json = compact_json(config, config_path);

    std::vector<TensorInfo> tensors;
    std::size_t total_source_tensors = 0;
    const auto target_type = ggml_quantization_type(quantization);
    const bool precision_profile = target_type == GGML_TYPE_F32 ||
        target_type == GGML_TYPE_F16 || target_type == GGML_TYPE_BF16;
    std::size_t quantized_tensor_count = 0;
    for (auto &file : files) {
        total_source_tensors += file.tensors.size();
        for (auto &tensor : file.tensors) {
            tensor.output_name = tensor_name_for_role(tensor.name, model.role);
            set_tensor_type(tensor, quantization, logger);
            if (std::string_view(model.role) == "dit" && tensor.name == "null_condition_emb") {
                tensor.output_type = GGML_TYPE_BF16;
            }
            if (!precision_profile && tensor.output_type == target_type) {
                ++quantized_tensor_count;
            }
            tensors.push_back(std::move(tensor));
        }
    }
    if (!precision_profile && quantized_tensor_count == 0) {
        throw std::runtime_error(
            "no eligible tensors for quantization '" +
            std::string(converter_quantization_name(quantization)) +
            "' in model '" + std::string(model.name) + "'");
    }
    std::sort(tensors.begin(), tensors.end(), [](const auto &left, const auto &right) {
        return left.output_name < right.output_name;
    });
    std::set<std::string> names;
    for (const auto &tensor : tensors) {
        if (!names.insert(tensor.output_name).second) {
            throw std::runtime_error("duplicate output tensor name: " + tensor.output_name);
        }
    }

    std::error_code error;
    fs::create_directories(output_path.parent_path(), error);
    if (error) {
        throw std::runtime_error("cannot create output directory '" + path_utf8(output_path.parent_path()) +
            "': " + error.message());
    }
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    auto temporary_path = output_path;
    temporary_path += ".tmp-" + std::to_string(nonce);
    auto backup_path = output_path;
    backup_path += ".backup-" + std::to_string(nonce);
    log_message(logger, ConverterLogLevel::info,
        "converting " + std::string(model.name) + " from " + std::to_string(files.size()) +
        " Safetensors shard(s) to " + path_utf8(output_path));

    ggml_init_params tensor_params{};
    tensor_params.mem_size = 64ull * 1024ull * 1024ull;
    tensor_params.no_alloc = true;
    auto *tensor_context = ggml_init(tensor_params);
    if (!tensor_context) {
        throw std::runtime_error("cannot create GGML tensor metadata context");
    }
    gguf_context *gguf = gguf_init_empty();
    if (!gguf) {
        ggml_free(tensor_context);
        throw std::runtime_error("cannot create GGUF context");
    }
    FILE *output = nullptr;
    std::optional<std::vector<float>> silence_latent;
    try {
        const auto architecture = std::string("acestep-") + model.role;
        const auto profile_name = std::string(converter_quantization_name(quantization));
        gguf_set_val_str(gguf, "general.architecture", architecture.c_str());
        gguf_set_val_str(gguf, "general.name", model.name);
        gguf_set_val_str(gguf, "acestep.converter.quantization", profile_name.c_str());
        add_metadata(gguf, config, model.role, config_json);
        if (std::string_view(model.role) == "lm" || std::string_view(model.role) == "text-encoder") {
            add_tokenizer(gguf, model_dir);
        }
        for (auto &tensor_info : tensors) {
            std::vector<std::int64_t> dimensions;
            dimensions.reserve(tensor_info.shape.size());
            for (auto dimension = tensor_info.shape.rbegin(); dimension != tensor_info.shape.rend(); ++dimension) {
                dimensions.push_back(static_cast<std::int64_t>(*dimension));
            }
            if (dimensions.empty()) dimensions.push_back(1);
            auto *tensor = ggml_new_tensor(
                tensor_context,
                tensor_info.output_type,
                static_cast<int>(dimensions.size()),
                dimensions.data());
            if (!tensor) {
                throw std::runtime_error("cannot create GGML tensor metadata for '" + tensor_info.output_name + "'");
            }
            if (tensor_info.output_name.size() >= sizeof(tensor->name)) {
                throw std::runtime_error("tensor name exceeds GGUF limit: " + tensor_info.output_name);
            }
            std::memcpy(tensor->name, tensor_info.output_name.c_str(), tensor_info.output_name.size() + 1);
            gguf_add_tensor(gguf, tensor);
        }
        if (std::string_view(model.role) == "dit") {
            silence_latent = add_silence_latent(gguf, model_dir, tensor_context, logger);
        }

        output = open_file(temporary_path, L"wb", "wb");
        if (!output) {
            throw std::runtime_error("cannot create temporary output '" + path_utf8(temporary_path) + "'");
        }
        if (!gguf_write_to_file_ptr(gguf, output, true)) {
            throw std::runtime_error("failed to write GGUF metadata");
        }
        const auto data_offset = tell_file(output);
        for (std::size_t i = 0; i < tensors.size(); ++i) {
            const auto &tensor_info = tensors[i];
            const auto *ne = gguf_get_tensor_ne(gguf, static_cast<std::int64_t>(i));
            std::uint64_t row_count = 1;
            for (int dimension = 1; dimension < GGML_MAX_DIMS; ++dimension) {
                if (ne[dimension] <= 0 ||
                    row_count > std::numeric_limits<std::uint64_t>::max() / static_cast<std::uint64_t>(ne[dimension])) {
                    throw std::runtime_error("tensor dimensions overflow: " + tensor_info.output_name);
                }
                row_count *= static_cast<std::uint64_t>(ne[dimension]);
            }
            const auto row_size = static_cast<std::uint64_t>(ne[0]);
            const auto output_size = static_cast<std::uint64_t>(
                gguf_get_tensor_size(gguf, static_cast<std::int64_t>(i)));
            write_tensor_data(
                output,
                tensor_info,
                data_offset + gguf_get_tensor_offset(gguf, static_cast<std::int64_t>(i)),
                output_size,
                row_size,
                row_count);
            if (progress) {
                progress(i + 1, tensors.size());
            }
        }
        if (silence_latent) {
            const auto index = static_cast<std::int64_t>(tensors.size());
            const auto size = gguf_get_tensor_size(gguf, index);
            const auto offset = data_offset + gguf_get_tensor_offset(gguf, index);
            if (size != silence_latent->size() * sizeof(float) || !seek_file(output, offset) ||
                std::fwrite(silence_latent->data(), 1, static_cast<std::size_t>(size), output) != size) {
                throw std::runtime_error("failed to write silence_latent tensor");
            }
        }
        const auto total_gguf_tensors = gguf_get_n_tensors(gguf);
        if (total_gguf_tensors > 0) {
            const auto alignment = static_cast<std::uint64_t>(gguf_get_alignment(gguf));
            const auto last_idx = total_gguf_tensors - 1;
            const auto last_end = data_offset +
                static_cast<std::uint64_t>(gguf_get_tensor_offset(gguf, last_idx)) +
                static_cast<std::uint64_t>(gguf_get_tensor_size(gguf, last_idx));
            const auto rem = alignment > 0 ? (last_end - data_offset) % alignment : 0;
            if (rem != 0) {
                const auto pad = static_cast<std::size_t>(alignment - rem);
                std::vector<std::uint8_t> zeros(pad, 0);
                if (!seek_file(output, last_end) ||
                    std::fwrite(zeros.data(), 1, zeros.size(), output) != zeros.size()) {
                    throw std::runtime_error("failed to write GGUF trailing alignment padding");
                }
            }
        }
        if (std::fflush(output) != 0) {
            throw std::runtime_error("failed to flush GGUF output");
        }
        std::fclose(output);
        output = nullptr;
        gguf_free(gguf);
        gguf = nullptr;
        ggml_free(tensor_context);
        tensor_context = nullptr;

        if (force && fs::exists(output_path)) {
            fs::rename(output_path, backup_path);
            try {
                fs::rename(temporary_path, output_path);
            } catch (...) {
                std::error_code restore_error;
                fs::rename(backup_path, output_path, restore_error);
                if (restore_error) {
                    throw std::runtime_error("cannot install converted output; previous output is preserved at '" +
                        path_utf8(backup_path) + "', and restoring it failed: " + restore_error.message());
                }
                throw;
            }
            fs::remove(backup_path, error);
            if (error) {
                log_message(logger, ConverterLogLevel::warning,
                    "could not remove replaced output backup '" + path_utf8(backup_path) +
                    "': " + error.message());
            }
        } else {
            fs::rename(temporary_path, output_path);
        }
    } catch (...) {
        if (output) std::fclose(output);
        if (gguf) gguf_free(gguf);
        if (tensor_context) ggml_free(tensor_context);
        fs::remove(temporary_path, error);
        throw;
    }
    const std::size_t written_tensor_count = total_source_tensors + (silence_latent ? 1u : 0u);
    log_message(logger, ConverterLogLevel::info,
        "converted " + std::to_string(written_tensor_count) + " tensors to " + path_utf8(output_path));
    return {output_path, true, written_tensor_count};
}

} // namespace

std::string_view converter_quantization_name(ConverterQuantization quantization) noexcept {
    switch (quantization) {
        case ConverterQuantization::f32: return "f32";
        case ConverterQuantization::f16: return "f16";
        case ConverterQuantization::bf16: return "bf16";
        case ConverterQuantization::q2_k: return "q2_k";
        case ConverterQuantization::q3_k: return "q3_k";
        case ConverterQuantization::q4_0: return "q4_0";
        case ConverterQuantization::q4_1: return "q4_1";
        case ConverterQuantization::q8_0: return "q8_0";
        case ConverterQuantization::q5_0: return "q5_0";
        case ConverterQuantization::q5_1: return "q5_1";
        case ConverterQuantization::q4_k: return "q4_k";
        case ConverterQuantization::q5_k: return "q5_k";
        case ConverterQuantization::q6_k: return "q6_k";
    }
    return {};
}

std::vector<ConverterModelInfo> converter_models() {
    std::vector<ConverterModelInfo> result;
    result.reserve(std::size(kModels));
    for (const auto &model : kModels) {
        result.push_back({model.name, model.role, model.relative_path});
    }
    return result;
}

std::vector<std::string> converter_presets() {
    return {"recommended", "studio", "xl-studio", "lite"};
}

std::expected<std::vector<ConverterPresetJob>, std::string> converter_preset_jobs(
    std::string_view preset) {
    if (preset == "recommended") {
        return std::vector<ConverterPresetJob>{
            {"vae", ConverterQuantization::bf16},
            {"Qwen3-Embedding-0.6B", ConverterQuantization::q8_0},
            {"acestep-5Hz-lm-1.7B", ConverterQuantization::q8_0},
            {"acestep-v15-turbo", ConverterQuantization::q8_0},
        };
    }
    if (preset == "studio") {
        return std::vector<ConverterPresetJob>{
            {"vae", ConverterQuantization::bf16},
            {"Qwen3-Embedding-0.6B", ConverterQuantization::q8_0},
            {"acestep-5Hz-lm-4B", ConverterQuantization::q8_0},
            {"acestep-v15-base", ConverterQuantization::q8_0},
        };
    }
    if (preset == "xl-studio") {
        return std::vector<ConverterPresetJob>{
            {"vae", ConverterQuantization::bf16},
            {"Qwen3-Embedding-0.6B", ConverterQuantization::bf16},
            {"acestep-5Hz-lm-4B", ConverterQuantization::q8_0},
            {"acestep-v15-xl-base", ConverterQuantization::q8_0},
        };
    }
    if (preset == "lite") {
        return std::vector<ConverterPresetJob>{
            {"vae", ConverterQuantization::bf16},
            {"Qwen3-Embedding-0.6B", ConverterQuantization::q8_0},
            {"acestep-5Hz-lm-0.6B", ConverterQuantization::q8_0},
            {"acestep-v15-turbo", ConverterQuantization::q4_k},
        };
    }
    return std::unexpected("unknown converter preset: " + std::string(preset));
}

std::expected<std::filesystem::path, std::string> converter_output_path(
    std::string_view model_name,
    const std::filesystem::path &output_root,
    ConverterQuantization quantization) {
    const auto quantization_text = converter_quantization_name(quantization);
    if (quantization_text.empty()) {
        return std::unexpected("invalid converter quantization");
    }
    const auto model = std::find_if(std::begin(kModels), std::end(kModels), [&](const auto &entry) {
        return model_name == entry.name;
    });
    if (model == std::end(kModels)) {
        return std::unexpected("unsupported converter model: " + std::string(model_name));
    }
    auto suffix = std::string(quantization_text);
    std::transform(suffix.begin(), suffix.end(), suffix.begin(),
        [](unsigned char ch) { return static_cast<char>(std::toupper(ch)); });
    return output_root / model->role /
        path_from_utf8(std::string(model->name) + "-" + suffix + ".gguf");
}

std::expected<ConverterResult, std::string> convert_model(const ConverterOptions &options) {
    if (options.input_root.empty() || options.output_root.empty()) {
        return std::unexpected("converter input_root and output_root must be specified");
    }
    if (converter_quantization_name(options.quantization).empty()) {
        return std::unexpected("invalid converter quantization");
    }
    const auto model = std::find_if(std::begin(kModels), std::end(kModels), [&](const auto &entry) {
        return options.model_name == entry.name;
    });
    if (model == std::end(kModels)) {
        return std::unexpected("unsupported converter model: " + options.model_name);
    }
    try {
        return convert_model_impl(
            *model,
            options.input_root,
            options.output_root,
            options.quantization,
            options.force,
            options.log,
            options.progress);
    } catch (const std::exception &error) {
        return std::unexpected(error.what());
    }
}

}  // namespace acestep
