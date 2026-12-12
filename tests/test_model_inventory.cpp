#include <cassert>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>

int main() {
    const std::filesystem::path model_dir =
        std::filesystem::path(__FILE__).parent_path().parent_path() / ".models" / "gguf";
    const std::string required[] = {
        "Qwen3-Embedding-0.6B-Q8_0.gguf",
        "vae-BF16.gguf",
        "acestep-v15-turbo-Q8_0.gguf",
    };
    if (!std::filesystem::is_directory(model_dir)) {
        std::fprintf(stderr, "[SKIP] model inventory: model directory is absent: %s\n", model_dir.string().c_str());
        return 0;
    }

    std::map<std::string, std::uintmax_t> files;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(model_dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".gguf") {
            files.emplace(entry.path().filename().string(), entry.file_size());
        }
    }

    bool has_q8_lm = false;
    for (const char* name : {
             "acestep-5Hz-lm-0.6B-Q8_0.gguf",
             "acestep-5Hz-lm-1.7B-Q8_0.gguf",
             "acestep-5Hz-lm-4B-Q8_0.gguf",
         }) {
        has_q8_lm = has_q8_lm || files.find(name) != files.end();
    }
    if (!has_q8_lm) {
        std::fprintf(stderr, "[SKIP] model inventory: no Q8_0 language model is installed\n");
        return 0;
    }

    for (const auto& name : required) {
        const auto found = files.find(name);
        if (found == files.end()) {
            std::fprintf(stderr, "[SKIP] model inventory: missing %s\n", name.c_str());
            return 0;
        }
        assert(found->second > 1024);
    }
    return 0;
}
