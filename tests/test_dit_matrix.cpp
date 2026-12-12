#include "model-store.h"

#include <cassert>
#include <cstdio>
#include <filesystem>
#include <map>
#include <string>

int main() {
    const auto model_dir = std::filesystem::path(__FILE__).parent_path().parent_path() / ".models" / "gguf";
    if (!std::filesystem::is_directory(model_dir)) {
        std::fprintf(stderr, "[SKIP] DiT matrix: model directory is absent: %s\n", model_dir.string().c_str());
        return 0;
    }
    const struct {
        const char* family;
        bool turbo;
        int hidden_size;
    } cases[] = {
        {"acestep-v15-turbo", true, 2048},
        {"acestep-v15-base", false, 2048},
        {"acestep-v15-sft", false, 2048},
        {"acestep-v15-xl-turbo", true, 2560},
        {"acestep-v15-xl-base", false, 2560},
        {"acestep-v15-xl-sft", false, 2560},
    };
    const char* formats[] = {"BF16", "Q8_0"};

    std::map<std::string, std::filesystem::path> available;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(model_dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".gguf") {
            available.emplace(entry.path().filename().string(), entry.path());
        }
    }
    ModelStore* store = store_create(EVICT_STRICT);
    assert(store != nullptr);
    bool tested_any = false;
    for (const auto& test : cases) {
        for (const char* format : formats) {
            const auto filename = std::string(test.family) + "-" + format + ".gguf";
            const auto found = available.find(filename);
            if (found == available.end()) {
                continue;
            }
            const auto& path = found->second;
            const DiTMeta* meta = store_dit_meta(store, path.string().c_str());
            assert(meta != nullptr);
            assert(meta->is_turbo == test.turbo);
            assert(meta->cfg.hidden_size == test.hidden_size);
            assert(meta->cfg.out_channels == 64);
            assert(!meta->silence_full.empty());
            tested_any = true;
        }
    }
    store_free(store);
    if (!tested_any) {
        std::fprintf(stderr, "[SKIP] DiT matrix: no recognized BF16 or Q8_0 DiT models are installed\n");
    }
    return 0;
}
