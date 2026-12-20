#include <acestep/engine.hpp>

#include <cassert>
#include <string>

int main() {
    acestep::ModelPaths paths;
    paths.lm = "missing-lm.gguf";
    paths.text_encoder = "missing-text-encoder.gguf";
    paths.dit = "missing-dit.gguf";
    paths.vae = "missing-vae.gguf";

    acestep::Engine engine(paths);
    assert(engine.model_paths().dit == paths.dit);

    const auto result = engine.load();
    assert(!result.has_value());

    acestep::GenerationRequest invalid_wavelet;
    invalid_wavelet.dcw_wavelet = "db4";
    const auto wavelet_result = engine.generate(invalid_wavelet);
    assert(!wavelet_result.has_value());
    assert(wavelet_result.error().find("Haar") != std::string::npos);

    acestep::GenerationRequest invalid_repaint_mode;
    invalid_repaint_mode.repaint_mode = "unknown";
    const auto repaint_result = engine.generate(invalid_repaint_mode);
    assert(!repaint_result.has_value());
    assert(repaint_result.error().find("repaint_mode") != std::string::npos);

    acestep::GenerationRequest invalid_sampler;
    invalid_sampler.sampler_mode = "rk4";
    const auto sampler_result = engine.generate(invalid_sampler);
    assert(!sampler_result.has_value());
    assert(sampler_result.error().find("sampler_mode") != std::string::npos);
    return 0;
}
