#include <acestep/engine.hpp>
#include <acestep/model_converter.hpp>

int main() {
    acestep::Engine engine(acestep::ModelPaths{});
    return acestep::converter_models().empty() ||
            acestep::converter_quantization_name(acestep::ConverterQuantization::f16) != "f16"
        ? 1
        : 0;
}
