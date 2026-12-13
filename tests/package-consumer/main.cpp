#include <acestep/engine.hpp>
#include <acestep/model_converter.hpp>

int main() {
    acestep::Engine engine(acestep::ModelPaths{});
    return acestep::converter_models().empty() ? 1 : 0;
}
