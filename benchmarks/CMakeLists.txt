add_executable(acestep-benchmark benchmark.cpp)
target_link_libraries(acestep-benchmark PRIVATE acestep::core)
target_include_directories(acestep-benchmark PRIVATE "${PROJECT_SOURCE_DIR}/src")

if(ACESTEP_USE_CUDA)
    set(ACESTEP_BENCHMARK_BACKEND "cuda")
elseif(ACESTEP_USE_VULKAN)
    set(ACESTEP_BENCHMARK_BACKEND "vulkan")
else()
    set(ACESTEP_BENCHMARK_BACKEND "cpu")
endif()

find_package(Git QUIET)
if(Git_FOUND)
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" rev-parse --short HEAD
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
        OUTPUT_VARIABLE ACESTEP_BENCHMARK_REVISION
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
endif()
if(NOT ACESTEP_BENCHMARK_REVISION)
    set(ACESTEP_BENCHMARK_REVISION "unknown")
endif()
target_compile_definitions(acestep-benchmark PRIVATE
    ACESTEP_BENCHMARK_BACKEND="${ACESTEP_BENCHMARK_BACKEND}"
    ACESTEP_BENCHMARK_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
    ACESTEP_BENCHMARK_REVISION="${ACESTEP_BENCHMARK_REVISION}"
    ACESTEP_BENCHMARK_PROFILING=$<BOOL:${ACESTEP_ENABLE_PROFILING}>
    ACESTEP_ENABLE_PROFILING=$<BOOL:${ACESTEP_ENABLE_PROFILING}>
)

if(MSVC)
    target_compile_options(acestep-benchmark PRIVATE /W4 /permissive- /utf-8 /Zc:__cplusplus)
    target_compile_definitions(acestep-benchmark PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX)
else()
    target_compile_options(acestep-benchmark PRIVATE -Wall -Wextra -Wpedantic)
endif()
