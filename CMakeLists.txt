cmake_minimum_required(VERSION 3.21)
if(POLICY CMP0194)
    cmake_policy(SET CMP0194 OLD)
    set(CMAKE_POLICY_DEFAULT_CMP0194 OLD)
endif()
set(CMAKE_FIND_NO_INSTALL_PREFIX TRUE)
project(acestep_gguf VERSION 1.0.0 LANGUAGES CXX)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR AND CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    set(CMAKE_INSTALL_PREFIX "${PROJECT_SOURCE_DIR}/.dist/Release" CACHE PATH
        "Default project-local install staging directory" FORCE)
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_compile_definitions(GGML_MAX_NAME=128)

option(ACESTEP_BUILD_TESTS "Build ACE-Step library tests" OFF)
option(ACESTEP_BUILD_EXAMPLES "Build ACE-Step library examples" OFF)
option(ACESTEP_BUILD_BENCHMARKS "Build opt-in ACE-Step benchmark tools" OFF)
option(ACESTEP_BUILD_MODEL_TOOLS "Build native GGUF model tools" ON)
option(ACESTEP_BUILD_SHARED "Build a shared library" OFF)
option(ACESTEP_USE_CUDA "Enable CUDA support in GGML" OFF)
option(ACESTEP_ENABLE_CUDA_GRAPHS "Enable GGML CUDA graph capture" ON)
option(ACESTEP_USE_VULKAN "Enable Vulkan support in GGML" OFF)
option(ACESTEP_BUILD_E2E_TESTS "Enable model-backed end-to-end tests" OFF)
option(ACESTEP_ENABLE_INSTALL "Enable install and CMake package rules" ON)
option(ACESTEP_ENABLE_LOGGING "Enable runtime log output for diagnostic builds" OFF)
option(ACESTEP_ENABLE_VERBOSE_LOGGING "Enable verbose runtime logging output" OFF)
option(ACESTEP_ENABLE_DEBUG_DUMPS "Enable tensor debug-dump files for diagnostics" OFF)
option(ACESTEP_ENABLE_PROFILING "Enable runtime profiling and benchmark summaries" OFF)
option(ACESTEP_VAE_IMPLICIT_GEMM "Enable the experimental implicit-GEMM VAE Conv1D path (changes output numerics)" OFF)
set(ACESTEP_E2E_REFERENCE_AUDIO "" CACHE FILEPATH "16-bit PCM WAV used by the model-backed E2E test")
set(ACESTEP_E2E_LM_MODEL "acestep-5Hz-lm-0.6B-Q8_0.gguf" CACHE STRING "LM GGUF filename used by the model-backed E2E test")
set(ACESTEP_E2E_DIT_MODEL "acestep-v15-turbo-Q8_0.gguf" CACHE STRING "DiT GGUF filename used by the model-backed E2E test")
set(ACESTEP_E2E_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/e2e-output" CACHE PATH
    "Directory for model-backed E2E output and report")

include(FetchContent)

if(WIN32)
    set(MATH_LIBRARY "" CACHE STRING "Not needed on Windows" FORCE)
endif()

if(NOT TARGET ggml)
    FetchContent_Declare(
        ggml
        GIT_REPOSITORY https://github.com/ggml-org/ggml.git
        GIT_TAG v1.3.0
        GIT_SHALLOW TRUE
    )

    set(GGML_CUDA ${ACESTEP_USE_CUDA} CACHE BOOL "Enable GGML CUDA backend" FORCE)
    set(GGML_CUDA_GRAPHS ${ACESTEP_ENABLE_CUDA_GRAPHS} CACHE BOOL "Enable GGML CUDA graph capture" FORCE)
    set(GGML_VULKAN ${ACESTEP_USE_VULKAN} CACHE BOOL "Enable GGML Vulkan backend" FORCE)
    FetchContent_MakeAvailable(ggml)

    if(MSVC AND GGML_BACKEND_DL AND GGML_CPU_ALL_VARIANTS)
        # Keep the VBMI feature visible to the MSVC CPU-variant feature
        # scorers for Cannon Lake and Ice Lake.
        foreach(_variant cannonlake icelake)
            if(TARGET ggml-cpu-${_variant}-feats)
                target_compile_definitions(ggml-cpu-${_variant}-feats PRIVATE GGML_AVX512_VBMI)
            endif()
        endforeach()
    endif()
endif()

if(NOT TARGET yyjson)
    FetchContent_Declare(
        yyjson
        GIT_REPOSITORY https://github.com/ibireme/yyjson.git
        GIT_TAG 0.13.0
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(yyjson)
endif()

set(ACESTEP_SOURCES
    src/acestep/engine.cpp
    src/acestep/model-store.cpp
    src/acestep/pipeline-lm.cpp
    src/acestep/pipeline-synth.cpp
    src/acestep/pipeline-synth-ops.cpp
    src/acestep/pipeline-understand.cpp
    src/acestep/request.cpp
)

if(ACESTEP_BUILD_SHARED)
    add_library(acestep-core SHARED ${ACESTEP_SOURCES})
else()
    add_library(acestep-core STATIC ${ACESTEP_SOURCES})
endif()

add_library(acestep::core ALIAS acestep-core)
set_target_properties(acestep-core PROPERTIES EXPORT_NAME core)

target_include_directories(acestep-core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(acestep-core PUBLIC
    $<BUILD_INTERFACE:ggml>
    $<BUILD_INTERFACE:yyjson>
)
target_compile_features(acestep-core PUBLIC cxx_std_23)
target_compile_definitions(acestep-core PRIVATE
    ACESTEP_ENABLE_LOGGING=$<BOOL:${ACESTEP_ENABLE_LOGGING}>
    ACESTEP_ENABLE_VERBOSE_LOGGING=$<BOOL:${ACESTEP_ENABLE_VERBOSE_LOGGING}>
    ACESTEP_ENABLE_DEBUG_DUMPS=$<BOOL:${ACESTEP_ENABLE_DEBUG_DUMPS}>
    ACESTEP_ENABLE_PROFILING=$<BOOL:${ACESTEP_ENABLE_PROFILING}>
    ACESTEP_VAE_IMPLICIT_GEMM=$<BOOL:${ACESTEP_VAE_IMPLICIT_GEMM}>
)

add_library(acestep-converter STATIC src/converter/converter.cpp)
add_library(acestep::converter ALIAS acestep-converter)
set_target_properties(acestep-converter PROPERTIES EXPORT_NAME converter)
target_include_directories(acestep-converter
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(acestep-converter PUBLIC
    $<BUILD_INTERFACE:ggml>
    $<BUILD_INTERFACE:yyjson>
)
target_compile_features(acestep-converter PUBLIC cxx_std_23)
set(ACESTEP_WITH_ZLIB OFF)
set(ACESTEP_USE_SYSTEM_ZLIB OFF)
set(_acestep_install_prefix "${CMAKE_INSTALL_PREFIX}")
foreach(_zlib_path_var IN ITEMS ZLIB_INCLUDE_DIR ZLIB_LIBRARY ZLIB_LIBRARY_RELEASE ZLIB_LIBRARY_DEBUG)
    if(DEFINED ${_zlib_path_var})
        cmake_path(IS_PREFIX _acestep_install_prefix "${${_zlib_path_var}}" NORMALIZE _zlib_from_install_prefix)
        if(_zlib_from_install_prefix)
            foreach(_zlib_cache_var IN ITEMS
                ZLIB_FOUND ZLIB_INCLUDE_DIR ZLIB_LIBRARY ZLIB_LIBRARY_RELEASE ZLIB_LIBRARY_DEBUG
                ZLIB_VERSION_STRING ZLIB_VERSION
            )
                unset(${_zlib_cache_var})
                unset(${_zlib_cache_var} CACHE)
            endforeach()
            break()
        endif()
    endif()
endforeach()
find_package(ZLIB QUIET)
if(ZLIB_FOUND)
    set(ACESTEP_WITH_ZLIB ON)
    set(ACESTEP_USE_SYSTEM_ZLIB ON)
    target_link_libraries(acestep-converter PRIVATE ZLIB::ZLIB)
    target_compile_definitions(acestep-converter PRIVATE ACESTEP_HAS_ZLIB=1)
else()
    FetchContent_Declare(
        zlib
        GIT_REPOSITORY https://github.com/madler/zlib.git
        GIT_TAG v1.3.1
        GIT_SHALLOW TRUE
    )
    set(ZLIB_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(SKIP_INSTALL_ALL ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(zlib)
    if(TARGET zlibstatic)
        set(ACESTEP_WITH_ZLIB ON)
        set_property(TARGET zlibstatic PROPERTY INTERFACE_INCLUDE_DIRECTORIES
            "$<BUILD_INTERFACE:${zlib_SOURCE_DIR};${zlib_BINARY_DIR}>"
            "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
        )
        target_link_libraries(acestep-converter PRIVATE zlibstatic)
        target_compile_definitions(acestep-converter PRIVATE ACESTEP_HAS_ZLIB=1)
    elseif(TARGET ZLIB::ZLIB)
        set(ACESTEP_WITH_ZLIB ON)
        set(ACESTEP_USE_SYSTEM_ZLIB ON)
        target_link_libraries(acestep-converter PRIVATE ZLIB::ZLIB)
        target_compile_definitions(acestep-converter PRIVATE ACESTEP_HAS_ZLIB=1)
    endif()
endif()

if(MSVC)
    target_compile_options(acestep-converter PRIVATE /W4 /permissive- /utf-8 /Zc:__cplusplus)
    target_compile_definitions(acestep-converter PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(acestep-converter PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(ACESTEP_BUILD_MODEL_TOOLS)
    add_executable(acestep-gguf-quantize tools/quantize_gguf.cpp)
    target_link_libraries(acestep-gguf-quantize PRIVATE ggml)
    target_compile_features(acestep-gguf-quantize PRIVATE cxx_std_23)
    set_target_properties(acestep-gguf-quantize PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
    add_executable(acestep-gguf-convert tools/convert_models.cpp)
    target_link_libraries(acestep-gguf-convert PRIVATE acestep::converter)
    target_compile_features(acestep-gguf-convert PRIVATE cxx_std_23)
    target_compile_definitions(acestep-gguf-convert PRIVATE
        ACESTEP_PROJECT_ROOT="${PROJECT_SOURCE_DIR}"
    )
    set_target_properties(acestep-gguf-convert PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
    if(MSVC)
        target_compile_options(acestep-gguf-quantize PRIVATE /W4 /permissive- /utf-8 /Zc:__cplusplus)
        target_compile_definitions(acestep-gguf-quantize PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX _CRT_SECURE_NO_WARNINGS)
        target_compile_options(acestep-gguf-convert PRIVATE /W4 /permissive- /utf-8 /Zc:__cplusplus)
        target_compile_definitions(acestep-gguf-convert PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(acestep-gguf-quantize PRIVATE -Wall -Wextra -Wpedantic)
        target_compile_options(acestep-gguf-convert PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    if(WIN32)
        add_custom_command(TARGET acestep-gguf-quantize POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_RUNTIME_DLLS:acestep-gguf-quantize>
                "$<TARGET_FILE_DIR:acestep-gguf-quantize>"
            COMMAND_EXPAND_LISTS
            VERBATIM
        )
        add_custom_command(TARGET acestep-gguf-convert POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_RUNTIME_DLLS:acestep-gguf-convert>
                "$<TARGET_FILE_DIR:acestep-gguf-convert>"
            COMMAND_EXPAND_LISTS
            VERBATIM
        )
    endif()
endif()

if(MSVC)
    target_compile_options(acestep-core PRIVATE /W4 /permissive- /utf-8 /Zc:__cplusplus /wd4100 /wd4505)
    target_compile_definitions(acestep-core PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(acestep-core PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(ACESTEP_BUILD_E2E_TESTS)
    if(NOT ACESTEP_BUILD_TESTS)
        message(FATAL_ERROR "ACESTEP_BUILD_E2E_TESTS requires ACESTEP_BUILD_TESTS=ON")
    endif()
    if(NOT ACESTEP_BUILD_EXAMPLES)
        message(FATAL_ERROR "ACESTEP_BUILD_E2E_TESTS requires ACESTEP_BUILD_EXAMPLES=ON")
    endif()
    if(NOT ACESTEP_E2E_REFERENCE_AUDIO OR NOT EXISTS "${ACESTEP_E2E_REFERENCE_AUDIO}")
        message(FATAL_ERROR "ACESTEP_BUILD_E2E_TESTS requires ACESTEP_E2E_REFERENCE_AUDIO=<existing WAV path>")
    endif()
endif()

if(ACESTEP_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

if(ACESTEP_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(ACESTEP_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

if(ACESTEP_ENABLE_INSTALL)
    include(CMakePackageConfigHelpers)
    include(GNUInstallDirs)

    install(TARGETS acestep-core acestep-converter
        EXPORT acestepTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    )
    if(TARGET zlibstatic)
        install(TARGETS zlibstatic
            EXPORT acestepTargets
            ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        )
        install(FILES
            "${zlib_SOURCE_DIR}/zlib.h"
            "${zlib_BINARY_DIR}/zconf.h"
            DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        )
        if(EXISTS "${zlib_SOURCE_DIR}/LICENSE")
            install(FILES "${zlib_SOURCE_DIR}/LICENSE"
                DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/acestep"
                RENAME zlib-LICENSE
            )
        endif()
    endif()
    if(ACESTEP_BUILD_MODEL_TOOLS)
        install(TARGETS
            acestep-gguf-quantize
            acestep-gguf-convert
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        )
    endif()
    foreach(ACESTEP_GGML_RUNTIME_TARGET yyjson ggml ggml-base ggml-cpu ggml-cuda ggml-vulkan)
        if(TARGET ${ACESTEP_GGML_RUNTIME_TARGET})
            get_target_property(ACESTEP_GGML_RUNTIME_TYPE ${ACESTEP_GGML_RUNTIME_TARGET} TYPE)
            if(ACESTEP_GGML_RUNTIME_TYPE STREQUAL "SHARED_LIBRARY" OR
               ACESTEP_GGML_RUNTIME_TYPE STREQUAL "MODULE_LIBRARY")
                install(FILES $<TARGET_FILE:${ACESTEP_GGML_RUNTIME_TARGET}>
                    DESTINATION ${CMAKE_INSTALL_BINDIR}
                )
            endif()
        endif()
    endforeach()
    install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    install(FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/README.md"
        "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE"
        "${CMAKE_CURRENT_SOURCE_DIR}/THIRD_PARTY_NOTICES.md"
        DESTINATION .
    )
    if(EXISTS "${ggml_SOURCE_DIR}/LICENSE")
        install(FILES "${ggml_SOURCE_DIR}/LICENSE"
            DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/acestep"
            RENAME ggml-LICENSE
        )
    endif()
    if(EXISTS "${yyjson_SOURCE_DIR}/LICENSE")
        install(FILES "${yyjson_SOURCE_DIR}/LICENSE"
            DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/acestep"
            RENAME yyjson-LICENSE
        )
    endif()
    install(EXPORT acestepTargets
        FILE acestepTargets.cmake
        NAMESPACE acestep::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/acestep
    )
    configure_package_config_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/acestepConfig.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/acestepConfig.cmake"
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/acestep
    )
    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/acestepConfigVersion.cmake"
        COMPATIBILITY SameMajorVersion
    )
    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/acestepConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/acestepConfigVersion.cmake"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/acestep
    )

    if(ACESTEP_USE_CUDA)
        set(ACESTEP_CUDA_ROOT "")
        if(DEFINED ENV{CUDA_PATH})
            set(ACESTEP_CUDA_ROOT "$ENV{CUDA_PATH}")
        elseif(DEFINED ENV{CUDA_PATH_V13_3})
            set(ACESTEP_CUDA_ROOT "$ENV{CUDA_PATH_V13_3}")
        endif()
        if(ACESTEP_CUDA_ROOT)
            file(TO_CMAKE_PATH "${ACESTEP_CUDA_ROOT}" ACESTEP_CUDA_ROOT_CMAKE)
            file(GLOB ACESTEP_CUDA_RUNTIME_DLLS
                "${ACESTEP_CUDA_ROOT_CMAKE}/bin/x64/cublas*.dll"
                "${ACESTEP_CUDA_ROOT_CMAKE}/bin/x64/cudart*.dll"
                "${ACESTEP_CUDA_ROOT_CMAKE}/bin/x64/nvJitLink*.dll"
                "${ACESTEP_CUDA_ROOT_CMAKE}/bin/x64/nvrtc*.dll"
            )
            install(FILES ${ACESTEP_CUDA_RUNTIME_DLLS} DESTINATION ${CMAKE_INSTALL_BINDIR})
        endif()
    endif()
endif()

set(CPACK_PACKAGE_NAME "acestep-1.5-gguf")
set(CPACK_PACKAGE_VENDOR "ACE-Step GGUF contributors")
set(CPACK_PACKAGE_VERSION ${PROJECT_VERSION})
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "Standalone C++ ACE-Step 1.5 GGUF inference core")
set(CPACK_RESOURCE_FILE_README "${CMAKE_CURRENT_SOURCE_DIR}/README.md")
set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")
set(CPACK_GENERATOR "ZIP")
set(CPACK_PACKAGE_DIRECTORY "${PROJECT_SOURCE_DIR}/.dist/packages")
include(CPack)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    message(STATUS "ACE-Step 1.5 GGUF ${PROJECT_VERSION}")
    message(STATUS "C++ standard: ${CMAKE_CXX_STANDARD}")
    message(STATUS "Shared library: ${ACESTEP_BUILD_SHARED}")
    message(STATUS "Model tools: ${ACESTEP_BUILD_MODEL_TOOLS}")
    message(STATUS "CUDA: ${ACESTEP_USE_CUDA}")
    message(STATUS "Vulkan: ${ACESTEP_USE_VULKAN}")
    message(STATUS "Tests: ${ACESTEP_BUILD_TESTS}")
endif()
