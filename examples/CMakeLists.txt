add_executable(acestep_generate_example ace_generate.cpp)
target_link_libraries(acestep_generate_example PRIVATE acestep::core)

set(ACESTEP_EXAMPLE_RUNTIME_DLLS)
foreach(ACESTEP_RUNTIME_TARGET ggml yyjson ggml-base ggml-cpu ggml-cuda ggml-vulkan)
    if(TARGET ${ACESTEP_RUNTIME_TARGET})
        list(APPEND ACESTEP_EXAMPLE_RUNTIME_DLLS "$<TARGET_FILE:${ACESTEP_RUNTIME_TARGET}>")
    endif()
endforeach()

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
        list(APPEND ACESTEP_EXAMPLE_RUNTIME_DLLS ${ACESTEP_CUDA_RUNTIME_DLLS})
    endif()
endif()

add_custom_command(TARGET acestep_generate_example POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${ACESTEP_EXAMPLE_RUNTIME_DLLS}
        $<TARGET_FILE_DIR:acestep_generate_example>
)

if(MSVC)
    set_target_properties(acestep_generate_example PROPERTIES
        VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
endif()
