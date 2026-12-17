add_executable(acestep_core_smoke test_engine.cpp)
target_link_libraries(acestep_core_smoke PRIVATE acestep::core)
add_test(NAME acestep_core_smoke COMMAND acestep_core_smoke)

add_executable(acestep_request_roundtrip test_request.cpp)
target_link_libraries(acestep_request_roundtrip PRIVATE acestep::core)
target_include_directories(acestep_request_roundtrip PRIVATE ${CMAKE_SOURCE_DIR}/src/acestep)
add_test(NAME acestep_request_roundtrip COMMAND acestep_request_roundtrip)

add_executable(acestep_model_inventory test_model_inventory.cpp)
target_link_libraries(acestep_model_inventory PRIVATE acestep::core)
add_test(NAME acestep_model_inventory COMMAND acestep_model_inventory)

add_executable(acestep_converter_api_test test_converter_api.cpp)
target_link_libraries(acestep_converter_api_test PRIVATE acestep::converter)
add_test(NAME acestep_converter_api_test COMMAND acestep_converter_api_test)

add_executable(acestep_dit_matrix test_dit_matrix.cpp)
target_link_libraries(acestep_dit_matrix PRIVATE acestep::core)
target_include_directories(acestep_dit_matrix PRIVATE ${CMAKE_SOURCE_DIR}/src/acestep)
add_test(NAME acestep_dit_matrix COMMAND acestep_dit_matrix)

add_executable(acestep_solver_test test_solver.cpp)
target_include_directories(acestep_solver_test PRIVATE ${CMAKE_SOURCE_DIR}/src/acestep)
add_test(NAME acestep_solver_test COMMAND acestep_solver_test)

add_executable(acestep_philox_test test_philox.cpp)
target_include_directories(acestep_philox_test PRIVATE ${CMAKE_SOURCE_DIR}/src/acestep)
add_test(NAME acestep_philox_test COMMAND acestep_philox_test)

add_executable(acestep_cache_budget_test test_cache_budget.cpp)
target_include_directories(acestep_cache_budget_test PRIVATE ${CMAKE_SOURCE_DIR}/src/acestep)
add_test(NAME acestep_cache_budget_test COMMAND acestep_cache_budget_test)

add_executable(acestep_bpe_utf8_test test_bpe_utf8.cpp)
target_link_libraries(acestep_bpe_utf8_test PRIVATE acestep::core)
target_include_directories(acestep_bpe_utf8_test PRIVATE ${CMAKE_SOURCE_DIR}/src/acestep)
add_test(NAME acestep_bpe_utf8_test COMMAND acestep_bpe_utf8_test)
set_tests_properties(acestep_bpe_utf8_test PROPERTIES TIMEOUT 5)

set(ACESTEP_TEST_RUNTIME_DLLS)
foreach(ACESTEP_RUNTIME_TARGET ggml yyjson ggml-base ggml-cpu ggml-cuda ggml-vulkan)
	if(TARGET ${ACESTEP_RUNTIME_TARGET})
		list(APPEND ACESTEP_TEST_RUNTIME_DLLS "$<TARGET_FILE:${ACESTEP_RUNTIME_TARGET}>")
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
		list(APPEND ACESTEP_TEST_RUNTIME_DLLS ${ACESTEP_CUDA_RUNTIME_DLLS})
	endif()
endif()

if(ACESTEP_USE_VULKAN AND DEFINED ENV{VULKAN_SDK})
	file(TO_CMAKE_PATH "$ENV{VULKAN_SDK}" ACESTEP_VULKAN_ROOT_CMAKE)
	file(GLOB ACESTEP_VULKAN_RUNTIME_DLLS "${ACESTEP_VULKAN_ROOT_CMAKE}/Bin/vulkan-1.dll")
	list(APPEND ACESTEP_TEST_RUNTIME_DLLS ${ACESTEP_VULKAN_RUNTIME_DLLS})
endif()

foreach(ACESTEP_TEST_TARGET
	acestep_core_smoke
	acestep_request_roundtrip
	acestep_model_inventory
	acestep_converter_api_test
	acestep_dit_matrix
	acestep_solver_test
	acestep_philox_test
	acestep_cache_budget_test
	acestep_bpe_utf8_test
)
	add_custom_command(TARGET ${ACESTEP_TEST_TARGET} POST_BUILD
		COMMAND ${CMAKE_COMMAND} -E copy_if_different
			${ACESTEP_TEST_RUNTIME_DLLS}
			$<TARGET_FILE_DIR:${ACESTEP_TEST_TARGET}>
	)
endforeach()

set(ACESTEP_TEST_RUNTIME_PATH
	"${CMAKE_BINARY_DIR}/bin/Release;${CMAKE_BINARY_DIR}/_deps/yyjson-build/Release")
if(ACESTEP_USE_CUDA)
	set(ACESTEP_CUDA_ROOT "")
	if(DEFINED ENV{CUDA_PATH})
		set(ACESTEP_CUDA_ROOT "$ENV{CUDA_PATH}")
	elseif(DEFINED ENV{CUDA_PATH_V13_3})
		set(ACESTEP_CUDA_ROOT "$ENV{CUDA_PATH_V13_3}")
	endif()
	if(ACESTEP_CUDA_ROOT)
		list(APPEND ACESTEP_TEST_RUNTIME_PATH "${ACESTEP_CUDA_ROOT}/bin/x64")
	endif()
endif()
string(JOIN ";" ACESTEP_TEST_RUNTIME_PATH_STRING ${ACESTEP_TEST_RUNTIME_PATH})

set_tests_properties(acestep_core_smoke PROPERTIES
	ENVIRONMENT "PATH=${ACESTEP_TEST_RUNTIME_PATH_STRING};$ENV{PATH}"
)
set_tests_properties(acestep_request_roundtrip PROPERTIES
	ENVIRONMENT "PATH=${ACESTEP_TEST_RUNTIME_PATH_STRING};$ENV{PATH}"
)
set_tests_properties(acestep_model_inventory PROPERTIES
	ENVIRONMENT "PATH=${ACESTEP_TEST_RUNTIME_PATH_STRING};$ENV{PATH}"
)
set_tests_properties(acestep_converter_api_test PROPERTIES
	ENVIRONMENT "PATH=${ACESTEP_TEST_RUNTIME_PATH_STRING};$ENV{PATH}"
)
set_tests_properties(acestep_dit_matrix PROPERTIES
	ENVIRONMENT "PATH=${ACESTEP_TEST_RUNTIME_PATH_STRING};$ENV{PATH}"
)
set_tests_properties(acestep_solver_test PROPERTIES
	ENVIRONMENT "PATH=${ACESTEP_TEST_RUNTIME_PATH_STRING};$ENV{PATH}"
)
set_tests_properties(acestep_philox_test PROPERTIES
	ENVIRONMENT "PATH=${ACESTEP_TEST_RUNTIME_PATH_STRING};$ENV{PATH}"
)
set_tests_properties(acestep_cache_budget_test PROPERTIES
	ENVIRONMENT "PATH=${ACESTEP_TEST_RUNTIME_PATH_STRING};$ENV{PATH}"
)
set_tests_properties(acestep_bpe_utf8_test PROPERTIES
	ENVIRONMENT "PATH=${ACESTEP_TEST_RUNTIME_PATH_STRING};$ENV{PATH}"
)
