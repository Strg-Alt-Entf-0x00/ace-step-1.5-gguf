add_executable(acestep_engine_task_test engine_task_test.cpp)
target_link_libraries(acestep_engine_task_test PRIVATE acestep::core)
target_compile_features(acestep_engine_task_test PRIVATE cxx_std_23)

if(MSVC)
    target_compile_definitions(acestep_engine_task_test PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX)
endif()
