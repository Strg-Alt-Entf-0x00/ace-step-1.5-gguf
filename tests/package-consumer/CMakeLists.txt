cmake_minimum_required(VERSION 3.21)
project(acestep_package_consumer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
enable_testing()

find_package(acestep 1.0 CONFIG REQUIRED)

add_executable(acestep_package_consumer main.cpp)
target_link_libraries(acestep_package_consumer PRIVATE acestep::core acestep::converter)
if(WIN32)
    foreach(_runtime_prefix IN LISTS CMAKE_PREFIX_PATH)
        set(_runtime_directory "${_runtime_prefix}/bin")
        if(EXISTS "${_runtime_directory}")
            add_custom_command(TARGET acestep_package_consumer POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_directory
                    "${_runtime_directory}"
                    "$<TARGET_FILE_DIR:acestep_package_consumer>"
                VERBATIM
            )
            break()
        endif()
    endforeach()
endif()
add_test(NAME acestep_installed_package_consumer COMMAND acestep_package_consumer)
