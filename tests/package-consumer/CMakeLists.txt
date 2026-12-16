cmake_minimum_required(VERSION 3.21)
project(acestep_package_consumer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
enable_testing()

find_package(acestep 1.0 CONFIG REQUIRED)

add_executable(acestep_package_consumer main.cpp)
target_link_libraries(acestep_package_consumer PRIVATE acestep::core acestep::converter)
add_test(NAME acestep_installed_package_consumer COMMAND acestep_package_consumer)
