cmake_minimum_required(VERSION 3.21)
project(acestep_package_consumer LANGUAGES CXX)

find_package(acestep 1.0 CONFIG REQUIRED)

add_executable(acestep_package_consumer main.cpp)
target_link_libraries(acestep_package_consumer PRIVATE acestep::core)
