cmake_minimum_required(VERSION 3.18)
project(AnchorReview LANGUAGES CXX)

find_path(NLOHMANN_INCLUDE_DIR nlohmann/json.hpp REQUIRED)
add_executable(anchor-review main.cpp)
target_compile_features(anchor-review PRIVATE cxx_std_17)
target_include_directories(anchor-review SYSTEM PRIVATE "${NLOHMANN_INCLUDE_DIR}")
set_target_properties(anchor-review PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/$<CONFIG>")
