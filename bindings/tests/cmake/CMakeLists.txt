cmake_minimum_required(VERSION 3.18)
project(BundleConsumer LANGUAGES C CXX)
find_package(DccCompute CONFIG REQUIRED)

add_executable(example_c consumer.c)
target_compile_features(example_c PRIVATE c_std_11)
target_link_libraries(example_c PRIVATE DccCompute::runtime)

add_executable(example_cpp ../consumer.cpp)
target_link_libraries(example_cpp PRIVATE DccCompute::cpp)

foreach(app IN ITEMS example_c example_cpp)
  set_target_properties(${app} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/$<CONFIG>/${app}")
  if(WIN32)
    add_custom_command(TARGET ${app} POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:DccCompute::runtime>" "$<TARGET_FILE_DIR:${app}>")
  endif()
endforeach()
