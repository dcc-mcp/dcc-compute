if(TARGET DccCompute::runtime)
  return()
endif()

get_filename_component(_compute_root "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
add_library(DccCompute::runtime SHARED IMPORTED)
set_target_properties(DccCompute::runtime PROPERTIES
  IMPORTED_LOCATION "${_compute_root}/lib/${CMAKE_SHARED_LIBRARY_PREFIX}dcc_compute_cli${CMAKE_SHARED_LIBRARY_SUFFIX}"
  INTERFACE_INCLUDE_DIRECTORIES "${_compute_root}/include")
if(WIN32)
  set_target_properties(DccCompute::runtime PROPERTIES
    IMPORTED_LOCATION "${_compute_root}/lib/dcc_compute_cli.dll"
    IMPORTED_IMPLIB "${_compute_root}/lib/dcc_compute_cli.dll.lib")
endif()

add_library(DccCompute::cpp INTERFACE IMPORTED)
set_target_properties(DccCompute::cpp PROPERTIES
  INTERFACE_LINK_LIBRARIES DccCompute::runtime
  INTERFACE_COMPILE_FEATURES cxx_std_17)
unset(_compute_root)
