cmake_minimum_required(VERSION 3.16)
project(g1_udp_bridge VERSION 0.2.0 LANGUAGES C CXX)

# Standalone DDS <-> UDP bridge for the 23-DoF G1 policy (see deploy/config/g1_bridge.yaml).
# Third-party sources are NOT vendored; place (or symlink) them under deploy/bridge_g1/third_party/:
#   unitree_sdk2  https://github.com/unitreerobotics/unitree_sdk2  (tested 1a16684)
#   yaml-cpp      https://github.com/jbeder/yaml-cpp               (tested 2decf96)
#   zlib          https://github.com/madler/zlib                   (tested e3dc0a8)
# or point THIRD_PARTY_DIR at another directory containing all three.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(THIRD_PARTY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party"
    CACHE PATH "Directory containing unitree_sdk2/, yaml-cpp/ and zlib/")
get_filename_component(THIRD_PARTY_DIR "${THIRD_PARTY_DIR}" ABSOLUTE)
foreach(dep unitree_sdk2 yaml-cpp zlib)
  if(NOT EXISTS "${THIRD_PARTY_DIR}/${dep}/CMakeLists.txt")
    message(FATAL_ERROR "Missing ${THIRD_PARTY_DIR}/${dep}; pass -DTHIRD_PARTY_DIR=<dir> (or env THIRD_PARTY_DIR to build.sh)")
  endif()
endforeach()
message(STATUS "g1_udp_bridge: THIRD_PARTY_DIR=${THIRD_PARTY_DIR}")

set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
add_subdirectory("${THIRD_PARTY_DIR}/unitree_sdk2" unitree_sdk2)

set(ZLIB_BUILD_SHARED OFF CACHE BOOL "" FORCE)
set(ZLIB_BUILD_STATIC ON CACHE BOOL "" FORCE)
set(ZLIB_BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(ZLIB_INSTALL OFF CACHE BOOL "" FORCE)
add_subdirectory("${THIRD_PARTY_DIR}/zlib" zlib EXCLUDE_FROM_ALL)

set(YAML_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(YAML_CPP_BUILD_CONTRIB OFF CACHE BOOL "" FORCE)
set(YAML_CPP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(YAML_CPP_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(YAML_CPP_INSTALL OFF CACHE BOOL "" FORCE)
add_subdirectory("${THIRD_PARTY_DIR}/yaml-cpp" yaml-cpp EXCLUDE_FROM_ALL)

find_package(Threads REQUIRED)
add_executable(g1_udp_bridge src/g1_udp_bridge.cpp)
set_target_properties(g1_udp_bridge PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
target_compile_options(g1_udp_bridge PRIVATE -Wall -Wextra -O3)
target_link_libraries(g1_udp_bridge PRIVATE unitree_sdk2 yaml-cpp::yaml-cpp ZLIB::ZLIBSTATIC Threads::Threads)
