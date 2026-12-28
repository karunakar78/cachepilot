cmake_minimum_required(VERSION 3.15...3.30)
project(cachepilot_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_core src/module.cpp)
target_include_directories(_core PRIVATE src)
target_compile_options(_core PRIVATE
  $<$<CXX_COMPILER_ID:MSVC>:/W4 /fp:precise>
  $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra -O3>)
# The native code must round exactly like the pure-Python implementation, so decisions match:
# no fused multiply-add (the default on arm64 clang) and no fast-math.
if(NOT MSVC)
  target_compile_options(_core PRIVATE -ffp-contract=off -fno-fast-math)
endif()

install(TARGETS _core LIBRARY DESTINATION cachepilot_native)
