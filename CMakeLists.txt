cmake_minimum_required(VERSION 3.28)
project(stencil_bench LANGUAGES CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CheckCXXCompilerFlag)
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  set(STENCIL_CUDA_DEFAULT ON)
else()
  set(STENCIL_CUDA_DEFAULT OFF)
endif()
option(STENCIL_ENABLE_CUDA "Build CUDA implementations" ${STENCIL_CUDA_DEFAULT})
option(STENCIL_NATIVE "Tune the CPU implementations for the build machine" ON)
if(STENCIL_ENABLE_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

# The programs of programs/ as generated headers.
include(cmake/StencilPrograms.cmake)

add_library(stencil_options INTERFACE)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(stencil_options INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra>)
endif()
check_cxx_compiler_flag(-march=native STENCIL_HAS_MARCH_NATIVE)
if(STENCIL_NATIVE AND STENCIL_HAS_MARCH_NATIVE)
  target_compile_options(stencil_options INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-march=native>)
endif()

# The rules and the CPU implementations, the benchmark, and the GPU implementations.
add_library(stencil_core src/automata.cpp src/cpu.cpp)
target_include_directories(stencil_core PUBLIC include "${STENCIL_GENERATED_DIR}")
target_link_libraries(stencil_core PUBLIC stencil_options)
add_dependencies(stencil_core stencil_generated)

add_executable(stencil_bench src/benchmark.cpp)
target_link_libraries(stencil_bench PRIVATE stencil_core)
if(STENCIL_ENABLE_CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_library(stencil_cuda src/cuda/implementations.cu src/cuda/naive.cu src/cuda/packed.cu src/cuda/warp.cu
              src/cuda/temporal.cu src/cuda/tile.cu src/cuda/fujita.cu)
  target_compile_definitions(stencil_cuda PUBLIC STENCIL_HAS_CUDA)
  target_link_libraries(stencil_cuda PUBLIC stencil_core CUDA::cudart)
  target_link_libraries(stencil_bench PRIVATE stencil_cuda)
endif()

include(CTest)
if(BUILD_TESTING)
  add_subdirectory(tests)
endif()
