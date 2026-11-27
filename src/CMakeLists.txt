# stencils, the original Game of Life experiment runner. The sources next to this file belong to stencil_bench
# and are built by the top-level CMakeLists.txt.
include(FetchContent)
enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)

FetchContent_Declare(
    cxxopts
    GIT_REPOSITORY https://github.com/jarro2783/cxxopts.git
    GIT_SHALLOW TRUE
    GIT_PROGRESS ON
    GIT_TAG 3bf2684
)
FetchContent_MakeAvailable(cxxopts)

file(GLOB_RECURSE LEGACY_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/algorithms/*.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/algorithms/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/debug_utils/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/*.cpp"
)

set_source_files_properties(algorithms/an5d/generated-edited/gol_32_an5d_host.cu PROPERTIES COMPILE_FLAGS "-w")
set_source_files_properties(algorithms/an5d/generated-edited/gol_32_an5d_kernel.cu PROPERTIES COMPILE_FLAGS "-w")
set_source_files_properties(algorithms/an5d/generated-edited/gol_64_an5d_host.cu PROPERTIES COMPILE_FLAGS "-w")
set_source_files_properties(algorithms/an5d/generated-edited/gol_64_an5d_kernel.cu PROPERTIES COMPILE_FLAGS "-w")

add_executable(stencils main.cpp ${LEGACY_SOURCES})
set_target_properties(stencils PROPERTIES
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    CUDA_STANDARD 20
)
target_compile_options(stencils PRIVATE
    -Wall -Wextra
    "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-arch=native;--use_fast_math>"
)
target_link_libraries(stencils PRIVATE CUDA::cudart cxxopts)
