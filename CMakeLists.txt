cmake_minimum_required(VERSION 3.21)
project(stencil_bench LANGUAGES CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(STENCIL_BUILD_BENCH "Build stencil_bench with the kernels generated from solver programs" ON)
option(STENCIL_BUILD_LEGACY "Build stencils, the original Game of Life experiment runner (requires CUDA)" OFF)

if(STENCIL_BUILD_LEGACY)
  add_subdirectory(src)
endif()
if(NOT STENCIL_BUILD_BENCH)
  return()
endif()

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

# The solver project is either the parent directory (this repository is its submodule) or a sibling checkout.
set(STENCIL_SOLVER_HINTS "${CMAKE_CURRENT_SOURCE_DIR}/.." "${CMAKE_CURRENT_SOURCE_DIR}/../SAT-network")
find_program(SAT_SYNTH_CODEGEN sat_synth_codegen HINTS ${STENCIL_SOLVER_HINTS} PATH_SUFFIXES build/release
             DOC "Path to the host sat_synth_codegen executable")
find_path(SAT_SYNTH_DATASET_DIR gol.json HINTS ${STENCIL_SOLVER_HINTS} PATH_SUFFIXES cpp/datasets
          NO_DEFAULT_PATH DOC "Path to the solver dataset specifications")
set(STENCIL_PROGRAM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/programs"
    CACHE PATH "Directory containing automaton program groups")
if(NOT SAT_SYNTH_CODEGEN OR NOT SAT_SYNTH_DATASET_DIR)
  message(FATAL_ERROR "Build sat_synth_codegen in the solver project first, or set SAT_SYNTH_CODEGEN to the "
                      "executable and SAT_SYNTH_DATASET_DIR to the solver's cpp/datasets directory")
endif()

# Every <group>/<program>.txt becomes a generated header with one program, and an entry of STENCIL_PROGRAMS.
set(STENCIL_GENERATED_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(GLOB STENCIL_GROUPS CONFIGURE_DEPENDS "${STENCIL_PROGRAM_DIR}/*/rule.json")
set(STENCIL_GENERATED_HEADERS)
set(STENCIL_PROGRAM_IDS)
set(STENCIL_PROGRAM_INCLUDES)
set(STENCIL_PROGRAM_ENTRIES)
foreach(group_file IN LISTS STENCIL_GROUPS)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${group_file}")
  file(READ "${group_file}" group_json)
  string(JSON dataset GET "${group_json}" dataset)
  string(JSON states GET "${group_json}" states)
  if(NOT dataset MATCHES "^(gol|life|maze|brian|fire|wire|excitable|cyclic)(-compressed)?$" OR
     dataset STREQUAL "gol-compressed" OR NOT states MATCHES "^[0-9]+$")
    message(FATAL_ERROR "Invalid dataset or state count in ${group_file}")
  endif()
  get_filename_component(group_dir "${group_file}" DIRECTORY)
  get_filename_component(group_name "${group_dir}" NAME)
  file(GLOB programs CONFIGURE_DEPENDS "${group_dir}/*.txt")
  foreach(program IN LISTS programs)
    get_filename_component(program_name "${program}" NAME_WLE)
    if(NOT group_name MATCHES "^[A-Za-z0-9_-]+$" OR NOT program_name MATCHES "^[A-Za-z0-9_-]+$")
      message(FATAL_ERROR "Program group and file names must contain only letters, digits, _ or -: ${program}")
    endif()
    if(group_name STREQUAL "handwritten")
      message(FATAL_ERROR "The program group name handwritten is reserved: ${group_dir}")
    endif()
    string(MAKE_C_IDENTIFIER "${group_name}_${program_name}" program_id)
    if(program_id IN_LIST STENCIL_PROGRAM_IDS)
      message(FATAL_ERROR "Duplicate generated identifier: ${program_id}")
    endif()
    list(APPEND STENCIL_PROGRAM_IDS "${program_id}")
    set(header "${STENCIL_GENERATED_DIR}/${program_id}.hpp")
    add_custom_command(
      OUTPUT "${header}"
      COMMAND "${CMAKE_COMMAND}" -E env "SAT_SYNTH_DATASETS_DIR=${SAT_SYNTH_DATASET_DIR}"
              "${SAT_SYNTH_CODEGEN}" --dataset "${dataset}" --states "${states}"
              --program "${program}" --name "${program_id}" --output "${header}"
      DEPENDS "${program}" "${group_file}" "${SAT_SYNTH_CODEGEN}" "${SAT_SYNTH_DATASET_DIR}/${dataset}.json"
      COMMENT "Verifying and generating ${group_name}/${program_name}"
      VERBATIM)
    list(APPEND STENCIL_GENERATED_HEADERS "${header}")
    string(APPEND STENCIL_PROGRAM_INCLUDES "#include \"${program_id}.hpp\"\n")
    string(APPEND STENCIL_PROGRAM_ENTRIES
           " \\\n    X(${program_id}, \"${group_name}/${program_name}\", \"${dataset}\", ${states})")
  endforeach()
endforeach()
# file(CONFIGURE) leaves an unchanged file alone, so that a reconfiguration does not rebuild every kernel.
file(CONFIGURE OUTPUT "${STENCIL_GENERATED_DIR}/stencil_programs.hpp" @ONLY CONTENT "#pragma once

@STENCIL_PROGRAM_INCLUDES@
// X(identifier, name, dataset, states)
#define STENCIL_PROGRAMS(X)@STENCIL_PROGRAM_ENTRIES@
")
add_custom_target(stencil_generated DEPENDS ${STENCIL_GENERATED_HEADERS})

add_library(stencil_options INTERFACE)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(stencil_options INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra>)
endif()
check_cxx_compiler_flag(-march=native STENCIL_HAS_MARCH_NATIVE)
if(STENCIL_NATIVE AND STENCIL_HAS_MARCH_NATIVE)
  target_compile_options(stencil_options INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-march=native>)
endif()

add_library(stencil_core src/automata.cpp src/cpu.cpp)
target_include_directories(stencil_core PUBLIC include "${STENCIL_GENERATED_DIR}")
target_link_libraries(stencil_core PUBLIC stencil_options)
add_dependencies(stencil_core stencil_generated)

add_executable(stencil_bench src/benchmark.cpp)
target_link_libraries(stencil_bench PRIVATE stencil_core)
if(STENCIL_ENABLE_CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_library(stencil_cuda src/cuda.cu)
  target_compile_definitions(stencil_cuda PUBLIC STENCIL_HAS_CUDA)
  target_link_libraries(stencil_cuda PUBLIC stencil_core CUDA::cudart)
  target_link_libraries(stencil_bench PRIVATE stencil_cuda)
endif()

include(CTest)
if(BUILD_TESTING)
  add_executable(stencil_host_tests tests/automata_tests.cpp)
  target_link_libraries(stencil_host_tests PRIVATE stencil_core)
  add_test(NAME stencil_host_tests COMMAND stencil_host_tests)

  add_executable(stencil_packed_tests tests/packed_tests.cpp)
  target_link_libraries(stencil_packed_tests PRIVATE stencil_core)
  add_test(NAME stencil_packed_tests COMMAND stencil_packed_tests)

  add_test(NAME stencil_benchmark_cpu COMMAND stencil_bench --rule maze --width 5 --height 3 --iterations 2
           --warmup 0 --runs 1 --impl cpu --validate)
  if("gol_solver" IN_LIST STENCIL_PROGRAM_IDS AND "gol_circuit" IN_LIST STENCIL_PROGRAM_IDS)
    add_test(NAME stencil_benchmark_life COMMAND stencil_bench --rule life --width 65 --height 3 --iterations 4
             --warmup 1 --runs 2 --boundary wrap --impl cpu --impl cpu-packed32:gol/solver
             --impl cpu-packed64:gol/circuit --validate --csv "${CMAKE_CURRENT_BINARY_DIR}/benchmark-test.csv")
    add_test(NAME stencil_benchmark_csv COMMAND "${CMAKE_COMMAND}"
             "-DCSV_FILE=${CMAKE_CURRENT_BINARY_DIR}/benchmark-test.csv"
             -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_csv.cmake")
    set_tests_properties(stencil_benchmark_csv PROPERTIES DEPENDS stencil_benchmark_life)
    add_test(NAME stencil_benchmark_grid_file COMMAND stencil_bench --rule life --width 5 --height 3 --iterations 2
             --warmup 0 --runs 1 --grid-file "${CMAKE_CURRENT_SOURCE_DIR}/tests/life-grid.txt"
             --impl cpu --impl cpu-packed32:gol/solver --validate)
    add_test(NAME stencil_benchmark_incompatible COMMAND stencil_bench --rule fire --impl cpu-packed32:gol/solver)
    set_tests_properties(stencil_benchmark_incompatible PROPERTIES WILL_FAIL TRUE)
    add_test(NAME stencil_codegen_rejects_wrong_rule
             COMMAND "${CMAKE_COMMAND}" -E env "SAT_SYNTH_DATASETS_DIR=${SAT_SYNTH_DATASET_DIR}"
                     "${SAT_SYNTH_CODEGEN}" --dataset maze-compressed --states 2
                     --program "${STENCIL_PROGRAM_DIR}/gol/solver.txt" --name wrong
                     --output "${CMAKE_CURRENT_BINARY_DIR}/wrong-rule.hpp")
    set_tests_properties(stencil_codegen_rejects_wrong_rule PROPERTIES WILL_FAIL TRUE)
  endif()

  if("fire_circuit" IN_LIST STENCIL_PROGRAM_IDS AND "fire_compressed_circuit" IN_LIST STENCIL_PROGRAM_IDS)
    add_test(NAME stencil_benchmark_fire COMMAND stencil_bench --rule fire --width 33 --height 4 --iterations 3
             --warmup 0 --runs 2 --impl cpu --impl cpu-packed64:fire/circuit
             --impl cpu-packed32:fire-compressed/circuit --validate)
  endif()
  if("cyclic_five_circuit" IN_LIST STENCIL_PROGRAM_IDS)
    add_test(NAME stencil_benchmark_cyclic COMMAND stencil_bench --rule cyclic --states 5 --width 33 --height 3
             --iterations 3 --warmup 0 --runs 2 --impl cpu --impl cpu-packed32:cyclic-five/circuit --validate)
  endif()

  if(STENCIL_ENABLE_CUDA)
    add_executable(stencil_cuda_tests tests/cuda_tests.cpp)
    target_link_libraries(stencil_cuda_tests PRIVATE stencil_cuda)
    add_test(NAME stencil_cuda_tests COMMAND stencil_cuda_tests)
    set_tests_properties(stencil_cuda_tests PROPERTIES SKIP_RETURN_CODE 77)
  endif()
endif()
