# Turns the programs of the program directory into headers. Defines
#   STENCIL_PROGRAM_DIR    the program directory (a cache variable)
#   STENCIL_DATASET_DIR    the specifications of the solver's datasets
#   STENCIL_GENERATED_DIR  the include directory with the generated headers and their list, stencil_programs.hpp
#   STENCIL_PROGRAM_IDS    the identifiers of the programs
#   stencil_generated      the target that generates the headers

# The solver project provides sat_synth_codegen, the host generator that verifies the programs and emits the
# kernels, and the specifications of the datasets. FETCHCONTENT_SOURCE_DIR_SAT_NETWORK selects a checkout of it in
# place of the commit below. Three-input lookup tables (LUT3) need 7cdc40b or later, and their spelling as
# expressions 7ff6d6a. The solver's own tests stay out of this build.
include(FetchContent)
FetchContent_Declare(
  sat_network
  GIT_REPOSITORY https://github.com/jiriklepl/SAT-network.git
  GIT_TAG        7ff6d6a5cffa1d8d717fbe1ebe423975280e357e
  EXCLUDE_FROM_ALL
)
set(BUILD_TESTING OFF)
FetchContent_MakeAvailable(sat_network)
unset(BUILD_TESTING)
set(STENCIL_DATASET_DIR "${sat_network_SOURCE_DIR}/cpp/datasets")
set(STENCIL_PROGRAM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/programs"
    CACHE PATH "Directory containing automaton program groups")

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
      COMMAND "${CMAKE_COMMAND}" -E env "SAT_SYNTH_DATASETS_DIR=${STENCIL_DATASET_DIR}"
              $<TARGET_FILE:sat_synth_codegen> --dataset "${dataset}" --states "${states}"
              --program "${program}" --name "${program_id}" --output "${header}"
      DEPENDS "${program}" "${group_file}" sat_synth_codegen "${STENCIL_DATASET_DIR}/${dataset}.json"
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
