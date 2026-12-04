# The scalar rules against hand-checked cases, and the bit-plane kernels and layouts on the host against the scalar
# rules.
add_executable(stencil_automata_tests automata_tests.cpp)
target_link_libraries(stencil_automata_tests PRIVATE stencil_core)
add_test(NAME stencil_automata_tests COMMAND stencil_automata_tests)

add_executable(stencil_packed_tests packed_tests.cpp)
target_link_libraries(stencil_packed_tests PRIVATE stencil_core)
add_test(NAME stencil_packed_tests COMMAND stencil_packed_tests)

# Runs of stencil_bench, with the programs that they need.
add_test(NAME stencil_benchmark_cpu COMMAND stencil_bench --rule maze --width 5 --height 3 --iterations 2
         --warmup 0 --runs 1 --impl cpu --validate)
if("gol_solver" IN_LIST STENCIL_PROGRAM_IDS AND "gol_circuit" IN_LIST STENCIL_PROGRAM_IDS)
  add_test(NAME stencil_benchmark_life COMMAND stencil_bench --rule life --width 65 --height 3 --iterations 4
           --warmup 1 --runs 2 --boundary wrap --impl cpu --impl cpu-packed32:gol/solver
           --impl cpu-packed64:gol/circuit --validate --csv "${CMAKE_CURRENT_BINARY_DIR}/benchmark-test.csv")
  add_test(NAME stencil_benchmark_csv COMMAND "${CMAKE_COMMAND}"
           "-DCSV_FILE=${CMAKE_CURRENT_BINARY_DIR}/benchmark-test.csv"
           -P "${CMAKE_CURRENT_SOURCE_DIR}/check_csv.cmake")
  set_tests_properties(stencil_benchmark_csv PROPERTIES DEPENDS stencil_benchmark_life)
  add_test(NAME stencil_benchmark_grid_file COMMAND stencil_bench --rule life --width 5 --height 3 --iterations 2
           --warmup 0 --runs 1 --grid-file "${CMAKE_CURRENT_SOURCE_DIR}/life-grid.txt"
           --impl cpu --impl cpu-packed32:gol/solver --validate)
  add_test(NAME stencil_benchmark_incompatible COMMAND stencil_bench --rule fire --impl cpu-packed32:gol/solver)
  set_tests_properties(stencil_benchmark_incompatible PROPERTIES WILL_FAIL TRUE)
  add_test(NAME stencil_codegen_rejects_wrong_rule
           COMMAND "${CMAKE_COMMAND}" -E env "SAT_SYNTH_DATASETS_DIR=${STENCIL_DATASET_DIR}"
                   $<TARGET_FILE:sat_synth_codegen> --dataset maze-compressed --states 2
                   --program "${STENCIL_PROGRAM_DIR}/gol/solver.txt" --name wrong
                   --output "${CMAKE_CURRENT_BINARY_DIR}/wrong-rule.hpp")
  set_tests_properties(stencil_codegen_rejects_wrong_rule PROPERTIES WILL_FAIL TRUE)
endif()

# The generator reads every spelling of a program with lookup tables: gates next to tables, a complement, a table
# written as an expression, and a table with a constant in one of its slots.
add_test(NAME stencil_codegen_reads_lut3
         COMMAND "${CMAKE_COMMAND}" -E env "SAT_SYNTH_DATASETS_DIR=${STENCIL_DATASET_DIR}"
                 $<TARGET_FILE:sat_synth_codegen> --dataset gol --states 2
                 --program "${CMAKE_CURRENT_SOURCE_DIR}/life-lut3-mixed.txt" --name life_lut3_mixed
                 --output "${CMAKE_CURRENT_BINARY_DIR}/life-lut3-mixed.hpp")

if("fire_circuit" IN_LIST STENCIL_PROGRAM_IDS AND "fire_compressed_circuit" IN_LIST STENCIL_PROGRAM_IDS)
  add_test(NAME stencil_benchmark_fire COMMAND stencil_bench --rule fire --width 33 --height 4 --iterations 3
           --warmup 0 --runs 2 --impl cpu --impl cpu-packed64:fire/circuit
           --impl cpu-packed32:fire-compressed/circuit --validate)
endif()
if("cyclic_five_circuit" IN_LIST STENCIL_PROGRAM_IDS)
  add_test(NAME stencil_benchmark_cyclic COMMAND stencil_bench --rule cyclic --states 5 --width 33 --height 3
           --iterations 3 --warmup 0 --runs 2 --impl cpu --impl cpu-packed32:cyclic-five/circuit --validate)
endif()
# The rules that depend on the parity of the step, and Critters on that of the column and the row as well: an odd
# number of steps, rows of several words with a partial one, and both borders.
if("fluid_circuit" IN_LIST STENCIL_PROGRAM_IDS AND "fluid_solver_lut3_5" IN_LIST STENCIL_PROGRAM_IDS)
  add_test(NAME stencil_benchmark_fluid COMMAND stencil_bench --rule fluid --width 70 --height 6 --iterations 5
           --warmup 0 --runs 1 --boundary wrap --impl cpu --impl cpu-packed64:fluid/circuit
           --impl cpu-packed32:fluid/solver-lut3-5 --validate)
endif()
if("critters_solver_lut3_6" IN_LIST STENCIL_PROGRAM_IDS)
  foreach(boundary IN ITEMS zero wrap)
    add_test(NAME stencil_benchmark_critters_${boundary} COMMAND stencil_bench --rule critters --width 70
             --height 6 --iterations 5 --warmup 0 --runs 1 --boundary ${boundary} --impl cpu
             --impl cpu-packed32:critters/solver-lut3-6 --impl cpu-packed64:critters/solver-lut3-6 --validate)
  endforeach()
endif()
if("traffic_solver_lut3_6" IN_LIST STENCIL_PROGRAM_IDS)
  add_test(NAME stencil_benchmark_traffic COMMAND stencil_bench --rule traffic --width 70 --height 6 --iterations 5
           --warmup 0 --runs 1 --boundary wrap --impl cpu --impl cpu-packed32:traffic/solver-lut3-6
           --impl cpu-packed64:traffic/solver-lut3-6 --validate)
endif()

# Every GPU implementation against the rules. Skipped without a device.
if(STENCIL_ENABLE_CUDA)
  add_executable(stencil_cuda_tests cuda_tests.cpp)
  target_link_libraries(stencil_cuda_tests PRIVATE stencil_cuda)
  add_test(NAME stencil_cuda_tests COMMAND stencil_cuda_tests)
  set_tests_properties(stencil_cuda_tests PROPERTIES SKIP_RETURN_CODE 77)
endif()
