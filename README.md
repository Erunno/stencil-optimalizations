# Cellular Automaton Benchmarks

This project compares scalar, bit-packed, and CUDA implementations of Life/GoL, Maze, Brian, Fire, Wire, Excitable, and Cyclic cellular automata. Saved `sat_synth_cpp` programs are verified and compiled into selectable implementations; the simulator build does not run the solver.

## Build

Build the host generator in the parent solver project first:

```sh
cmake --preset release
cmake --build --preset release --target sat_synth_codegen -j2
```

From the parent directory, configure and build the simulator:

```sh
cmake -S stencil-optimalizations -B stencil-optimalizations/build -DCMAKE_BUILD_TYPE=Release
cmake --build stencil-optimalizations/build -j2
ctest --test-dir stencil-optimalizations/build --output-on-failure
```

CUDA is enabled automatically when a CUDA compiler is found. Set `-DSTENCIL_ENABLE_CUDA=OFF` for a host-only build or `-DSTENCIL_ENABLE_CUDA=ON` to require CUDA. CUDA builds need a toolkit supporting C++20 and a compatible host compiler. The LUT3 implementation requires compute capability 5.0 or later. Set `CMAKE_CUDA_ARCHITECTURES` for the target GPU when necessary.

The standalone project defaults to the sibling solver's `build/release/sat_synth_codegen` and `cpp/datasets` directories. Override `SAT_SYNTH_CODEGEN`, `SAT_SYNTH_DATASET_DIR`, or `STENCIL_PROGRAM_DIR` in CMake when those paths differ. GPU tests are skipped when the CUDA build has no available device.

## Benchmark

List compiled implementations:

```sh
./stencil-optimalizations/build/stencil_bench --list
```

Compare several generated Life programs on the CPU:

```sh
./stencil-optimalizations/build/stencil_bench --rule life --width 257 --height 33 \
  --iterations 20 --warmup 1 --runs 3 --seed 23 --boundary wrap --validate \
  --impl cpu --impl cpu-packed32:gol/solver --impl cpu-packed64:gol/circuit \
  --impl cpu-packed32:life/circuit --csv results.csv
```

With a CUDA build, compare the simple kernel, the handwritten LUT3 warp-exchange kernel, and generated programs:

```sh
./stencil-optimalizations/build/stencil_bench --rule life --width 1024 --height 256 \
  --iterations 20 --warmup 1 --runs 3 --seed 23 --boundary wrap --validate \
  --impl cuda-naive --impl cuda-lut3-32 --impl cuda-packed32:gol/solver \
  --impl cuda-packed32:gol/circuit --csv results.csv
```

For example, Fire's raw and compressed circuits can be compared with `--rule fire --impl cpu --impl cpu-packed32:fire/circuit --impl cpu-packed32:fire-compressed/circuit`. A non-default Cyclic state count can be selected with `--rule cyclic --states 5 --impl cpu --impl cpu-packed32:cyclic-five/circuit`.

`--impl` can be repeated. The baseline `cpu` and, when available, `cuda-naive` support every listed rule. Generated implementations have names `cpu-packed32:<group>/<program>`, `cpu-packed64:<group>/<program>`, `cuda-packed32:<group>/<program>`, and `cuda-packed64:<group>/<program>`. `cuda-lut3-32` and `cuda-lut3-64` implement Life. Generated compressed Life programs use the same warp-exchange layout as the LUT3 implementation; other generated rules use a packed CUDA kernel.

All implementations in a comparison must use the same automaton and state count. Grid dimensions can include partial packed words. `--boundary zero` treats outside cells as state 0; `--boundary wrap` wraps both axes. With no grid file, `--seed` initializes valid states deterministically. Alternatively, `--grid-file PATH` reads exactly `width * height` whitespace-separated integer states in row-major order. `--validate` compares every run against the independent CPU rule and exits nonzero at the first mismatch.

Each warmup and measurement starts from the same initial grid. CPU timings use a steady wall clock; GPU timings use CUDA events around the iteration kernels. Allocation, packing, transfers, unpacking, and validation are outside the timed interval. The summary reports mean and median elapsed time, median time per iteration, and speedup relative to the first implementation with the same timer type. CSV output contains each measurement and its rule, grid, boundary, seed, implementation, compiler, and device metadata.

## Add Programs

Each subdirectory of `programs/` contains a `rule.json` identifying one built-in dataset and its state count, plus any number of program-format `.txt` files. For example:

```json
{"dataset": "cyclic-compressed", "states": 5}
```

Every file becomes an implementation named after its group and file stem. Group and file names may contain letters, digits, underscores, and hyphens. For example, another GoL solver result can be generated directly into the existing group:

```sh
./build/release/sat_synth_cpp --dataset gol --cegis --seed 7 > stencil-optimalizations/programs/gol/seed7.txt
cmake --build stencil-optimalizations/build -j2
```

Adding or removing files triggers CMake discovery automatically. The generator rejects malformed programs, incorrect dataset matches, invalid state counts, and incomplete or unverified circuits. It verifies small complete datasets exhaustively and uses the solver's symbolic verifier for larger quantified datasets. Different instruction counts are allowed.

Raw and compressed dataset names follow the solver's built-in specifications. For Excitable and Cyclic, the group state count must match the configuration used to synthesize the program. Arbitrary custom dataset mappings, the partial `gol1`/`gol2` subcircuits, Fluid, Traffic, and Critters are not currently supported.

The generated functions preserve the solver's AND/XOR/OR structure on whole bit planes. The compiler may fuse operations into LUT3 instructions, but the generator does not promise a particular instruction sequence. The handwritten LUT3 variant is kept separately for comparison.
