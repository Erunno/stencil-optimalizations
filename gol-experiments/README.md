# Game of Life experiments

`stencils` is the experiment runner that this repository started with: a collection of Game of Life implementations for CPUs and GPUs (bit-packed rows, columns and tiles, tiles that skip unchanged areas, warp exchange, temporal blocking, AN5D, and kernels of related work) with a common harness that loads a grid, runs one of them, validates it against another one and reports the time and the speedup.

It is a project of its own. Nothing here is used by `stencil_bench` in the root of the repository, and all its scripts expect to be run from this directory or from the one that they are in.

## Build and run

The build requires CUDA and fetches `cxxopts`:

```sh
./compile.sh    # configures into build/ if there is no configuration yet, and builds build/src/stencils
./run.sh        # builds, and runs gol-run-with-defaults.sh
```

`configure.sh` and `configure_debug.sh` replace `build/` with a fresh release or debug configuration. `gol-run-with-defaults.sh` holds the options of a run (the algorithm, the grid, the initial pattern, the algorithm to compare with, ...) with their alternatives in comments, which makes it the documentation of the options as well.

## Layout

| Path | Contents |
| --- | --- |
| `src/main.cpp` | The entry point. |
| `src/infrastructure/` | The harness: options, the registry of algorithms, grids, data loaders with the patterns of the Life lexicon, timing and validation. |
| `src/algorithms/` | The implementations, a directory each. `_shared/` holds the bitwise operations and the CUDA helpers that they share, `an5d/` the kernels that AN5D generated, and `rel-work/` the kernels of related work. |
| `src/debug_utils/` | Printing and comparing of grids. |
| `an5d-code-gen/` | The inputs of AN5D for the bit-packed kernels and the script that runs it in Docker. `inspect-changes.sh` compares its output with the edited copies in `src/algorithms/an5d/generated-edited/`. |
| `AN5D/` | The Game of Life with a byte per cell as an input of AN5D, and the programs that it generated for four grid sizes. |
| `cluster-experiments/` | The Slurm jobs of the hyperparameter search and of the final measurements, their outputs from three GPU architectures, and the scripts that turn them into the graphs in `generated-graphs/`. They run a copy of the build that `stabilize-build.sh` makes, `build-stable/`. |
| `format.sh`, `.clang-format` | The formatting of `src/`. |
