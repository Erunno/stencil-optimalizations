# Game of Life experiments

`stencils` is the experiment runner that this repository started with: a collection of Game of Life implementations for CPUs and GPUs (bit-packed rows, columns and tiles, tiles that skip unchanged areas, warp exchange, temporal blocking, and kernels of related work) with a common harness that loads a grid, runs one of them, validates it against another one and reports the time and the speedup.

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
| `src/algorithms/` | The implementations, a directory each. `_shared/` holds the bitwise operations and the CUDA helpers that they share, and `rel-work/` the kernels of related work. |
| `src/debug_utils/` | Printing and comparing of grids. |
| `cluster-experiments/` | The scripts that generate the Slurm jobs of the hyperparameter search and of the final measurements, launch them, and turn their outputs into graphs. The jobs run a copy of the build that `stabilize-build.sh` makes, `build-stable/`. The generated jobs, the outputs and the graphs are not kept in the repository, see below. |
| `format.sh`, `.clang-format` | The formatting of `src/`. |

## Measurements on a cluster

The scripts of `cluster-experiments/` work in that directory and keep what they produce out of version control:

| Path | Contents |
| --- | --- |
| `hyper-params-measurements/_scripts/`, `final-measurements/_scripts/` | The jobs that `generate-hp-search.py` and `generate-final-measurements.py` write. |
| `experiments-outputs/` | The outputs of the jobs, a file per Slurm job. |
| `hyper-params-measurements/<architecture>/`, `final-measurements/<architecture>/` | Where `best_hp.py` and `result_analysis.py` look for these outputs, so that is where the ones to analyze are copied to. The architectures are `hopper`, `ampere` and `volta`. |
| `generated-graphs/` | The graphs that `result_analysis.py` draws. |
