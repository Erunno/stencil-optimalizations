# Cellular Automaton Benchmarks

`stencil_bench` compares scalar, bit-packed CPU, and bit-packed CUDA implementations of the Life/GoL, Maze, Brian, Fire, Wire, Excitable, Cyclic, Fluid, Critters, and Traffic cellular automata. Its bit-packed kernels are generated from boolean programs found by the [`sat_synth_cpp`](https://github.com/jiriklepl/SAT-synth) solver.

The repository started as a collection of Game of Life experiments (tiling, temporal blocking, warp exchange, and kernels of related work). These are a separate project in [`gol-experiments/`](gol-experiments/README.md), and the rest of this document is about `stencil_bench`.

## Layout

| Path | Contents |
| --- | --- |
| `include/stencil/automata.hpp`, `src/automata.cpp` | The rules, one cell at a time, and the reference implementation that everything else is checked against. |
| `include/stencil/packed.hpp` | Bit planes: the packed grid, what describes a kernel (a *variant*), and the kernel that computes one word in one step. |
| `include/stencil/warp.hpp`, `temporal.hpp` | The two other layouts of the bit-plane kernels, as code for both the host and the GPU, so that the tests can follow them without a GPU. |
| `include/stencil/variants.hpp` | The variants of a build: one per program of `programs/`, and the handwritten ones. |
| `include/stencil/implementation.hpp` | What an implementation is, and the list of them that the benchmark and the tests work with. |
| `src/cpu.cpp`, `src/cuda/` | The implementations. `src/cuda/` has a file per kind of kernel, named like its implementations (`cuda-warp...` is in `warp.cu`), and `device.cuh` with what they share. |
| `src/benchmark.cpp` | `stencil_bench` itself: options, measurement, and reports. |
| `programs/` | The boolean programs, a directory per group, see [Add Programs](#add-programs). |
| `cmake/StencilPrograms.cmake` | Fetches the solver project and turns every program into a header. |
| `tests/` | The rules against hand-checked cases, the layouts on the host and every GPU implementation against the rules, and small runs of `stencil_bench`. |
| `scripts/compare.py` | The comparison of all GPU implementations on large grids, see [Comparison](#comparison). |
| `scripts/sass_counts.py` | The registers of the GPU kernels and the instructions of their hot loops by kind (LOP3, shifts, shuffles, moves), from the build or compiled for another GPU with `--arch`, and per 64 cells and step with `--per-64-cells`. |
| `gol-experiments/` | The original Game of Life experiment runner, `stencils`. |

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure
```

`stencil_bench` needs the solver project for its host generator, `sat_synth_codegen`, which verifies every program against the specification of its automaton and emits the kernel body, and for these specifications. The configuration fetches the solver at the commit that `cmake/StencilPrograms.cmake` names and the build compiles the generator, which takes what the solver takes: a compiler for C++26, Z3, and the libraries that the solver fetches in turn. The solver itself is neither built nor run. To build against a checkout of the solver instead, set `-DFETCHCONTENT_SOURCE_DIR_SAT_SYNTH=<path>`. `STENCIL_PROGRAM_DIR` selects another set of programs.

CUDA is enabled automatically when a CUDA compiler is found. Set `-DSTENCIL_ENABLE_CUDA=OFF` for a host-only build or `-DSTENCIL_ENABLE_CUDA=ON` to require CUDA. CUDA builds need a toolkit supporting C++20 and a compatible host compiler; set `CMAKE_CUDA_ARCHITECTURES` for the target GPU when necessary. GPU tests are skipped when there is no device. The CPU implementations are compiled with `-march=native`, which `-DSTENCIL_NATIVE=OFF` turns off.

## Benchmark

List the compiled implementations:

```sh
./build/stencil_bench --list
```

Compare several Life programs on the CPU:

```sh
./build/stencil_bench --rule life --width 4096 --height 4096 --iterations 20 --warmup 1 --runs 3 \
  --boundary wrap --validate --impl cpu --impl cpu-packed64:gol/circuit --impl cpu-packed64:gol/solver \
  --impl cpu-packed64:life/solver-27 --csv results.csv
```

With a CUDA build, compare the per-cell kernel, the layouts of a solver program, and the kernels of Fujita et al.:

```sh
./build/stencil_bench --rule life --width 8192 --height 8192 --iterations 160 --warmup 2 --runs 5 \
  --boundary wrap --impl cuda-naive --impl cuda-packed64:gol/solver --impl cuda-warp64:gol/solver \
  --impl cuda-temporal32:gol/solver --impl cuda-packed64:handwritten/gol-fujita --impl cuda-fujita64
```

A non-default state count of Excitable or Cyclic is selected with `--states`, for example `--rule cyclic --states 5 --impl cpu-packed32:cyclic-five/solver-15`.

Fluid, Critters and Traffic follow the definitions of [Cellato](https://github.com/ParaCoToUl/cellato). Fluid is the HPP lattice gas: a state is a set of particles, one bit for each of the four ways that a particle can go. Critters and Traffic are not the same rule in every step, and every run starts with step 0. Critters cuts the grid into blocks of 2 x 2 cells, which start at the even columns and rows in the even steps and at the odd ones in the odd steps. Traffic moves its red cars to the right in the even steps and its blue cars down in the odd ones. The blocks of Critters fit a wrapped grid only if its width and height are even. For other grids the rule is still defined, and the implementations agree on it: a cell at the border takes the cells on the other side of the grid as the rest of its block.

`--impl` can be repeated; all implementations of a comparison must implement the selected automaton and state count. `--boundary zero` treats the cells outside of the grid as state 0, and `--boundary wrap` wraps both axes. The grid can have any size, including partial words. Without a grid file, `--seed` initializes the grid with uniformly random states. `--grid-file PATH` reads exactly `width * height` whitespace-separated states in row-major order instead. `--validate` compares the result of every run with the scalar CPU rule and exits with an error at the first mismatch, which takes a while for large grids.

Each warmup and measurement run starts from the same grid. CPU times are taken with a steady wall clock, and GPU times with CUDA events around the kernel launches. Allocation, packing, transfers, unpacking, and validation are not measured. The summary reports the mean and the median time, the median time per iteration and per cell update (in picoseconds, the unit of Cellato's reports), and the speedup over the first implementation with the same kind of timer. The CSV file holds every measurement with its rule, grid, boundary, seed, implementation, compiler, and device.

### Implementations

| Name | Description |
| --- | --- |
| `cpu` | The scalar rule, one cell at a time. Supports every rule and serves as the reference. |
| `cuda-naive` | The same scalar rule with one thread per cell. |
| `cpu-packed{32,64}:<program>` | Bit planes in 32-bit or 64-bit words on one core. The loop over the words of a row is vectorized by the compiler. |
| `cuda-packed{32,64}:<program>` | Bit planes with one thread per word. A thread loads the words around its own. |
| `cuda-warp{32,64}:<program>` | Bit planes with one thread per word, in which a thread loads only its own column of words and receives the neighbor counts of the adjacent columns from the adjacent threads of its warp. Offered for the programs that take neighbor counts, except Cyclic. |
| `cuda-temporal{32,64}:<program>` | Bit planes with up to 8 steps per launch. A thread goes down the rows of its word and passes them through a pipeline with a stage per step, which it holds in registers, and gets the cells next to its word from the adjacent threads of its warp. |
| `cuda-tile{32,64}:<program>` | Bit planes with up to 8 steps per launch, with the tile kept the other way: the kernel of [gol-revisited](#comparison-with-gol-revisited). The 8 warps of a block share a tile of 128 rows, a thread holds 16 rows of its word in registers and passes over them once per step, and the warps pass their first and last rows to each other through shared memory. A thread counts the neighbors down its columns and gets the counts of the columns next to its word from the adjacent threads. Offered for the Life and Maze programs that take neighbor counts. |
| `cuda-rowtile{32,64}:<program>` | The same tile with the counts of the temporal layout: along the rows, so that the adjacent threads exchange cells and not counts, and the count of a row serves the rows above and below it. |
| `cuda-fujita64` | The multi-step Life kernel of Fujita, Nakano and Ito, as a reference: tiles of 64 x 64 cells with two rows per thread in registers, 8 steps per launch, and their Algorithm DOUBLE-WORD, which computes both rows at once. |

The kernels with one step per launch load and store the whole grid for every step, and on a GPU that is what their time goes into, whatever the program is. The temporal layout takes that away, so that it is the layout in which the length of a program shows.

A warp of the temporal layout computes a tile of 30 words by 128 rows, so a grid is few tiles: 576 for 8192 x 8192 cells and 32-bit words, where `cuda-fujita64` has about 29,000. A GPU needs several tiles for each of its multiprocessors to be busy, so the tiles get half the rows, and half again, down to 16, until there are 8 of them for every multiprocessor. Shorter tiles cost more, because a tile loads two rows per step more than it stores. That is why the temporal layout does worse on small grids, and on a GPU with many multiprocessors a grid is small sooner. The environment variable `STENCIL_TEMPORAL_TILE_ROWS` sets the rows of the tiles instead, to see what suits a GPU.

`<program>` is `<group>/<file>` for a program of the program directory, or one of two handwritten Life programs that serve as references:

- `handwritten/gol-fujita` is Algorithm SINGLE-WORD of Fujita, Nakano and Ito (*Fast Simulation of Conway's Game of Life Using Bitwise Parallel Bulk Computation on a GPU*), which adds the eight neighbors with a tree of adders. It takes the neighbors themselves, like the programs of the `life` group.
- `handwritten/gol-lut3` takes the neighbor counts, like the programs of the `gol` group, and is written directly as six three-input lookup tables (`lop3` instructions). The compiler fuses the gates of a program of gates into such instructions by itself; `gol/solver-lut3` is the solver's own program of six lookup tables.

All bit-plane kernels but `cuda-fujita64` share one description of a kernel (a *variant*: the program, how its inputs are derived from the neighborhood, and the rule), see `include/stencil/packed.hpp`. The implementations are listed by `src/cpu.cpp` and `src/cuda/implementations.cu`, and the benchmark and the tests take them from there.

## Comparison

`scripts/compare.py` measures every GPU implementation of every rule on grids that are large enough to keep a GPU busy and prints, for each rule, a table of all of them and the best configuration of each method:

```sh
scripts/compare.py --bench build/stencil_bench --csv results.csv
scripts/compare.py --report results.csv     # the tables of earlier measurements
```

The setup follows the evaluation of Brabec, Klepl and Kruliš, [*Improving cellular automata performance with bit-planes encoding and bitwise vectorization*](https://doi.org/10.1016/j.parco.2026.103226), and the scripts of its [replication package](https://github.com/matyas-brabec/2026-cellato-journal). The grids are 8192 x 8192 cells with 256 steps and 16384 x 16384 cells with 128 steps, measured in five rounds after a warm-up, with the implementations taking turns in every round. The baseline is `cuda-naive`, one thread per cell. The methods are the bit planes with one step per launch (`cuda-packed` and `cuda-warp`) and the temporal layout, each with the constructed programs (`circuit`) and with the solver's, and the program, the layout and the word size are the configurations among which the best one counts. The summary gives the times per cell update and the speedups over the baseline with their geometric mean.

`--rules` and `--sizes` select a part of this, `--cpu` adds the bit-plane kernels of the CPU, and `--passes` repeats everything and takes the better pass, which helps on a GPU that a desktop uses as well. `--cellato <executable>` also runs the configurations of [Cellato](https://github.com/ParaCoToUl/cellato) that the paper found the best for the rules that it shares with this project. The baseline needs 8 bytes of GPU memory per cell, 2 GiB for the larger grid; a grid that it does not fit is measured without it. Everything with Cellato takes about three quarters of an hour on an RTX 3060 Ti. The tables give the spread of the rounds of every measurement and warn when many of them disagree, which is what a GPU that is busy with something else looks like.

## Add Programs

Each subdirectory of `programs/` is a group. Its `rule.json` names one of the solver's datasets and the state count, and every `.txt` file next to it is a program in the solver's format:

```json
{"dataset": "cyclic-compressed", "states": 5}
```

Every file becomes the implementations named after its group and file stem. Group and file names may contain letters, digits, underscores, and hyphens. For example, another result of the solver, built in its own project, is added to the existing GoL group with

```sh
build/release/sat_synth_cpp --dataset gol --cegis --seed 7 > programs/gol/seed7.txt
```

and the next build picks it up. To shorten an existing program instead, pass it to the solver's post-processor:

```sh
build/release/sat_synth_cpp --dataset excitable-compressed --instructions 44 \
  --assume programs/excitable-compressed/circuit.txt --post-process > programs/excitable-compressed/shorter.txt
```

With the solver's `--lut3` option, an instruction can also be a three-input lookup table:

```text
T0: LUT3(0x15, I0, I2, I3)
```

For the bits `a`, `b`, `c` of the three sources, in the order in which they are written, the result is bit `a << 2 | b << 1 | c` of the table. The table can also be written as the expression that it computes of `a`, `b` and `c`, which is what the solver prints with `--lut3-expressions`: `LUT3(~((a & b) | c), I0, I2, I3)` is the instruction above. A source can be the constant `1`, and a program can mix lookup tables with gates. In a CUDA kernel, every lookup table is one `lop3` instruction (two with 64-bit words); on a CPU it is an expression of the three words that is left to the compiler. Life as lookup tables is the output of

```sh
build/release/sat_synth_cpp --dataset gol --instructions 28 --assume programs/gol/circuit.txt \
  --post-process --lut3 > programs/gol/solver-lut3.txt
```

and has six of them, like `handwritten/gol-lut3`. The temporal kernels of the two execute the same number of `lop3` instructions.

The generator rejects malformed programs, incorrect dataset matches, invalid state counts, and programs that do not compute the dataset. It checks small datasets exhaustively and larger quantified ones with the solver's symbolic verifier.

The datasets come in two kinds. The plain ones (`life`, `maze`, `brian`, `wire`, `excitable`, `cyclic`, and `fire` with its four-cell neighborhood) take the bit planes of the neighboring cells as inputs. The compressed ones (`gol` and `*-compressed`) take, for each of the three columns of the neighborhood, the number of neighbors in the state that the rule looks for, and the kernel counts these before it runs the program. For Excitable and Cyclic, the state count of the group must be the one that the program was synthesized for. Custom dataset mappings and the partial `gol1`/`gol2` subcircuits are not supported.

Three datasets have inputs of their own, see `InputEncoding` in `include/stencil/packed.hpp`:

- `fluid` takes the bit planes of the four cells at the sides of a cell: the ones below, above, right and left of it.
- `critters` takes the four cells of a block, the top two and then the bottom two, and computes the next states of all four. The rule is the same for a mirrored block, so the kernel gives every cell the block that it is in for the step, mirrored so that the cell comes first, and takes the first output. What the program computes for the other three outputs only is left out by the compiler.
- `traffic` takes whether the step is odd, and then the bit planes of three cells: the one that the cars of the step come from, the cell itself, and the one that they go to. The kernel chooses these cells for the step.

The bundled programs named `circuit` are gate networks constructed by the solver project without a search, and the ones named `solver-<instructions>` (and `gol/solver`) are results of the solver and its post-processor. `gol/human` is the solver project's `gol-human.txt`. The ones named `solver-lut3-<tables>` (and `gol/solver-lut3`) are programs of lookup tables: the results of the post-processor with `--lut3`, copied from the solver project's `outputs/<dataset>-lut3-<tables>.txt`. The groups `excitable` and `cyclic`, which take the bit planes of the neighbors, have only these, and so do `critters` and `traffic`. `fluid/circuit` is the solver project's handwritten circuit of 18 gates, `outputs/fluid-assum.txt`.

The programs of `gol` that are named `solver-<score>` are what the post-processor makes of `gol/circuit` when it minimizes that score instead of the program length alone. The score is the value of `--post-process-score`, with `_` in place of the comma between a metric and its tie-breaker. Two of them are kept, the ones that the compiler turns into the fewest `lop3` instructions for a GPU; which one that is depends on the GPU:

| Program | Instructions | Depth | XORs | `lop3` per row, sm_75 | sm_120 |
| --- | --- | --- | --- | --- | --- |
| `solver-max-output-depth` | 15 | 6 | 6 | 90 | 104 |
| `solver-program-length_max-output-depth` | 14 | 6 | 7 | 106 | 96 |
| `solver` | 14 | 6 | 6 | 98 | 104 |
| `human` | 14 | 7 | 7 | 97 | 96 |
| `revisited-gates` | 14 | 6 | 5 | 98 | 104 |
| `solver-lut3` | 6 | 4 | | 81 | 80 |

The other rows are there to compare with. The last two columns are the `lop3` instructions with which `cuda-temporal32` passes a row through its 8 stages, from `scripts/sass_counts.py` and its `--arch 120`; 32 of them are not the program's. For example, `solver-program-length_max-output-depth` is the output of

```sh
build/release/sat_synth_cpp --dataset gol --instructions 28 --assume programs/gol/circuit.txt \
  --post-process --post-process-score program-length,max-output-depth
```

`gol/revisited-gates` is the program of 14 gates of gol-revisited, see [Comparison with gol-revisited](#comparison-with-gol-revisited): `gol/solver` with the left and the right count swapped and one XOR written as an OR.

## Comparison with gol-revisited

[gol-revisited](https://github.com/Erunno/gol-revisited) is a Game of Life benchmark with a temporal kernel of its own, `cuda_temporal_shuffle`. On an RTX PRO 6000 Blackwell with 32768 x 32768 cells, both that kernel and `cuda-temporal32` update a little over 30 * 10^12 cells per second, but they rank their variations differently: here a program of six lookup tables beats the programs of 14 gates by 8 to 10 % and 32-bit words beat 64-bit ones, and there neither shows. The reasons are in what the kernels execute, which `scripts/sass_counts.py --per-64-cells` and gol-revisited's `tools/sass_stats.py --loop` print in the same unit, the instructions of the hot loop per 64 cells and step. On sm_75, with `gol/solver-lut3` and `gol/solver` (the `lop3` instructions in parentheses):

| Layout | 64-bit, tables | 64-bit, gates | 32-bit, tables | 32-bit, gates |
| --- | --- | --- | --- | --- |
| `cuda-temporal` | 49 (22) | 53 (26) | 49 (20) | 53 (25) |
| `cuda-tile` | 46 (27) | 49 (28) | 54 (32) | 55 (32) |
| `cuda-rowtile` | 32 (22) | 33 (23) | 32 (20) | 32 (21) |

- **The programs.** A program of six tables is 6 `lop3` instructions per 32 cells and one of 14 gates is 8 after the compiler fused it. The inputs of both are counts, and in `cuda-tile` the count of the cells above and below a cell is made right before the program runs and used by nothing else. The compiler fuses the two gates of that count into a program of gates, but it cannot fuse anything into a table that has three inputs already, so both programs come to 8 instructions. The temporal layout keeps every count in a register from one row to the next, which leaves nothing to fuse, and the programs differ by what they are. `gol/revisited-gates` is gol-revisited's program of 14 gates, and `handwritten/gol-lut3` is the same six tables as its `column_sums_lop3`.
- **The words.** The threads of `cuda-tile` exchange two bits of a count per word, which they pack into one value and unpack, about 4 `lop3` instructions and 6 shifts per word. That is twice as much per cell with 32-bit words, which makes 64-bit words the better ones there. The temporal layout exchanges the cells themselves, and holds two rows per stage: 64-bit words take 180 to 205 registers instead of 108, so that fewer warps fit a multiprocessor.
- **The tile.** The pipeline of the temporal layout moves every row from stage to stage, about 13 register moves per 64 cells and step, which a tile that stays in its registers does not need. `cuda-rowtile` has neither the moves nor the packing.

gol-revisited has the same three kernels on its branch `stencil-bench-comparison` (`cuda_temporal_stream`, `cuda_temporal_shuffle_rows` and `cuda_temporal_row_sums`) with `gol/solver` and `gol/solver-lut3` among its rules, and its `results/experiments/stencil_bench.sh` measures them. On an RTX 3060 Ti with 8192 x 8192 cells and 2400 steps, in 10^12 cells per second, with the wrapped border here and the dead one there:

| Kernel | Here | gol-revisited |
| --- | --- | --- |
| rows streamed through stages (`cuda-temporal32`) | 4.7 with tables, 4.2 with gates | 3.8 and 3.3 |
| tile with counts of columns (`cuda-tile64`) | 3.6 | 3.5 to 3.9 |
| tile with counts of rows (`cuda-rowtile32`) | 5.2 | 4.8 to 5.9 |

The kernels here lose 15 to 35 % with `--boundary zero` on this grid: the tiles at a zero border take the path that also serves partial words, and on a GPU that runs all the tiles of a launch at once, a launch takes as long as its slowest tiles. For a comparison with gol-revisited, whose border is always dead, the wrapped border on 32768 x 32768 cells is the closer match.
