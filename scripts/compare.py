#!/usr/bin/env python3
"""Compares the GPU implementations of stencil_bench on large grids.

The setup follows the evaluation of Brabec, Klepl and Kruliš, "Improving cellular automata performance with
bit-planes encoding and bitwise vectorization" (Parallel Computing 130, 2026), and the scripts of its replication
package: every rule is measured on square grids that saturate the GPU, with fewer steps on larger grids, in several
rounds after a warm-up. The baseline is the kernel with one thread per cell (cuda-naive). The other methods have
configurations to choose from, here the program, the layout and the word size, and the best one stands for the
method:

  bit planes   one step per launch: cuda-packed{32,64} and cuda-warp{32,64}
  temporal     several steps per launch: cuda-temporal{32,64} and, for Life and Maze, cuda-tile{32,64}
               and cuda-rowtile{32,64}

Each is reported for the programs that the solver project constructs without a search (circuit) and for those that
its solver finds (solver). The tables of the rules list all the configurations, with the handwritten programs and
the kernels of Fujita et al. among them.

    scripts/compare.py --bench build/stencil_bench --csv results.csv
    scripts/compare.py --report results.csv

With --cellato, the script also runs the configurations of Cellato that the paper found the best: its baseline,
linear bit planes, and temporal blocking on linear bit planes. Cellato needs grids that its tiles divide, so these
are a little smaller, and the times are compared per cell.
"""

import argparse
import collections
import csv
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile

FIELDS = ["source", "rule", "states", "size", "width", "height", "iterations", "boundary", "implementation", "pass",
          "run", "milliseconds"]

# Cellato's names of the rules that it shares with stencil_bench, and the bit planes of their states.
CELLATO_RULES = {("life", 2): ("game-of-life", 1), ("maze", 2): ("maze", 1), ("brian", 3): ("brian", 2),
                 ("fire", 4): ("forest-fire", 2), ("wire", 4): ("wire", 2), ("excitable", 8): ("excitable", 3),
                 ("cyclic", 32): ("cyclic", 5), ("fluid", 16): ("fluid", 4), ("critters", 2): ("critters", 1),
                 ("traffic", 3): ("traffic", 2)}
# The tallest tiles of its temporal traverser with 64-bit words, by bit planes, and the steps to try with them.
CELLATO_TILE_ROWS = {1: 64, 2: 32, 3: 32, 4: 16, 5: 16}
CELLATO_TEMPORAL_STEPS = (4, 5)


def fail(message):
    sys.exit(f"compare.py: {message}")


def run(command, **options):
    return subprocess.run(command, capture_output=True, text=True, **options)


def listed_implementations(bench):
    """The GPU and CPU implementations by rule, and those that implement every rule."""
    listing = run([bench, "--list"])
    if listing.returncode != 0:
        fail(f"{bench} --list failed: {listing.stderr.strip()}")
    by_rule = collections.defaultdict(list)
    generic = []
    for line in listing.stdout.splitlines():
        match = re.fullmatch(r"(\S+) \((\w+), (\d+) states\)", line.strip())
        if match:
            by_rule[(match.group(2), int(match.group(3)))].append(match.group(1))
        elif line.strip():
            generic.append(line.strip())
    return by_rule, generic


def steps_for(size, stages=8):
    """128 steps for 16384 x 16384 cells and twice as many for half the side, as a multiple of the steps per launch
    of the kernels that do several."""
    return max(stages, round(128 * 16384 / size / stages) * stages)


def bench_rows(arguments, rule, states, size, implementations, pass_index):
    """Runs stencil_bench for the implementations, which it interleaves in every round, and returns its samples."""
    steps = arguments.steps or steps_for(size)
    with tempfile.TemporaryDirectory() as directory:
        samples = os.path.join(directory, "samples.csv")
        command = [arguments.bench, "--rule", rule, "--states", str(states), "--width", str(size), "--height",
                   str(size), "--iterations", str(steps), "--warmup", str(arguments.warmup), "--runs",
                   str(arguments.runs), "--boundary", arguments.boundary, "--seed", str(arguments.seed), "--csv",
                   samples]
        for implementation in implementations:
            command += ["--impl", implementation]
        result = run(command)
        if result.returncode != 0:
            print(f"  failed ({', '.join(implementations[:2])}{', ...' if len(implementations) > 2 else ''}): "
                  f"{result.stderr.strip()}", file=sys.stderr)
            return []
        with open(samples, newline="") as file:
            return [{"source": "stencil_bench", "rule": rule, "states": states, "size": size, "width": size,
                     "height": size, "iterations": steps, "boundary": arguments.boundary,
                     "implementation": row["implementation"], "pass": pass_index, "run": row["run"],
                     "milliseconds": row["milliseconds"]} for row in csv.DictReader(file)]


def cellato_configurations(bits):
    """The name and the options of a configuration, and what its tiles make the width and the height multiples of."""
    yield "cellato baseline", ["--reference_impl", "baseline", "--cuda_block_size_y", "8"], 32, 8, None
    for word in (32, 64):
        yield (f"cellato bit planes {word}",
               ["--traverser", "simple", "--evaluator", "bit_planes", "--layout", "bit_planes", "--word_size",
                str(word), "--cuda_block_size_y", "8"], 32 * word, 8, None)
    rows = CELLATO_TILE_ROWS[bits]
    for steps in CELLATO_TEMPORAL_STEPS:
        if rows - 2 * steps > 0:
            # A tile is 32 words wide and loses a word on either side and a row per step above and below.
            yield (f"cellato temporal 64, {steps} steps",
                   ["--traverser", "temporal", "--evaluator", "bit_planes", "--layout", "bit_planes", "--word_size",
                    "64", "--cuda_block_size_y", "16", "--temporal_steps", str(steps), "--temporal_tile_size_y",
                    str(rows)], 30 * 64, rows - 2 * steps, steps)


def cellato_rows(arguments, rule, states, size, pass_index):
    if (rule, states) not in CELLATO_RULES:
        return []
    automaton, bits = CELLATO_RULES[(rule, states)]
    header = run([arguments.cellato, "--print_csv_header"]).stdout.strip().split(",")
    rows = []
    for name, options, width_multiple, height_multiple, temporal_steps in cellato_configurations(bits):
        # About as many cells as the square grid has, as in the replication package.
        width = max(width_multiple, size - size % width_multiple)
        height = size * size // width
        height = max(height_multiple, height - height % height_multiple)
        steps = arguments.steps or steps_for(size)
        if temporal_steps:
            steps = max(temporal_steps, steps - steps % temporal_steps)
        command = [arguments.cellato, "--automaton", automaton, "--device", "CUDA", "--x_size", str(width),
                   "--y_size", str(height), "--steps", str(steps), "--rounds", str(arguments.runs),
                   "--warmup_rounds", str(arguments.warmup), "--seed", str(arguments.seed), "--cuda_block_size_x",
                   "32", *options]
        result = run(command)
        lines = [line for line in result.stdout.splitlines() if line.startswith(automaton + ",")]
        if result.returncode != 0 or not lines:
            message = [line for line in (result.stderr + result.stdout).splitlines() if "rror" in line]
            print(f"  failed ({name}): {message[-1] if message else 'no report'}", file=sys.stderr)
            continue
        report = dict(zip(header, lines[-1].split(",")))
        # Cellato reports the mean of its rounds.
        rows.append({"source": "cellato", "rule": rule, "states": states, "size": size, "width": width,
                     "height": height, "iterations": steps, "boundary": "", "implementation": name,
                     "pass": pass_index, "run": "mean", "milliseconds": report["average_time_ms"]})
    return rows


def measure(arguments):
    by_rule, generic = listed_implementations(arguments.bench)
    if "cuda-naive" not in generic:
        fail(f"{arguments.bench} has no CUDA implementations")
    rules = sorted(by_rule)
    if arguments.rules:
        rules = [rule for rule in rules if rule[0] in arguments.rules]
        if not rules:
            fail("none of the selected rules has an implementation")
    with open(arguments.csv, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for pass_index in range(1, arguments.passes + 1):
            for size in arguments.sizes:
                for rule, states in rules:
                    print(f"pass {pass_index}: {rule} ({states} states), {size} x {size}", file=sys.stderr)
                    kernels = [name for name in by_rule[(rule, states)]
                               if name.startswith("cuda-") or (arguments.cpu and name.startswith("cpu-"))]
                    # The baseline needs the most memory, so a grid that it does not fit must not stop the others.
                    rows = bench_rows(arguments, rule, states, size, ["cuda-naive"], pass_index)
                    rows += bench_rows(arguments, rule, states, size, kernels, pass_index)
                    if arguments.cellato:
                        rows += cellato_rows(arguments, rule, states, size, pass_index)
                    writer.writerows(rows)
                    file.flush()


def summary_column(implementation):
    """The column of the summary that an implementation is a configuration of, if any."""
    if implementation == "cuda-naive":
        return "baseline"
    for prefix, column in (("cellato baseline", "cellato base"), ("cellato bit planes", "cellato bp"),
                           ("cellato temporal", "cellato temp")):
        if implementation.startswith(prefix):
            return column
    layout, _, program = implementation.partition(":")
    if layout.startswith(("cuda-temporal", "cuda-tile", "cuda-rowtile")):
        method = "temp"
    elif layout.startswith(("cuda-packed", "cuda-warp")):
        method = "bp"
    elif layout.startswith("cpu-packed"):
        method = "CPU"
    else:
        return None
    # The programs of the solver project; the handwritten ones are left to the tables of the rules.
    name = program.rpartition("/")[2]
    origin = "circuit" if name == "circuit" else "solver" if name.startswith("solver") else None
    return f"{method} {origin}" if origin else None


def report(path, output=sys.stdout):
    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        fail(f"{path} holds no measurements")
    # The median of the rounds of a pass, and the best pass: other load on the GPU only ever adds time.
    samples = collections.defaultdict(lambda: collections.defaultdict(list))
    updates = {}
    for row in rows:
        key = (int(row["size"]), row["rule"], int(row["states"]), row["implementation"])
        samples[key][row["pass"]].append(float(row["milliseconds"]))
        updates[key] = int(row["width"]) * int(row["height"]) * int(row["iterations"]), row
    times = {}  # picoseconds per cell update
    for key, passes in samples.items():
        best = min(passes.values(), key=statistics.median)
        middle = statistics.median(best)
        spread = (max(best) - min(best)) / middle if len(best) > 1 and middle else None
        times[key] = middle * 1e9 / updates[key][0], middle, spread

    summary = collections.defaultdict(dict)
    for size, rule, states in sorted({key[:3] for key in times}):
        group = {key[3]: value for key, value in times.items() if key[:3] == (size, rule, states)}
        baseline = group.get("cuda-naive", (None,))[0]
        print(f"\n{rule}, {states} states, {size} x {size} cells", file=output)
        print(f"{'implementation':46s} {'grid':>13s} {'steps':>6s} {'ms':>10s} {'spread':>7s} {'ps/cell':>9s} "
              f"{'10^12 cells/s':>14s} {'speedup':>8s}", file=output)
        for implementation, (picoseconds, milliseconds, spread) in sorted(group.items(), key=lambda item: item[1]):
            row = updates[(size, rule, states, implementation)][1]
            speedup = f"{baseline / picoseconds:8.1f}" if baseline else f"{'':8s}"
            print(f"{implementation:46s} {row['width'] + 'x' + row['height']:>13s} {row['iterations']:>6s} "
                  f"{milliseconds:10.3f} {'' if spread is None else format(spread, '.1%'):>7s} {picoseconds:9.3f} "
                  f"{1 / picoseconds:14.3f} {speedup}",
                  file=output)
            column = summary_column(implementation)
            if column:
                best = summary[size].setdefault((rule, states), {})
                best[column] = min(best.get(column, math.inf), picoseconds)

    # The paper could verify that its rounds hardly differ; say so when these do.
    spreads = [spread for _, _, spread in times.values() if spread is not None]
    unstable = sum(spread > 0.2 for spread in spreads)
    if unstable:
        print(f"\nWarning: the rounds of {unstable} of {len(spreads)} measurements differ by more than 20 % of "
              "their median (the spread above). Other programs were probably using the GPU; measure again, or with "
              "--passes.", file=output)

    columns = ["bp circuit", "bp solver", "temp circuit", "temp solver", "CPU circuit", "CPU solver", "cellato base",
               "cellato bp", "cellato temp"]
    for size, rules in sorted(summary.items()):
        present = [column for column in columns if any(column in best for best in rules.values())]
        if not present:
            continue
        print(f"\nBest configuration of each method, {size} x {size} cells (bp: bit planes with one step per "
              "launch, temp: several steps per launch)", file=output)
        for title, with_baseline in (("picoseconds per cell update", False), ("speedup over the baseline", True)):
            print(f"\n{title:28s}" + "".join(f"{column:>14s}" for column in ["baseline"] + present), file=output)
            speedups = collections.defaultdict(list)
            for (rule, states), best in sorted(rules.items()):
                baseline = best.get("baseline")
                if with_baseline and not baseline:
                    continue
                line = f"{rule + ', ' + str(states) + ' states':28s}"
                for column in ["baseline"] + present:
                    if column not in best:
                        line += f"{'':14s}"
                    elif with_baseline:
                        speedups[column].append(baseline / best[column])
                        line += f"{baseline / best[column]:14.1f}"
                    else:
                        line += f"{best[column]:14.3f}"
                print(line, file=output)
            if speedups:
                # Over the rules that a method has configurations for.
                print(f"{'geometric mean':28s}" + "".join(
                    f"{statistics.geometric_mean(speedups[column]):14.1f}" if speedups[column] else f"{'':14s}"
                    for column in ["baseline"] + present), file=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bench", default="build/stencil_bench", help="the stencil_bench executable")
    parser.add_argument("--csv", default="comparison.csv", help="where to write every measurement")
    parser.add_argument("--report", metavar="CSV", help="print the tables of earlier measurements and measure nothing")
    parser.add_argument("--rules", nargs="+", metavar="RULE", help="the rules to measure, all by default")
    parser.add_argument("--sizes", nargs="+", type=int, default=[8192, 16384], metavar="N",
                        help="the sides of the square grids (default: 8192 16384)")
    parser.add_argument("--steps", type=int, help="the steps of a run (default: 128 for the side 16384, and twice "
                        "as many for half the side)")
    parser.add_argument("--runs", type=int, default=5, help="the measured rounds (default: 5)")
    parser.add_argument("--warmup", type=int, default=1, help="the rounds before them (default: 1)")
    parser.add_argument("--passes", type=int, default=1, help="how many times to measure everything; the tables "
                        "take the pass with the best median, which helps on a GPU that other programs use as well")
    parser.add_argument("--boundary", choices=["wrap", "zero"], default="wrap")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="measure the bit-plane kernels of the CPU as well")
    parser.add_argument("--cellato", metavar="EXECUTABLE", help="measure configurations of Cellato as well")
    arguments = parser.parse_args()
    if arguments.report:
        report(arguments.report)
        return
    if not os.path.isfile(arguments.bench):
        fail(f"{arguments.bench} does not exist; build stencil_bench or pass --bench")
    if arguments.cellato and not os.path.isfile(arguments.cellato):
        fail(f"{arguments.cellato} does not exist")
    measure(arguments)
    report(arguments.csv)


if __name__ == "__main__":
    main()
