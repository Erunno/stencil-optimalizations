#!/usr/bin/env python3
"""Counts the instructions of the GPU kernels of stencil_bench in their machine code (SASS).

The time of a temporal kernel follows the LOP3 instructions of its hot loop, which is what the compiler makes of a
program, not its gate count. This script reports, for every selected implementation, the registers of its kernel
and the instructions of the hot loop by kind. The hot loop is the smallest loop of the kernel that both computes
(LOP3) and exchanges words between threads (SHFL), which leaves out the small loops in which the threads of a warp
converge. In a temporal kernel it passes one row through all the stages (8 for Life, with either word size), in a
tile kernel it is one step of all the rows of a thread (16), and in cuda-fujita64 it is the main loop. The kernels
with one step per launch have no loop and are counted whole.

    scripts/sass_counts.py                                 # the GoL programs in cuda-temporal32, build/stencil_bench
    scripts/sass_counts.py 'cuda-temporal*:gol/solver*'    # implementations as stencil_bench names them, wildcards
    scripts/sass_counts.py --arch 120                      # for sm_120 (RTX PRO Blackwell), on any machine
    scripts/sass_counts.py --per-64-cells 'cuda-t*:gol/*'  # what the kernels execute per 64 cells and step

With --per-64-cells, the counts of the hot loop are divided by the words and steps that one pass of the loop
computes and scaled to 64 cells, which is the unit in which kernels of different layouts and word sizes compare.
A pass of the loop of a temporal kernel is one word in all the stages, and one of a tile kernel is one step of all
the rows of a thread; both exchange one pair of values with the adjacent threads per plane, word and step, which is
what the script counts the words and steps of a pass by (the column `words`). The instructions are put into the
classes that tools/sass_stats.py --loop of the gol-revisited project prints for its kernels, so that the tables of
the two projects can be read side by side:

    LOP3 | SHIFT (SHF, IMAD.SHL) | SHFL | MOV (MOV, IMAD.MOV) | MEM (loads and stores) | OTHER (the rest)

The machine code comes from the stencil_bench of the build, for the architectures that the build was configured
for. With --arch, the script compiles the CUDA sources of the build for that architecture instead, with the
build's own flags (from its compile_commands.json) into a temporary directory, so it needs no GPU. Compiling
src/cuda/temporal.cu takes about a minute.
"""

import argparse
import collections
import fnmatch
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_IMPLEMENTATIONS = ["cuda-temporal32:gol/*", "cuda-temporal32:handwritten/gol-lut3"]

# The kernel templates and the source that defines each, by layout.
KERNELS = {"packed": "packed.cu", "warp": "warp.cu", "temporal": "temporal.cu", "tile": "tile.cu",
           "rowtile": "tile.cu"}
WORDS = {"unsigned int": "32", "unsigned long": "64"}
# The classes of --per-64-cells, by opcode, with its first modifier where that tells a move or a shift from a
# multiplication. They are the ones of tools/sass_stats.py --loop in the gol-revisited project.
CLASSES = {
    "LOP3": ["LOP3", "LOP"],
    "SHIFT": ["SHF", "SHL", "SHR", "IMAD.SHL"],
    "SHFL": ["SHFL"],
    "MOV": ["MOV", "IMAD.MOV"],
    "MEM": ["LDG", "STG", "LD", "ST", "LDS", "STS"],
}


def fail(message):
    sys.exit(f"sass_counts.py: {message}")


def tool(name):
    path = shutil.which(name)
    if path is None:
        fail(f"{name} is not on the PATH; it comes with the CUDA toolkit")
    return path


def run(command, **options):
    result = subprocess.run(command, capture_output=True, text=True, **options)
    if result.returncode != 0:
        fail(f"{' '.join(command[:2])} ... failed:\n{result.stderr.strip()}")
    return result.stdout


def program_names(build):
    """The names of the programs by the identifiers of their variants (Variant_<identifier>, HandwrittenGolLut3),
    and the planes of which the threads of a temporal kernel exchange cells, by the names of the programs."""
    names = {}
    planes = {}
    listing = os.path.join(build, "generated", "stencil_programs.hpp")
    if not os.path.isfile(listing):
        fail(f"{listing} does not exist; configure and build {build} first")
    with open(listing) as file:
        for identifier, name, dataset, states in re.findall(r'X\((\w+), "([^"]+)", "([^"]+)", (\d+)\)', file.read()):
            names[f"Variant_{identifier}"] = name
            # See shared_counts and exchanged_planes in the headers: the cells in the counted state are one plane.
            counts = dataset == "gol" or (dataset.endswith("-compressed") and dataset != "fire-compressed")
            shared = counts and not dataset.startswith("cyclic")
            planes[name] = 1 if shared else max(1, (int(states) - 1).bit_length())
    with open(os.path.join(ROOT, "include", "stencil", "variants.hpp")) as file:
        for variant, name in re.findall(r'struct (Handwritten\w+) \{.*?name = "([^"]+)"', file.read(), re.DOTALL):
            names[variant] = name
            planes[name] = 1  # the handwritten programs are Life
    return names, planes


def implementation_name(kernel, programs):
    """The name that stencil_bench gives the implementation of a demangled kernel, or None."""
    match = re.search(r"\b(packed|warp|temporal|tile|rowtile)_kernel<(?:stencil::)?(\w+), (unsigned int|unsigned long)>", kernel)
    if match:
        program = programs.get(match.group(2))
        return f"cuda-{match.group(1)}{WORDS[match.group(3)]}:{program}" if program else None
    if re.search(r"\bfujita_kernel\b", kernel):
        return "cuda-fujita64"
    if re.search(r"\bnaive_kernel\b", kernel):
        return "cuda-naive"
    return None


def wanted(name, patterns):
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)


def compiled_objects(build, arch, patterns, programs, directory):
    """Compiles the sources of the kernels that the patterns can select for sm_<arch>, and returns the objects."""
    sources = set()
    for layout, source in KERNELS.items():
        for word in WORDS.values():
            if any(wanted(f"cuda-{layout}{word}:{program}", patterns) for program in programs.values()):
                sources.add(source)
    if wanted("cuda-fujita64", patterns):
        sources.add("fujita.cu")
    if wanted("cuda-naive", patterns):
        sources.add("naive.cu")
    database = os.path.join(build, "compile_commands.json")
    if not os.path.isfile(database):
        fail(f"{database} does not exist; configure {build} with CUDA first")
    with open(database) as file:
        entries = {os.path.basename(entry["file"]): entry for entry in json.load(file)
                   if os.path.dirname(entry["file"]).endswith(os.path.join("src", "cuda"))}
    objects = []
    for source in sorted(sources):
        if source not in entries:
            fail(f"{database} has no command for src/cuda/{source}")
        entry = entries[source]
        arguments = entry.get("arguments") or shlex.split(entry["command"])
        command = []
        skip = False
        for argument in arguments:
            if skip:
                skip = False
            elif argument in ("-gencode", "--generate-code", "-arch", "--gpu-architecture", "-code", "--gpu-code",
                              "-o"):
                skip = True
            elif not argument.startswith(("-gencode=", "--generate-code=", "-arch=", "--gpu-architecture=",
                                          "-code=", "--gpu-code=")):
                command.append(argument)
        output = os.path.join(directory, f"{source}.sm_{arch}.o")
        command += ["-gencode", f"arch=compute_{arch},code=sm_{arch}", "-o", output]
        print(f"compiling src/cuda/{source} for sm_{arch} ...", file=sys.stderr)
        run(command, cwd=entry["directory"])
        objects.append(output)
    return objects


def by_function(text, header):
    """Splits the output of cuobjdump into (arch, mangled name, lines) by the function headers that match."""
    arch = None
    current = None
    for line in text.splitlines():
        found = re.match(r"\s*arch = (sm_\w+)", line)
        if found:
            arch = found.group(1)
            continue
        found = re.match(header, line)
        if found:
            if current:
                yield current
            current = (arch, found.group(1), [])
        elif current:
            current[2].append(line)
    if current:
        yield current


def opcode(instruction):
    """The opcode without its predicate, and with IMAD.MOV, which is a move, told apart from IMAD."""
    operation = re.sub(r"^@!?U?P\w+\s+", "", instruction).split()[0]
    if operation.startswith("IMAD.MOV"):
        return "MOV"
    return operation.split(".")[0]


def instruction_class(instruction):
    """The class of --per-64-cells that an instruction belongs to."""
    operation = re.sub(r"^@!?U?P\w+\s+", "", instruction).split()[0]
    for name, operations in CLASSES.items():
        if operation.split(".")[0] in operations or ".".join(operation.split(".")[:2]) in operations:
            return name
    return "OTHER"


def loops(instructions):
    """The loops of a kernel as ranges of its instructions, from the target of a backward branch to the branch."""
    index = {address: position for position, (address, _) in enumerate(instructions)}
    for position, (address, instruction) in enumerate(instructions):
        if opcode(instruction) == "BRA":
            targets = re.findall(r"0x([0-9a-f]+)", instruction)
            if targets and int(targets[-1], 16) <= address and int(targets[-1], 16) in index:
                yield index[int(targets[-1], 16)], position


def counts(instructions):
    return collections.Counter(opcode(instruction) for _, instruction in instructions)


def pass_cells(name, scope, counted, planes):
    """The cells times steps that the counted instructions compute, or None if the script cannot tell."""
    layout = re.match(r"cuda-(packed|warp|temporal|tile|rowtile)(32|64):(.*)", name)
    if name == "cuda-naive":
        return 1
    if not layout:
        return None  # cuda-fujita64: a loop of its own shape
    if scope == "kernel":
        return int(layout.group(2))
    # A pair of shuffles per plane, word and step.
    shuffles = 2 * planes.get(layout.group(3), 1)
    return counted["SHFL"] // shuffles * int(layout.group(2)) if counted["SHFL"] % shuffles == 0 else None


def report_kernel(name, width, arch, registers, instructions, all_loops, planes):
    found = sorted(loops(instructions), key=lambda loop: loop[1] - loop[0])
    hot = next((loop for loop in found
                if all(counts(instructions[loop[0]:loop[1] + 1])[operation] for operation in ("LOP3", "SHFL"))), None)
    scope = "loop" if hot else "kernel"
    counted = counts(instructions[hot[0]:hot[1] + 1] if hot else instructions)
    regs, spill = registers.get((arch, name), ("?", "?"))
    if planes is not None:
        cells = pass_cells(name, scope, counted, planes)
        if cells is None:
            print(f"{name}: the words and steps of its loop are not known, left out", file=sys.stderr)
            return
        classes = collections.Counter(instruction_class(instruction) for _, instruction in
                                      (instructions[hot[0]:hot[1] + 1] if hot else instructions)
                                      if not instruction.startswith("NOP"))
        layout = re.match(r"cuda-\w+?(32|64):", name)
        words = f"{cells // int(layout.group(1))}" if layout else "-"
        print(f"{name:{width}s} {arch:>7s} {regs:>5s} {spill:>6s} {scope:>7s} {words:>5s} "
              f"{sum(classes.values()) * 64 / cells:7.1f} "
              + " ".join(f"{classes[kind] * 64 / cells:6.1f}" for kind in [*CLASSES, "OTHER"]))
        return
    print(f"{name:{width}s} {arch:>7s} {regs:>5s} {spill:>6s} {scope:>7s} {sum(counted.values()):7d} {counted['LOP3']:6d} "
          f"{counted['SHF']:5d} {counted['SHFL']:5d} {counted['MOV']:5d}")
    if all_loops:
        for start, end in found:
            loop = counts(instructions[start:end + 1])
            top = ", ".join(f"{operation} {count}" for operation, count in loop.most_common(6))
            print(f"    loop {instructions[start][0]:#07x}-{instructions[end][0]:#07x}: {end - start + 1} "
                  f"instructions: {top}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("implementations", nargs="*", metavar="IMPLEMENTATION",
                        help="stencil_bench names of the implementations, with shell wildcards (default: "
                        + " ".join(DEFAULT_IMPLEMENTATIONS) + ")")
    parser.add_argument("--build", default="build", help="the build directory (default: build)")
    parser.add_argument("--arch", action="append", type=int, metavar="N",
                        help="compile for sm_N instead of reading the build's stencil_bench; can be repeated")
    parser.add_argument("--all-loops", action="store_true", help="list every loop of the kernels as well")
    parser.add_argument("--per-64-cells", action="store_true",
                        help="print the instructions by class per 64 cells and step instead of those of a whole "
                        "pass of the loop")
    arguments = parser.parse_args()
    patterns = arguments.implementations or DEFAULT_IMPLEMENTATIONS
    programs, planes = program_names(arguments.build)
    cuobjdump = tool("cuobjdump")
    demangler = tool("cu++filt")

    with tempfile.TemporaryDirectory() as directory:
        if arguments.arch:
            files = [path for arch in arguments.arch
                     for path in compiled_objects(arguments.build, arch, patterns, programs, directory)]
        else:
            files = [os.path.join(arguments.build, "stencil_bench")]
            if not os.path.isfile(files[0]):
                fail(f"{files[0]} does not exist; build it or pass --arch")
        sass = [function for path in files
                for function in by_function(run([cuobjdump, "-sass", path]), r"\s*Function : (\S+)")]
        resources = [function for path in files
                     for function in by_function(run([cuobjdump, "-res-usage", path]), r"\s*Function (\S+):")]

    mangled = sorted({function[1] for function in sass})
    demangled = dict(zip(mangled, run([demangler], input="\n".join(mangled)).splitlines()))
    names = {symbol: implementation_name(kernel, programs) for symbol, kernel in demangled.items()}
    registers = {}
    for arch, symbol, lines in resources:
        usage = re.search(r"REG:(\d+) STACK:(\d+) SHARED:\d+ LOCAL:(\d+)", "\n".join(lines))
        if usage and names.get(symbol):
            registers[(arch, names[symbol])] = (usage.group(1), str(int(usage.group(2)) + int(usage.group(3))))

    selected = []
    for arch, symbol, lines in sass:
        name = names.get(symbol)
        if name and wanted(name, patterns):
            instructions = [(int(address, 16), text.strip())
                            for address, text in re.findall(r"/\*([0-9a-f]{4,})\*/\s+([^;]*);", "\n".join(lines))]
            selected.append((name, arch, instructions))
    if not selected:
        fail("no kernel of " + ", ".join(files) + " matches " + " ".join(patterns))
    width = max(len(name) for name, _, _ in selected)
    if arguments.per_64_cells:
        print(f"{'implementation':{width}s} {'arch':>7s} {'regs':>5s} {'spill':>6s} {'counted':>7s} {'words':>5s} "
              f"{'instr':>7s} " + " ".join(f"{kind:>6s}" for kind in [*CLASSES, "OTHER"]))
    else:
        print(f"{'implementation':{width}s} {'arch':>7s} {'regs':>5s} {'spill':>6s} {'counted':>7s} {'instr':>7s} "
              f"{'LOP3':>6s} {'SHF':>5s} {'SHFL':>5s} {'moves':>5s}")
    for name, arch, instructions in sorted(selected, key=lambda kernel: (kernel[0], int(kernel[1][3:]))):
        report_kernel(name, width, arch, registers, instructions, arguments.all_loops,
                      planes if arguments.per_64_cells else None)


if __name__ == "__main__":
    main()
