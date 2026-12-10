#!/bin/bash
#SBATCH --job-name=stencil-compare
#SBATCH --account=kdss
#SBATCH --partition=gpu-short
#SBATCH --nodelist=bw01
#SBATCH --gpus=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=experiments-outputs/stencil-compare-%j.out

# Builds stencil_bench on a GPU node of the gpulab cluster and runs scripts/compare.py there: every GPU
# implementation of every rule on grids of 8192 x 8192 and 16384 x 16384 cells. Submit it from the root of the
# repository, and create the directory of the job's output first, because Slurm does not:
#
#     mkdir -p experiments-outputs
#     sbatch scripts/compare.sbatch.sh                 # bw01, RTX PRO Blackwell
#     sbatch -w hopper01 scripts/compare.sbatch.sh     # H100; also volta0[1-5] (V100), ampere01 (L40), ampere02 (A100)
#
# The options of the command line replace the ones above. The cluster's description lists bw01 only in the
# partition ffa-gpulab; if gpu-short refuses the node, add -p ffa-gpulab.
#
# The job takes a whole node and all its memory, so that nothing else runs next to the measurement, and one of its
# GPUs. gpu-short limits a job to two hours, and a job of a partition with a higher priority can preempt this one,
# which kills it and puts it back into the queue. So the measurements of every rule and grid size are kept as they
# finish, in experiments-outputs/stencil-compare-<GPU>/parts/, and a job that starts again, or that is submitted
# again, measures only what is missing. Remove that directory to measure everything anew, for example after the
# programs changed. The tables of everything end up in report.txt next to it, and in the output of the job, and
# the instruction counts of the Life kernels of the build that was measured in sass-counts.txt.
#
# The build happens in the job, on the node: the front ends have no compilers, and the build is tuned for the CPU
# and the GPU that it runs on. It is made in $TMPDIR, which is a local disk that Slurm removes after the job. The
# configuration fetches the solver project and its libraries from GitHub.
#
# What the environment can set (sbatch passes it on):
#     RULES, SIZES, PASSES   what to measure (default: all rules, "8192 16384", 1)
#     STEPS, BOUNDARY        the steps of a run and the border, as compare.py takes them (default: by the size, wrap).
#                            gol-revisited's results/experiments/stencil_bench.sh measures 480 steps with a dead
#                            border: RULES=life SIZES="8192 32768" STEPS=480 BOUNDARY=zero is the same here
#     CELLATO                a Cellato executable, to measure its configurations as well
#     OUT                    where the results go
#     STENCIL_ENV            a file to source first, for example with module load commands
#     CXX, CUDACXX, CMAKE_PREFIX_PATH   as CMake reads them, to select the compilers and to find Z3

set -uo pipefail

ROOT=${SLURM_SUBMIT_DIR:-$PWD}
cd "$ROOT" || exit 1
if [ ! -f scripts/compare.py ] || [ ! -f CMakeLists.txt ]; then
    echo "compare.sbatch.sh: submit this from the root of the repository" >&2
    exit 1
fi
if [ -n "${STENCIL_ENV:-}" ]; then
    # shellcheck disable=SC1090
    source "$STENCIL_ENV" || exit 1
fi

RULES=${RULES:-life maze brian fire wire excitable cyclic fluid critters traffic}
SIZES=${SIZES:-8192 16384}
PASSES=${PASSES:-1}
BOUNDARY=${BOUNDARY:-wrap}
# Other steps and borders than the default ones get a directory of their own, see OUT.
setup=${STEPS:+-${STEPS}steps}
[ "$BOUNDARY" = wrap ] || setup=$setup-$BOUNDARY

# The GPUs of a node are all of one model.
if ! gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1) || [ -z "$gpu" ]; then
    echo "compare.sbatch.sh: no GPU here; the job needs --gpus" >&2
    exit 1
fi
OUT=${OUT:-$ROOT/experiments-outputs/stencil-compare-$(echo "$gpu" | tr -cs 'A-Za-z0-9\n' '-')$setup}
BUILD=${TMPDIR:-/tmp}/stencil-build-${SLURM_JOB_ID:-$$}
mkdir -p "$OUT/parts" || exit 1

# The generator of the kernels is a part of the solver project, which is written in C++26.
if ! echo 'int main() {}' | "${CXX:-c++}" -std=c++26 -x c++ -fsyntax-only - 2> /dev/null; then
    echo "compare.sbatch.sh: ${CXX:-c++} is not a C++26 compiler; set CXX, or load one in STENCIL_ENV" >&2
    exit 1
fi

{
    echo "job ${SLURM_JOB_ID:-none} (restart ${SLURM_RESTART_COUNT:-0}) on $(hostname) at $(date -Is)"
    echo "GPU: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -n 1)"
    echo "CPU: $(grep -m 1 'model name' /proc/cpuinfo | cut -d: -f2-)"
    echo "CUDA: $("${CUDACXX:-nvcc}" --version 2> /dev/null | grep -i release)"
    echo "C++: $("${CXX:-c++}" --version | head -n 1), $(cmake --version | head -n 1)"
    echo "source: $(git rev-parse HEAD 2> /dev/null) $(git status --porcelain 2> /dev/null | grep -q . && echo '(with local changes)')"
    echo "rules: $RULES; sizes: $SIZES; steps: ${STEPS:-by size}; border: $BOUNDARY; passes: $PASSES; Cellato: ${CELLATO:-no}"
    echo
} | tee -a "$OUT/environment.txt"

echo "Building in $BUILD ..."
if ! { cmake -S "$ROOT" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DSTENCIL_ENABLE_CUDA=ON \
           -DCMAKE_CUDA_ARCHITECTURES=native &&
       cmake --build "$BUILD" -j "${SLURM_CPUS_ON_NODE:-$(nproc)}"; } > "$OUT/build.log" 2>&1; then
    tail -n 40 "$OUT/build.log"
    echo "compare.sbatch.sh: the build failed, see $OUT/build.log" >&2
    exit 1
fi
# Every GPU implementation against the rules, on this GPU.
if ! ctest --test-dir "$BUILD" --output-on-failure > "$OUT/tests.log" 2>&1; then
    tail -n 40 "$OUT/tests.log"
    echo "compare.sbatch.sh: the tests failed, see $OUT/tests.log" >&2
    exit 1
fi
tail -n 3 "$OUT/tests.log"
# The instruction counts of the Life kernels of this build, which Slurm removes after the job.
life_kernels=('cuda-temporal*:gol/*' 'cuda-temporal*:handwritten/*' 'cuda-tile*:gol/*' 'cuda-tile*:handwritten/*'
              'cuda-rowtile*:gol/*' 'cuda-rowtile*:handwritten/*')
if ! { python3 scripts/sass_counts.py --build "$BUILD" "${life_kernels[@]}" cuda-fujita64 &&
       echo && python3 scripts/sass_counts.py --build "$BUILD" --per-64-cells "${life_kernels[@]}"; } \
         > "$OUT/sass-counts.txt" 2>&1; then
    echo "compare.sbatch.sh: counting the instructions failed, see $OUT/sass-counts.txt" >&2
fi

# A rule and a grid size at a time, so that a job that is preempted loses only the one that it was measuring.
failed=0
for size in $SIZES; do
    for rule in $RULES; do
        part=$OUT/parts/$rule-$size
        if [ -s "$part.csv" ]; then
            echo "$rule, $size x $size: measured already"
            continue
        fi
        echo "$rule, $size x $size: $(date +%T)"
        if python3 scripts/compare.py --bench "$BUILD/stencil_bench" --rules "$rule" --sizes "$size" \
               --passes "$PASSES" --boundary "$BOUNDARY" ${STEPS:+--steps "$STEPS"} \
               ${CELLATO:+--cellato "$CELLATO"} --csv "$part.csv.part" > "$part.txt"; then
            mv "$part.csv.part" "$part.csv"
        else
            echo "compare.sbatch.sh: measuring $rule, $size x $size failed" >&2
            failed=$((failed + 1))
        fi
    done
done

# All the parts as one file of measurements, and its tables.
parts=("$OUT"/parts/*.csv)
if [ ! -s "${parts[0]}" ]; then
    echo "compare.sbatch.sh: nothing was measured" >&2
    exit 1
fi
{
    head -n 1 "${parts[0]}"
    for part in "${parts[@]}"; do
        tail -n +2 "$part"
    done
} > "$OUT/comparison.csv"
python3 scripts/compare.py --report "$OUT/comparison.csv" | tee "$OUT/report.txt"
echo
echo "The measurements are in $OUT/comparison.csv and their tables in $OUT/report.txt"
[ "$failed" -eq 0 ]
