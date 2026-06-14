#!/bin/bash
#PBS -A NBB
#PBS -q gpu
#PBS -b 1
#PBS -l elapstim_req=00:20:00
#PBS -T openmpi
#PBS -v NQSV_MPI_VER=5.0.10/gcc11.4.0-cuda13.0.2
#PBS -N gpusql_hjcpu
#PBS -j o
#
# CPU baseline for hash_join: same workload shape as run_hash_join.sh,
# same open-addressing HT, std::atomic CAS, OpenMP parallel.
# Pegasus gpu node CPUs (whatever ships per node) so the numbers are
# comparable with the GPU run on the same fabric.  Pure in-memory.
#
# Convention: qsub from gpu_sql_DEV repo root.

set -u
REPO_ROOT="${PBS_O_WORKDIR:?qsub from repo root}"
cd "$REPO_ROOT"
[ -f Makefile ] || { echo "ERR: no Makefile at $REPO_ROOT"; exit 2; }

if [ -f /work/0/NBB/shattori/CHFS-UM_DEV/standard_exp/pegasus/env.sh ]; then
    # shellcheck disable=SC1091
    source /work/0/NBB/shattori/CHFS-UM_DEV/standard_exp/pegasus/env.sh
fi

REQID=$(echo "${PBS_JOBID:-$(date +%s)}" | awk -F: '{print $NF}' | cut -d. -f1)
OUTD="results/hash_join_cpu_${REQID}"
mkdir -p "$OUTD"
LOG="$OUTD/stdout.log"
CSV="$OUTD/results.csv"
exec > >(tee "$LOG") 2>&1

echo "==== gpusql_hjcpu REQID=$REQID  $(date) ===="
echo "host: $(hostname)"
echo
echo "==== cpuinfo (model + count) ===="
grep -m1 'model name' /proc/cpuinfo
echo "online CPUs: $(nproc)"
echo
make 2>&1 | tail -5
BIN=build/cpu/hash_join_cpu
[ -x "$BIN" ] || { echo "ERR: $BIN not built"; exit 2; }
echo

# Mirror the GPU sweep so the two CSVs line up.
declare -a CONFIGS=(
    "1thr small  build=1M probe=4M match=50  ; --build-rows $((1<<20)) --probe-rows $((1<<22)) --match-pct 50 --threads 1 --csv $CSV"
    "1thr med    build=4M probe=16M match=50 ; --build-rows $((1<<22)) --probe-rows $((1<<24)) --match-pct 50 --threads 1 --csv $CSV"
    "1thr large  build=16M probe=64M match=50; --build-rows $((1<<24)) --probe-rows $((1<<26)) --match-pct 50 --threads 1 --csv $CSV"
    "allthr small  build=1M probe=4M match=50  ; --build-rows $((1<<20)) --probe-rows $((1<<22)) --match-pct 50 --csv $CSV"
    "allthr med    build=4M probe=16M match=50 ; --build-rows $((1<<22)) --probe-rows $((1<<24)) --match-pct 50 --csv $CSV"
    "allthr large  build=16M probe=64M match=50; --build-rows $((1<<24)) --probe-rows $((1<<26)) --match-pct 50 --csv $CSV"
    "allthr match=10%                        ; --build-rows $((1<<22)) --probe-rows $((1<<24)) --match-pct 10 --csv $CSV"
    "allthr match=90%                        ; --build-rows $((1<<22)) --probe-rows $((1<<24)) --match-pct 90 --csv $CSV"
)

for entry in "${CONFIGS[@]}"; do
    name="${entry%%;*}"
    args="${entry#*;}"
    echo
    echo "==== CFG: $name ===="
    # shellcheck disable=SC2086
    $BIN $args
done

echo
echo "==== summary CSV: $CSV ===="
[ -f "$CSV" ] && wc -l "$CSV"
touch "$OUTD/COMPLETE"
echo "DONE $(date)"
