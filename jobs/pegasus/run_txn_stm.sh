#!/bin/bash
#PBS -A NBB
#PBS -q gpu
#PBS -b 1
#PBS -l elapstim_req=00:15:00
#PBS -T openmpi
#PBS -v NQSV_MPI_VER=5.0.10/gcc11.4.0-cuda13.0.2
#PBS -N gpusql_txn
#PBS -j o
#
# STM commit/abort bench.  Single H100, contention sweep via rows count.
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
OUTD="results/txn_stm_${REQID}"
mkdir -p "$OUTD"
LOG="$OUTD/stdout.log"
CSV="$OUTD/results.csv"
exec > >(tee "$LOG") 2>&1

echo "==== gpusql_txn REQID=$REQID  $(date) ===="
echo "host: $(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv | head -3
echo
make 2>&1 | tail -5
BIN=build/txn/txn_stm
[ -x "$BIN" ] || { echo "ERR: $BIN not built"; exit 2; }
echo

# Contention sweep: rows from 1 (all collide) to 16M (no collide).
# Total threads default = SMs * 32 * 256 (~hundreds of thousands).
declare -a CONFIGS=(
    "rows=1 (max contention)     ; --rows 1 --ops-per-thread 256 --csv $CSV"
    "rows=8                      ; --rows 8 --ops-per-thread 256 --csv $CSV"
    "rows=64                     ; --rows 64 --ops-per-thread 256 --csv $CSV"
    "rows=512                    ; --rows 512 --ops-per-thread 256 --csv $CSV"
    "rows=4K                     ; --rows 4096 --ops-per-thread 256 --csv $CSV"
    "rows=64K                    ; --rows 65536 --ops-per-thread 256 --csv $CSV"
    "rows=1M                     ; --rows $((1<<20)) --ops-per-thread 256 --csv $CSV"
    "rows=16M (no contention)    ; --rows $((1<<24)) --ops-per-thread 256 --csv $CSV"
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
