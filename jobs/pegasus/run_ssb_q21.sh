#!/bin/bash
#PBS -A NBB
#PBS -q gpu
#PBS -b 1
#PBS -l elapstim_req=00:15:00
#PBS -T openmpi
#PBS -v NQSV_MPI_VER=5.0.10/gcc11.4.0-cuda13.0.2
#PBS -N gpusql_q21
#PBS -j o
#
# SSB Q2.1 (4-table join + group by) -- naive vs fast.
# Convention: qsub from gpu_sql_DEV repo root.

set -u
REPO_ROOT="${PBS_O_WORKDIR:?qsub from repo root}"
cd "$REPO_ROOT"
[ -f Makefile ] || { echo "ERR: no Makefile at $REPO_ROOT"; exit 2; }

if [ -f /work/0/NBB/shattori/CHFS-UM_DEV/standard_exp/pegasus/env.sh ]; then
    source /work/0/NBB/shattori/CHFS-UM_DEV/standard_exp/pegasus/env.sh
fi

REQID=$(echo "${PBS_JOBID:-$(date +%s)}" | awk -F: '{print $NF}' | cut -d. -f1)
OUTD="results/ssb_q21_${REQID}"
mkdir -p "$OUTD"
LOG="$OUTD/stdout.log"
CSV="$OUTD/results.csv"
exec > >(tee "$LOG") 2>&1

echo "==== gpusql_q21 REQID=$REQID  $(date) ===="
echo "host: $(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv | head -3
make 2>&1 | tail -5
BIN=build/ssb/ssb_q21
[ -x "$BIN" ] || { echo "ERR: $BIN"; exit 2; }

# Sweep SF x mode.  Same data shape across modes so the diff is purely
# the optimisation choice (block-shmem accumulator + unrolled probe loops).
for SF in 1 10 25; do
    for MODE in naive fast; do
        echo
        echo "==== Q2.1 SF=$SF mode=$MODE ===="
        $BIN --mode $MODE --sf $SF --csv "$CSV"
    done
done

echo
echo "==== CSV ===="
cat "$CSV"
touch "$OUTD/COMPLETE"
echo "DONE $(date)"
