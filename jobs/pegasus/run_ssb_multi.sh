#!/bin/bash
#PBS -A NBB
#PBS -q gpu
#PBS -b 1
#PBS -l elapstim_req=00:30:00
#PBS -T openmpi
#PBS -v NQSV_MPI_VER=5.0.10/gcc11.4.0-cuda13.0.2
#PBS -N gpusql_multi
#PBS -j o
#
# SSB Q2.1/Q3.1/Q4.1 (GPU) + Q1.1/Q2.1/Q3.1/Q4.1 (DuckDB) on a single H100.
# Same dataset (in-process numpy gen with matching xorshift), same SF sweep.
# Convention: qsub from repo root.

set -u
REPO_ROOT="${PBS_O_WORKDIR:?qsub from repo root}"
cd "$REPO_ROOT"
[ -f Makefile ] || { echo "ERR: no Makefile at $REPO_ROOT"; exit 2; }

if [ -f /work/0/NBB/shattori/CHFS-UM_DEV/standard_exp/pegasus/env.sh ]; then
    source /work/0/NBB/shattori/CHFS-UM_DEV/standard_exp/pegasus/env.sh
fi
PY=/system/apps/ubuntu/20.04-202210/oneapi/2022.3.1/intelpython/latest/bin/python3

REQID=$(echo "${PBS_JOBID:-$(date +%s)}" | awk -F: '{print $NF}' | cut -d. -f1)
OUTD="results/ssb_multi_${REQID}"
mkdir -p "$OUTD"
LOG="$OUTD/stdout.log"
CSV="$OUTD/results.csv"
exec > >(tee "$LOG") 2>&1

echo "==== gpusql_multi REQID=$REQID  $(date) ===="
echo "host: $(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv | head -3
grep -m1 'model name' /proc/cpuinfo
make 2>&1 | tail -5
GPU=build/ssb/ssb_q_multi
[ -x "$GPU" ] || { echo "ERR: $GPU"; exit 2; }

for SF in 1 10 25; do
    for Q in q21 q31 q41; do
        echo
        echo "==== GPU $Q SF=$SF ===="
        $GPU --query $Q --sf $SF --csv "$CSV"
    done
    echo
    echo "==== DuckDB Q1.1/Q2.1/Q3.1/Q4.1 SF=$SF ===="
    "$PY" bench/duckdb_ssb.py --sf $SF \
        --query q11,q21,q31,q41 --csv "$CSV"
done

echo
echo "==== summary CSV ===="
cat "$CSV"
touch "$OUTD/COMPLETE"
echo "DONE $(date)"
