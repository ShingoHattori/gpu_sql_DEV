#!/bin/bash
#PBS -A NBB
#PBS -q gpu
#PBS -b 1
#PBS -l elapstim_req=00:15:00
#PBS -T openmpi
#PBS -v NQSV_MPI_VER=5.0.10/gcc11.4.0-cuda13.0.2
#PBS -N gpusql_q21cmp
#PBS -j o
#
# SSB Q2.1 GPU vs CPU 48-thread comparison.  Same algorithm, same data
# distributions, in-DRAM (CPU) vs in-HBM (GPU).  Used to anchor the
# "real workload speedup" number in REPORT.md.
# Convention: qsub from gpu_sql_DEV repo root.

set -u
REPO_ROOT="${PBS_O_WORKDIR:?qsub from repo root}"
cd "$REPO_ROOT"
[ -f Makefile ] || { echo "ERR: no Makefile at $REPO_ROOT"; exit 2; }

if [ -f /work/0/NBB/shattori/CHFS-UM_DEV/standard_exp/pegasus/env.sh ]; then
    source /work/0/NBB/shattori/CHFS-UM_DEV/standard_exp/pegasus/env.sh
fi

REQID=$(echo "${PBS_JOBID:-$(date +%s)}" | awk -F: '{print $NF}' | cut -d. -f1)
OUTD="results/ssb_q21_compare_${REQID}"
mkdir -p "$OUTD"
LOG="$OUTD/stdout.log"
CSV="$OUTD/results.csv"
exec > >(tee "$LOG") 2>&1

echo "==== gpusql_q21cmp REQID=$REQID  $(date) ===="
echo "host: $(hostname)"
grep -m1 'model name' /proc/cpuinfo
echo "online CPUs: $(nproc)"
make 2>&1 | tail -5

GPU_BIN=build/ssb/ssb_q21
CPU_BIN=build/cpu/ssb_q21_cpu
[ -x "$GPU_BIN" ] && [ -x "$CPU_BIN" ] || { echo "ERR: missing bins"; exit 2; }

for SF in 1 10 25; do
    echo
    echo "==== CPU 1-thread  SF=$SF ===="
    $CPU_BIN --sf $SF --threads 1  --csv "$CSV"
    echo
    echo "==== CPU 48-thread SF=$SF ===="
    $CPU_BIN --sf $SF --threads 48 --csv "$CSV"
    echo
    echo "==== GPU fast      SF=$SF ===="
    $GPU_BIN --mode fast --sf $SF  --csv "$CSV"
done

echo
echo "==== CSV ===="
cat "$CSV"
touch "$OUTD/COMPLETE"
echo "DONE $(date)"
