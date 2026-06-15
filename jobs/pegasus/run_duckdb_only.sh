#!/bin/bash
#PBS -A NBB
#PBS -q gpu
#PBS -b 1
#PBS -l elapstim_req=00:30:00
#PBS -T openmpi
#PBS -v NQSV_MPI_VER=5.0.10/gcc11.4.0-cuda13.0.2
#PBS -N gpusql_duck
#PBS -j o
#
# DuckDB-only SSB run after the threads-pragma fix.  Same data, same
# query set, same SF sweep as the GPU side so the two CSVs can be merged.

set -u
REPO_ROOT="${PBS_O_WORKDIR:?qsub from repo root}"
cd "$REPO_ROOT"

if [ -f /work/0/NBB/shattori/CHFS-UM_DEV/standard_exp/pegasus/env.sh ]; then
    source /work/0/NBB/shattori/CHFS-UM_DEV/standard_exp/pegasus/env.sh
fi
PY=/system/apps/ubuntu/20.04-202210/oneapi/2022.3.1/intelpython/latest/bin/python3

REQID=$(echo "${PBS_JOBID:-$(date +%s)}" | awk -F: '{print $NF}' | cut -d. -f1)
OUTD="results/duckdb_${REQID}"
mkdir -p "$OUTD"
LOG="$OUTD/stdout.log"
CSV="$OUTD/results.csv"
exec > >(tee "$LOG") 2>&1

echo "==== gpusql_duck REQID=$REQID  $(date) ===="
echo "host: $(hostname)"
grep -m1 'model name' /proc/cpuinfo
echo "online CPUs: $(nproc)"
"$PY" -c "import duckdb; print('duckdb', duckdb.__version__)"

for SF in 1 10 25; do
    echo
    echo "==== DuckDB threads=1  SF=$SF ===="
    "$PY" bench/duckdb_ssb.py --sf $SF --threads 1 \
        --query q11,q21,q31,q41 --csv "$CSV"
    echo
    echo "==== DuckDB threads=48 SF=$SF ===="
    "$PY" bench/duckdb_ssb.py --sf $SF --threads 48 \
        --query q11,q21,q31,q41 --csv "$CSV"
done

echo
echo "==== summary CSV ===="
cat "$CSV"
touch "$OUTD/COMPLETE"
echo "DONE $(date)"
