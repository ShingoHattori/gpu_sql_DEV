#!/bin/bash
#PBS -A NBB
#PBS -q gpu
#PBS -b 1
#PBS -l elapstim_req=00:15:00
#PBS -T openmpi
#PBS -v NQSV_MPI_VER=5.0.10/gcc11.4.0-cuda13.0.2
#PBS -N gpusql_atomic
#PBS -j o
#
# gpu_sql_DEV atomic_throughput micro-bench, single H100, 15 min cap.
# Loads CUDA env, rebuilds (cheap) so the running CUDA matches the
# kernel, then runs the bench across a small contention sweep.
#
# Results land in results/microbench_$REQID/:
#   stdout.log     pretty table per cfg
#   results.csv    machine-parsed table (all cfgs in one file)
#
# Submit:
#   qsub jobs/pegasus/run_microbench.sh

set -u
# Convention: qsub from the repo root.  NQSV stages job scripts into
# /var/opt/nec/nqsv/jsv/, so BASH_SOURCE self-locate is unusable
# (842136 hit this); PBS_O_WORKDIR is the only reliable anchor.
#
#   cd ~/work/gpu_sql_DEV
#   qsub jobs/pegasus/run_microbench.sh
#
REPO_ROOT="${PBS_O_WORKDIR:?qsub from repo root: 'cd <repo>; qsub jobs/pegasus/run_microbench.sh'}"
cd "$REPO_ROOT"
# Sanity: the Makefile is the canary that we're at the right cwd.
if [ ! -f Makefile ]; then
    echo "ERR: no Makefile at $REPO_ROOT -- did you qsub from the repo root?"
    exit 2
fi
echo "[launcher] repo_root=$REPO_ROOT"

# Pegasus CUDA + Open MPI env (reuse CHFS-UM_DEV's helper since gpu_sql_DEV
# does not yet have its own).
if [ -f /work/0/NBB/shattori/CHFS-UM_DEV/standard_exp/pegasus/env.sh ]; then
    # shellcheck disable=SC1091
    source /work/0/NBB/shattori/CHFS-UM_DEV/standard_exp/pegasus/env.sh
fi

REQID=$(echo "${PBS_JOBID:-$(date +%s)}" | awk -F: '{print $NF}' | cut -d. -f1)
OUTD="results/microbench_${REQID}"
mkdir -p "$OUTD"
LOG="$OUTD/stdout.log"
CSV="$OUTD/results.csv"

exec > >(tee "$LOG") 2>&1

echo "==== gpusql_atomic REQID=$REQID  $(date) ===="
echo "PBS_O_WORKDIR=$PBS_O_WORKDIR  pwd=$(pwd)"
echo "host: $(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv | head -3
echo
which nvcc
nvcc --version | tail -2
echo

echo "==== rebuild on compute node (validates CUDA env match) ===="
make clean
make 2>&1 | tail -5
BIN=build/microbench/atomic_throughput
[ -x "$BIN" ] || { echo "ERR: $BIN not built"; exit 2; }
echo

# Run a small contention sweep so we can plot ops/sec vs contention.
declare -a CONFIGS=(
    "default                    ; --csv $CSV"
    "ops=4096                    ; --ops 4096 --csv $CSV"
    "shards=64                   ; --shards 64 --csv $CSV"
    "shards=1                    ; --shards 1 --csv $CSV"
    "hash 2^20 (1M slots)        ; --hash-log2 20 --csv $CSV"
    "tpb=512                     ; --threads 512 --csv $CSV"
    "blocks=64 tpb=256           ; --blocks 64 --threads 256 --csv $CSV"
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
[ -f "$CSV" ] && wc -l "$CSV" && head -2 "$CSV"

touch "$OUTD/COMPLETE"
echo "DONE $(date)"
