#!/bin/bash
#PBS -A NBB
#PBS -q gpu
#PBS -b 1
#PBS -l elapstim_req=00:20:00
#PBS -T openmpi
#PBS -v NQSV_MPI_VER=5.0.10/gcc11.4.0-cuda13.0.2
#PBS -N gpusql_txn2
#PBS -j o
#
# txn_stm_v2: sweep the 3 variants (baseline, warp_combined, batched)
# across the same contention curve as v1.  The goal is to push past the
# 1.37 G commits/sec ceiling -- in particular warp_combined should give
# 32x at row=1 and stay competitive at low contention.
#
# Convention: qsub from repo root.

set -u
REPO_ROOT="${PBS_O_WORKDIR:?qsub from repo root}"
cd "$REPO_ROOT"
[ -f Makefile ] || { echo "ERR: no Makefile at $REPO_ROOT"; exit 2; }

if [ -f /work/0/NBB/shattori/CHFS-UM_DEV/standard_exp/pegasus/env.sh ]; then
    # shellcheck disable=SC1091
    source /work/0/NBB/shattori/CHFS-UM_DEV/standard_exp/pegasus/env.sh
fi

REQID=$(echo "${PBS_JOBID:-$(date +%s)}" | awk -F: '{print $NF}' | cut -d. -f1)
OUTD="results/txn_stm_v2_${REQID}"
mkdir -p "$OUTD"
LOG="$OUTD/stdout.log"
CSV="$OUTD/results.csv"
exec > >(tee "$LOG") 2>&1

echo "==== gpusql_txn2 REQID=$REQID  $(date) ===="
echo "host: $(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv | head -3
make 2>&1 | tail -5
BIN=build/txn/txn_stm_v2
[ -x "$BIN" ] || { echo "ERR: $BIN"; exit 2; }

# Sweep contention curve x 3 variants.
ROWS_SET=(1 8 64 512 4096 65536 1048576 16777216)
VARIANTS=(baseline warp_combined batched)

for variant in "${VARIANTS[@]}"; do
    for rows in "${ROWS_SET[@]}"; do
        # Adjust ops_per_thread by contention: at row=1 a thread only
        # commits rarely, so cut ops/thread to keep walls < 60s.
        opt=256
        if [ "$rows" -le 8 ];      then opt=64;   fi
        if [ "$rows" -le 1 ];      then opt=16;   fi
        echo
        echo "==== variant=$variant rows=$rows ops/thr=$opt ===="
        $BIN --variant $variant --rows $rows --ops-per-thread $opt \
            --label "${variant}_rows${rows}" --csv "$CSV"
    done
done

echo
echo "==== summary CSV ===="
cat "$CSV"
touch "$OUTD/COMPLETE"
echo "DONE $(date)"
