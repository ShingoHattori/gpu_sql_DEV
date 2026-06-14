#!/bin/bash
#PBS -A NBB
#PBS -q gpu
#PBS -b 1
#PBS -l elapstim_req=00:05:00
#PBS -T openmpi
#PBS -v NQSV_MPI_VER=5.0.10/gcc11.4.0-cuda13.0.2
#PBS -N gpusql_plots
#PBS -j o
#
# Render CSVs into PNGs.  No GPU work, just matplotlib.  Goes through
# the gpu queue because login-node analysis is forbidden by project rules.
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
# Pin python3 to the intelpython that has matplotlib (CSV-side analysis).
PY=/system/apps/ubuntu/20.04-202210/oneapi/2022.3.1/intelpython/latest/bin/python3

REQID=$(echo "${PBS_JOBID:-$(date +%s)}" | awk -F: '{print $NF}' | cut -d. -f1)
OUTD="results/plots_${REQID}"
mkdir -p "$OUTD"
LOG="$OUTD/stdout.log"
exec > >(tee "$LOG") 2>&1

echo "==== gpusql_plots REQID=$REQID  $(date) ===="
echo "host: $(hostname)"
echo "PY=$PY"
"$PY" -c "import matplotlib; print('matplotlib', matplotlib.__version__)"
"$PY" -c "import numpy; print('numpy', numpy.__version__)"

"$PY" bench/plots.py
echo
ls -la results/plots/
touch "$OUTD/COMPLETE"
echo "DONE $(date)"
