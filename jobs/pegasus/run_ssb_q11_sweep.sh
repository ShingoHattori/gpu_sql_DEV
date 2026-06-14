#!/bin/bash
#PBS -A NBB
#PBS -q gpu
#PBS -b 1
#PBS -l elapstim_req=00:30:00
#PBS -T openmpi
#PBS -v NQSV_MPI_VER=5.0.10/gcc11.4.0-cuda13.0.2
#PBS -N gpusql_ssb11
#PBS -j o
#
# SSB Q1.1 across 5 storage tiers on a single H100:
#   hbm    (gen on GPU, no transfer)
#   dram   (gen on host, cudaMemcpy)
#   nvme   (POSIX read from /scr/$USER/<prefix>, cudaMemcpy)
#   lustre (POSIX read from /work/.../<prefix>, cudaMemcpy)
#   chfs   (chfs_pread direct into HBM via CHFS_GPU_DIRECT=1)
#
# We pre-generate the dataset to Lustre, copy to /scr (NVMe), and copy
# to a chfsd ring spun up just for this job.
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
OUTD="results/ssb_q11_${REQID}"
mkdir -p "$OUTD"
LOG="$OUTD/stdout.log"
CSV="$OUTD/results.csv"
exec > >(tee "$LOG") 2>&1

echo "==== gpusql_ssb11 REQID=$REQID  $(date) ===="
echo "host: $(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv | head -3
echo
make 2>&1 | tail -5
GEN=build/ssb/ssb_gen
Q11=build/ssb/ssb_q11
[ -x "$GEN" ] || { echo "ERR: $GEN"; exit 2; }
[ -x "$Q11" ] || { echo "ERR: $Q11"; exit 2; }
echo

SF=${SF:-10}            # SF=10 -> ~60 M LINEORDER rows, ~720 MB cols
echo "SCALE FACTOR = $SF (LINEORDER ~ $(awk "BEGIN{print 6000000*$SF}") rows)"

# ---- locations ----------------------------------------------------------
NVME_PREFIX=/scr/$USER/ssb_q11_${REQID}
LUSTRE_PREFIX=$REPO_ROOT/results/ssb_q11_${REQID}/lustre_ssb
CHFS_PREFIX=/ssb_q11_${REQID}/ssb       # logical chfs path

mkdir -p "$(dirname $NVME_PREFIX)" 2>/dev/null || true
mkdir -p "$(dirname $LUSTRE_PREFIX)" 2>/dev/null || true

cleanup() {
    rm -rf "${NVME_PREFIX}".* 2>/dev/null || true
    rm -rf "${LUSTRE_PREFIX}".* 2>/dev/null || true
    if [ "${CHFS_STARTED:-0}" = "1" ]; then
        chfsctl -h "$HOSTFILE" -M stop 2>/dev/null || true
        chfsctl -h "$HOSTFILE" kill   2>/dev/null || true
        rm -rf /pmem/$USER/chfs-ssb-$REQID 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

# ---- generate dataset to Lustre once ------------------------------------
echo
echo "==== gen dataset to Lustre (one-shot) ===="
time $GEN --sf $SF --out-prefix "$LUSTRE_PREFIX"
ls -l "${LUSTRE_PREFIX}".* | awk '{print $5, $NF}'

# ---- copy to NVMe ------------------------------------------------------
echo
echo "==== copy to NVMe /scr ===="
mkdir -p "$(dirname $NVME_PREFIX)"
time cp "${LUSTRE_PREFIX}".* "$(dirname $NVME_PREFIX)"/  # cp preserves basenames
# Rename: cp left them under (dirname $NVME_PREFIX) with the lustre basenames.
LUSTRE_BASE=$(basename "$LUSTRE_PREFIX")
NVME_BASE=$(basename "$NVME_PREFIX")
for f in "$(dirname $NVME_PREFIX)"/"$LUSTRE_BASE".*; do
    nf="$(dirname $f)/$(basename "$f" | sed "s/^${LUSTRE_BASE}/${NVME_BASE}/")"
    mv "$f" "$nf"
done
ls -l "${NVME_PREFIX}".* | awk '{print $5, $NF}'

# ---- spin up chfsd + stage there -------------------------------------
echo
echo "==== spin up chfsd for the chfs tier ===="
HOSTFILE="$OUTD/hosts"; sort -u "$PBS_NODEFILE" > "$HOSTFILE"
pkill -9 chfsd 2>/dev/null || true
rm -rf /pmem/$USER/chfs-ssb-* 2>/dev/null || true
mkdir -p /pmem/$USER 2>/dev/null || true
export CHFS_RPC_TIMEOUT_MSEC=0 CHFS_GPU_DIRECT=1 CHFS_BUF_SIZE=0
eval "$(chfsctl -h "$HOSTFILE" -p verbs -c /pmem/$USER/chfs-ssb-$REQID \
                -L "$OUTD/chfs-log" -s $((8*1024*1024*1024)) \
                -O '-H 0 -T 16' -M start)"
if [ -z "${CHFS_SERVER:-}" ]; then
    echo "WARN: chfsd ring did not start; skipping chfs tier"
    CHFS_AVAILABLE=0
else
    CHFS_STARTED=1
    echo "[chfs] CHFS_SERVER=$CHFS_SERVER"
    # mkdir + copy via chfuse mount or simple chfs_write -- we use a small
    # helper: cp the Lustre files into the chfs namespace using a chfs_cp
    # client.  In lieu of that we use cp via /tmp/chfs FUSE if available;
    # otherwise we use the python chfs_bind to write the files.
    CHFS_AVAILABLE=1
    echo "==== stage to chfs via python chfs_bind ===="
    python3 - <<PY
import os, sys, ctypes
sys.path.insert(0, "/work/0/NBB/shattori/CHFS-UM_DEV/pegasus/llm/python")
import chfs_bind as chfs
chfs.init()
try: chfs.set_bulk_cache(True)
except: pass
def upload(src, dst, chunk_mib=128):
    n = os.path.getsize(src)
    fd = chfs.create(dst, chunk_mib * 1024 * 1024)
    with open(src, "rb") as f:
        # Read whole file into host buffer, write via pwrite.
        buf = f.read()
    ba = (ctypes.c_ubyte * n).from_buffer_copy(buf)
    chfs.pwrite(fd, ctypes.addressof(ba), n, 0)
    chfs.close(fd)
    print(f"[chfs-stage] {dst} <- {src} ({n} bytes)")
LUSTRE_PREFIX = "$LUSTRE_PREFIX"
CHFS_PREFIX   = "$CHFS_PREFIX"
import os
for suffix in (".DATE.datekey.bin",".DATE.year.bin",
               ".LINEORDER.orderdate.bin",".LINEORDER.quantity.bin",
               ".LINEORDER.extendedprice.bin",".LINEORDER.discount.bin"):
    upload(LUSTRE_PREFIX + suffix, CHFS_PREFIX + suffix)
chfs.term()
print("CHFS staging OK")
PY
    if [ $? -ne 0 ]; then
        echo "WARN: chfs staging failed; skipping chfs tier"
        CHFS_AVAILABLE=0
    fi
fi

# ---- sweep tiers ------------------------------------------------------
run_tier() {
    local tier=$1
    local extra=$2
    echo
    echo "==== Q1.1 tier=$tier $extra ===="
    $Q11 --tier $tier --sf $SF --csv "$CSV" $extra
}

run_tier hbm    ""
run_tier dram   ""
run_tier nvme   "--prefix $NVME_PREFIX"
run_tier lustre "--prefix $LUSTRE_PREFIX"
if [ "${CHFS_AVAILABLE:-0}" = "1" ]; then
    run_tier chfs   "--prefix $CHFS_PREFIX"
else
    echo "(skipping chfs tier)"
fi

echo
echo "==== summary CSV: $CSV ===="
[ -f "$CSV" ] && cat "$CSV"
touch "$OUTD/COMPLETE"
echo "DONE $(date)"
