#!/bin/bash
#PBS -A NBB
#PBS -q gpu
#PBS -b 1
#PBS -l elapstim_req=00:30:00
#PBS -T openmpi
#PBS -v NQSV_MPI_VER=5.0.10/gcc11.4.0-cuda13.0.2
#PBS -N gpusql_ssb11v2
#PBS -j o
#
# Fixed SSB Q1.1 sweep:
#   - DRAM tier now actually OpenMP-parallel (-Xcompiler -fopenmp landed)
#   - CHFS tier has --chfs-mode {gpu-direct, host-bounce, concurrent}
#     so we can both verify correctness (host-bounce) and measure
#     concurrent_pread (fix #1 from CHFS_SLOWNESS_NOTES).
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
OUTD="results/ssb_q11_v2_${REQID}"
mkdir -p "$OUTD"
LOG="$OUTD/stdout.log"
CSV="$OUTD/results.csv"
exec > >(tee "$LOG") 2>&1

echo "==== gpusql_ssb11v2 REQID=$REQID  $(date) ===="
echo "host: $(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv | head -3
make 2>&1 | tail -5
GEN=build/ssb/ssb_gen
Q11=build/ssb/ssb_q11
[ -x "$GEN" ] && [ -x "$Q11" ] || { echo "ERR: binaries missing"; exit 2; }

SF=${SF:-10}
NVME_PREFIX=/scr/$USER/ssb_q11v2_${REQID}
LUSTRE_PREFIX=$REPO_ROOT/$OUTD/lustre_ssb
CHFS_PREFIX=/ssb_q11v2_${REQID}/ssb

cleanup() {
    rm -rf "${NVME_PREFIX}".* 2>/dev/null || true
    rm -rf "${LUSTRE_PREFIX}".* 2>/dev/null || true
    if [ "${CHFS_STARTED:-0}" = "1" ]; then
        chfsctl -h "$HOSTFILE" -M stop 2>/dev/null || true
        chfsctl -h "$HOSTFILE" kill   2>/dev/null || true
        rm -rf /pmem/$USER/chfs-ssb-* 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

echo
echo "==== gen dataset to Lustre ===="
time $GEN --sf $SF --out-prefix "$LUSTRE_PREFIX"

echo
echo "==== copy to NVMe /scr ===="
mkdir -p "$(dirname $NVME_PREFIX)"
LUSTRE_BASE=$(basename "$LUSTRE_PREFIX")
NVME_BASE=$(basename "$NVME_PREFIX")
time cp "${LUSTRE_PREFIX}".* "$(dirname $NVME_PREFIX)"/
for f in "$(dirname $NVME_PREFIX)"/"$LUSTRE_BASE".*; do
    nf="$(dirname $f)/$(basename "$f" | sed "s/^${LUSTRE_BASE}/${NVME_BASE}/")"
    mv "$f" "$nf"
done

echo
echo "==== spin up chfsd ===="
HOSTFILE="$OUTD/hosts"; sort -u "$PBS_NODEFILE" > "$HOSTFILE"
pkill -9 chfsd 2>/dev/null || true
rm -rf /pmem/$USER/chfs-ssb-* 2>/dev/null || true
mkdir -p /pmem/$USER 2>/dev/null || true
export CHFS_RPC_TIMEOUT_MSEC=0 CHFS_GPU_DIRECT=1 CHFS_BUF_SIZE=0
eval "$(chfsctl -h "$HOSTFILE" -p verbs -c /pmem/$USER/chfs-ssb-$REQID \
                -L "$OUTD/chfs-log" -s $((8*1024*1024*1024)) \
                -O '-H 0 -T 16' -M start)"
CHFS_AVAILABLE=0
if [ -n "${CHFS_SERVER:-}" ]; then
    CHFS_STARTED=1
    echo "[chfs] CHFS_SERVER=$CHFS_SERVER"
    echo
    echo "==== stage to chfs ===="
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
        buf = f.read()
    ba = (ctypes.c_ubyte * n).from_buffer_copy(buf)
    chfs.pwrite(fd, ctypes.addressof(ba), n, 0)
    chfs.close(fd)
    print(f"[chfs-stage] {dst} <- {src} ({n} bytes)")
LUSTRE_PREFIX = "$LUSTRE_PREFIX"
CHFS_PREFIX   = "$CHFS_PREFIX"
for suffix in (".DATE.datekey.bin",".DATE.year.bin",
               ".LINEORDER.orderdate.bin",".LINEORDER.quantity.bin",
               ".LINEORDER.extendedprice.bin",".LINEORDER.discount.bin"):
    upload(LUSTRE_PREFIX + suffix, CHFS_PREFIX + suffix)
chfs.term()
print("CHFS staging OK")
PY
    if [ $? -eq 0 ]; then CHFS_AVAILABLE=1; fi
fi

run() {
    local tier=$1 label=$2 extra=$3
    echo
    echo "==== Q1.1 tier=$tier label=$label $extra ===="
    $Q11 --tier $tier --sf $SF --label "$label" --csv "$CSV" $extra
}

run hbm    hbm                ""
run dram   dram_omp           ""
run nvme   nvme               "--prefix $NVME_PREFIX"
run lustre lustre             "--prefix $LUSTRE_PREFIX"
if [ "${CHFS_AVAILABLE:-0}" = "1" ]; then
    run chfs chfs_host_bounce         "--prefix $CHFS_PREFIX --chfs-mode host-bounce"
    run chfs chfs_concurrent_8x64MiB  "--prefix $CHFS_PREFIX --chfs-mode concurrent --chfs-conc 8 --chfs-chunk-mib 64"
    run chfs chfs_concurrent_16x32MiB "--prefix $CHFS_PREFIX --chfs-mode concurrent --chfs-conc 16 --chfs-chunk-mib 32"
    run chfs chfs_gpu_direct          "--prefix $CHFS_PREFIX --chfs-mode gpu-direct"
fi

echo
echo "==== summary CSV ===="
cat "$CSV"
touch "$OUTD/COMPLETE"
echo "DONE $(date)"
