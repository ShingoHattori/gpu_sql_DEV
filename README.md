# gpu_sql_DEV

Concept-check / micro-bench / paper-quality study of **SQL-transaction-like
workloads driven from inside CUDA kernels**.

The trigger question:

> NVIDIA's DGEMM (cuBLAS) internally uses mutex-like coordination
> (split-K accumulation via atomicAdd, cluster-group barriers).  Can
> we go further and run actual SQL-transaction-style work -- hash
> joins, locked update/commit -- from the GPU itself, sending many
> small "requests" in parallel?

This repo is the experiment ground for that question on Pegasus H100.

## Layout (incremental; landed as commits)

| dir | purpose | status |
|:---|:---|:---|
| `docs/CONCEPT.md` | Survey: what GPU primitives map to what SQL ops | landed |
| `microbench/` | atomic primitive throughput / contention curves | landed |
| `hash/` | open-addressing hash table (build + probe) | tbd |
| `join/` | end-to-end hash-join with materialised output | tbd |
| `txn/` | STM-style BEGIN / COMMIT / ROLLBACK on GPU | tbd |
| `jobs/` | Pegasus PBS launchers | tbd |
| `results/` | per-experiment data dumps | tbd |

## Build

```
make             # builds all *.cu under microbench/, hash/, join/, txn/
make clean
```

Targets H100 (sm_90a) by default; override with `make CUDA_ARCH=80` etc.

## Run

GPU node only.  Launcher under `jobs/` (Pegasus NQSV) wraps each
benchmark with a single-node GPU job.

## Notes

- Hardware: Pegasus H100 (80 GB HBM3, NVLink 4 within node).
- CUDA: 13.0.88 / nvcc r13.0.
- Not affiliated with the CHFS-UM_DEV experiment series; separate repo
  intentionally to keep history clean for possible publication.
