# Concept check: SQL transactions from inside a CUDA kernel

## TL;DR

CUDA exposes enough atomic + memory-ordering primitives to express
the **lower half of a transactional system** (atomic CAS for locks,
atomicAdd for counters, fences for ordering, cooperative groups for
barriers).  Hash joins are a natural fit and already production-grade
in HeavyDB / RAPIDS.  Full transaction semantics (BEGIN / COMMIT /
ROLLBACK with isolation) work for short read-write transactions but
**not for arbitrary contention** -- spinlock-based STM on GPU is
already a well-studied dead end at high write contention, because
the GPU SIMT model serialises diverging branches at the warp level.

What is feasible and interesting on H100:

1. **Hash join** (build-probe-materialise) at >100 GB/s on a 2 GiB
   table, where the materialise step uses `atomicAdd` to claim
   output slots from a shared cursor.  Production-shape today.
2. **Short read-write transactions** ("update row N if version == V")
   via `atomicCAS` on a per-row version counter -- viable up to
   medium contention; falls off a cliff above ~20% conflict rate.
3. **Software combining** (one thread per warp owns the atomic, the
   rest accumulate via shfl reductions) -- closes the gap with
   single-thread CPU at high contention.

What is *not* feasible:

- Long-running transactions with read sets (snapshot isolation needs
  a per-thread read-log; on H100 you have ~256 KB shared/SM -- enough
  for ~thousand records, not for OLTP-scale).
- Pessimistic locking with wait-die / wound-wait: GPU SIMT will
  livelock at the warp level when two threads in the same warp
  contend on different locks.
- Arbitrary join-then-aggregate pipelines from inside one kernel
  without going back to host -- the kernel-launch graph is the
  natural unit.

## CUDA atomic primitives (the building blocks)

### Per-memory-tier behaviour

| primitive | global mem | shared mem | register (warp) |
|:---|:---|:---|:---|
| `atomicAdd<T>` | hardware atomic at L2 (HBM3 banks)  | hardware atomic at shmem bank | use `__shfl_xor_sync` reduction |
| `atomicCAS<T>` | HBM3-level CAS, lat ~hundreds ns | shmem CAS, lat ~tens ns | n/a (no register CAS) |
| `atomicExch<T>` | as CAS but no compare phase | as CAS | n/a |
| `atomicMin/Max<T>` | hardware | hardware | shfl reduction |

Lat numbers ballpark only -- the microbench will pin them.

### `cuda::atomic_ref<T>` (CUDA 11.7+)

Type-safe wrapper around `atomicCAS` etc. via `<cuda/atomic>`.  Lets
you write C++20-style atomics directly on device pointers with
explicit memory ordering:

```cpp
cuda::atomic_ref<int32_t, cuda::thread_scope_device> ref(*ptr);
int32_t expected = ref.load(cuda::memory_order_acquire);
while (!ref.compare_exchange_weak(expected, expected + 1,
                                  cuda::memory_order_release,
                                  cuda::memory_order_acquire)) { /* spin */ }
```

Compiles to the same SASS as raw `atomicCAS` but the ordering hint
lets the compiler skip redundant fences.  Use this everywhere new.

### Memory scopes

| scope | who synchronises | use |
|:---|:---|:---|
| `thread_scope_thread` | within one thread (rare) | mostly for relaxed counters |
| `thread_scope_block` | within one block (CTA) | shared-memory atomics |
| `thread_scope_device` | within one GPU | typical global-memory atomic |
| `thread_scope_system` | across GPUs + host | rare, slow |

Picking the narrowest scope that fits removes fences.  A hot
per-block hash-table insert should use `thread_scope_block`.

### Memory fences

`__threadfence_block` / `__threadfence` / `__threadfence_system` --
issue when you need ordering without atomic.  Almost always wrapped
inside `cuda::atomic_ref::store/load` with explicit ordering, so
raw fences are rare in new code.

## Cooperative groups (the coordination layer)

### Thread block & warp

- `auto block = cooperative_groups::this_thread_block();`
- `block.sync();` -- equivalent to `__syncthreads()`, but composable.
- `coalesced_threads()` -- the active threads in a divergent path,
  useful for "first thread in this active mask does the atomic".

### Cluster group (SM90+, H100)

H100 added **thread block clusters**: up to 16 CTAs that share a
namespace called *distributed shared memory* (DSMEM).  Atomic ops
across DSMEM are roughly as cheap as same-CTA shmem atomics, an
order of magnitude faster than going through L2 / HBM3.  This is
the closest CUDA gets to "many small RPCs to a logical shared
table without the latency cost".

```cpp
auto cluster = cooperative_groups::this_cluster();
cluster.sync();   // barrier across all CTAs in the cluster
__cluster_size_t  csize = cluster.dim_blocks().x;
```

Cluster atomics are the lever that turns "GPU SQL ops are a research
toy" into "production-shape for tables that fit in cluster-DSMEM".
For our microbench: cluster size 8, DSMEM per cluster 1.6 MB on H100
-- a hash table with 64K bucket slots × 24 B = 1.5 MB fits comfortably.

### Cooperative kernel launch

`cudaLaunchKernel` with the cooperative-launch flag lets the entire
grid synchronise via `grid.sync()`.  Costs a kernel-wide barrier; OK
for join build->probe transitions but never inside the inner hash
loop.

## What DGEMM does internally (the trigger reference)

cuBLAS DGEMM on H100 uses two tricks worth replicating:

1. **Split-K reduction**.  Output tile C[i,j] is the sum of K/k_tile
   partial products.  Each partial is computed by a separate CTA;
   they then `atomicAdd` into the same C tile.  The atomic is on
   global memory but the CTA tile is small (typically 128x128 x
   sizeof(float) = 64 KB), so the contention is per-tile rather
   than per-element, and the L2 bandwidth absorbs it.

2. **Cluster-distributed shared memory accumulator** (H100 cluster
   shapes).  Within a cluster, the accumulator C tile lives in DSMEM
   and the cluster barrier (not L2 atomic) serialises writes.
   Saves L2 round-trips at the cost of restricting cluster size.

Pattern 1 is what we want to copy for "many small writes into a
shared output buffer" -- this is exactly the materialise phase of a
hash join.

Pattern 2 is what we want to copy for "many small writes into a
shared table whose footprint fits in DSMEM" -- this is the build
phase of a hash join, or the row-version table of an STM.

## SQL operators -> CUDA primitives mapping

| SQL op | natural CUDA shape |
|:---|:---|
| Selection (filter) | per-thread predicate + `atomicAdd` to a shared output cursor |
| Hash join build | warp-coalesced inserts via `atomicCAS` into open-addressing table in DSMEM (small table) or HBM (large) |
| Hash join probe | per-thread hash lookup + chain walk; output via `atomicAdd` on cursor |
| Aggregation (sum) | warp shfl reduction -> block reduction -> `atomicAdd` on global accumulator |
| Aggregation (group-by) | hash table with `atomicAdd` on value column per matched key |
| Sort | radix on DSMEM blocks, merge via cluster sync (or just call CUB) |
| Update row N if v == V | per-row `cuda::atomic_ref<version_t>::compare_exchange_strong` |

## Transaction primitives

### Pessimistic (lock-based)

DOA on GPU SIMT.  Lock acquisition by spinning on `atomicCAS` is
fine for ONE thread per warp, but if two threads in the SAME warp
need different locks the warp serialises and you livelock.  Even
without warp divergence, lock holders that cross a `__syncthreads`
boundary can deadlock with the scheduler.

The Maxwell/Pascal-era papers on GPU pessimistic locking all hit
this wall.  Skip.

### Optimistic (STM-style)

Workable for short transactions:

```
BEGIN:
  for each read row R:  rs[i] = R.version
  do reads / computes
COMMIT:
  fence release
  for each write row W:
    expected = W.version
    cuda::atomic_ref<version_t> ref(W.version);
    new_v = expected + 1
    if (!ref.compare_exchange_strong(expected, new_v))
      goto ABORT
    W.value = new_value          // visible only with version_t paired
  for each read row R:           // validate read set
    if (rs[i] != R.version) goto ABORT
  return OK
ABORT:
  reset writes
  retry
```

Issues:

- Read-set log size limits the read-set width to ~hundreds of rows
  per thread (256 KB shmem / 1024 threads / 8B = 32 rows; can grow
  with per-warp combining).
- High abort rate kills throughput at >20% write contention.
- Write-after-write ordering requires version + value paired;
  reading "new value but old version" is a real hazard.

Use case: index updates in a build-once-query-many table, where
writes are batched and reads dominate.

### Software combining (the secret weapon)

When contention on a single counter or single row is the bottleneck,
have one designated thread per warp own the atomic op; the rest
accumulate via `__shfl_*_sync` and submit one combined op:

```cpp
int my_delta = ...;
int warp_sum = __reduce_add_sync(0xffffffff, my_delta);
if (lane_id == 0) atomicAdd(&global_counter, warp_sum);
```

Drops effective contention by 32x (warp size).  Cluster-level
combining drops it another 8x on H100.

## Open questions the microbench will answer

1. atomicCAS contention curve on H100 HBM3 -- how many concurrent
   warps before throughput collapses?
2. cluster-DSMEM atomic latency vs global-memory atomic latency --
   the factor that decides whether a small hash table goes in DSMEM.
3. STM commit throughput vs contention -- is the 20% conflict cliff
   in the literature still where it is on H100?
4. Hash join end-to-end GB/s vs CPU baseline (DuckDB single-node).
5. Cost of a `grid.sync()` between hash-join build and probe phases.

(Each entry corresponds to a microbench + result note in `results/`.)

## pg-strom: what it already does, what it does NOT do

[pg-strom](https://github.com/heterodb/pg-strom) is a production PostgreSQL
extension (HeteroDB, MIT licence) that offloads to GPU:

- table scans with WHERE projection
- hash join (build + probe + materialise)
- aggregations (GROUP BY, SUM/COUNT/AVG)
- sort/merge for ORDER BY where the working set fits HBM

What it explicitly does **NOT** put on GPU:

- the **write path** (INSERT / UPDATE / DELETE).  All writes go through
  Postgres's row-store buffer pool and WAL on the CPU side; pg-strom
  only reads the resulting heap pages.
- the **transaction manager**.  BEGIN / COMMIT / ROLLBACK, MVCC version
  visibility checks, and lock acquisition stay on CPU.  pg-strom is a
  read-side accelerator.
- **inter-statement coordination**.  The GPU kernel ends, results come
  back to the Postgres executor, and the next statement starts cold.

So the cell that is still open and that this repo is exploring is:

> Can GPU kernels send mutation / lock / commit requests to a shared
> state structure (rows + version counters + locks) directly, without
> bouncing through the host on every operation?

The microbenches here are sized to answer the lower half of that
question -- atomic primitive throughput at H100-relevant contention --
and the hash join + STM benches are sized to answer "what does the
upper half look like at production GB/s".

If the STM commit throughput on H100 holds up at >100 M txn/s for
short transactions, that is a real gap pg-strom doesn't fill.

## References (the ones I'm actually drawing from)

- NVIDIA CUDA C++ Programming Guide, section "Atomic Functions".
- libcudacxx headers `<cuda/atomic>`, `<cuda/std/atomic>`.
- CUTLASS source under `cutlass/include/cute/atom/copy_atom.hpp`
  (this is where DGEMM's atomic accumulator pattern lives).
- Yan et al., "Yinyang K-Means", PPoPP'12 (warp-level combining).
- Gupta et al., "Software Transactional Memory for GPUs", PPoPP'17
  (where the 20% conflict cliff number comes from).
- HeavyDB's `QueryEngine/CudaMgr` -- production GPU hash join.
- Sioulas et al., "Hardware-conscious Hash-Joins on GPUs", ICDE'19
  (build/probe latency breakdown that the microbench targets).
