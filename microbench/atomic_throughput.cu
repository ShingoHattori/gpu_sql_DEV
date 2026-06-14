// atomic_throughput.cu -- micro-benchmark of the CUDA atomic primitives
// that GPU-side SQL transactions are built on.  Single-binary harness;
// prints ops/sec for each test so we can answer "is this feasible at
// all" + "where does the contention curve break" on H100.
//
// Tests:
//   1. atomicAdd contention on ONE global counter (worst-case singleton)
//   2. atomicAdd on N sharded counters (cuts contention by N)
//   3. warp-combined atomicAdd (one atomic per warp; 32x fewer ops)
//   4. atomicCAS spinlock acquire-then-release on ONE global lock
//   5. atomicCAS spinlock on N sharded locks (sanity)
//   6. open-addressing hash insert (atomicCAS slot claim + value store)
//
// Each kernel runs OPS_PER_THREAD operations from each launched thread,
// then we divide the wall-clock by the total ops to get ns/op and the
// effective ops/sec.  Wall measured with cudaEvent.
//
// Build:  see ../Makefile (sm_90a, -O3)
// Run:    ./atomic_throughput [--threads N] [--blocks N] [--ops N]
//
// Output: pretty table to stdout + CSV row appended to --csv (if set).

#include <cuda_runtime.h>
#include <cuda/atomic>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------

#define CK(expr) do {                                                          \
    cudaError_t _e = (expr);                                                   \
    if (_e != cudaSuccess) {                                                   \
        std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n",                   \
                     cudaGetErrorName(_e), __FILE__, __LINE__,                 \
                     cudaGetErrorString(_e));                                  \
        std::exit(1);                                                          \
    }                                                                          \
} while (0)

// ---------------------------------------------------------------------------
// Kernels

// 1. atomicAdd on a single global counter.  Pathological contention.
__global__ void k_atomic_add_single(unsigned long long* __restrict__ counter,
                                    int ops_per_thread)
{
    for (int i = 0; i < ops_per_thread; ++i) {
        atomicAdd(counter, 1ull);
    }
}

// 2. atomicAdd on a small array of counters; thread i hashes to i % N.
//   "sharded counter" pattern that almost every GPU-side counter uses.
__global__ void k_atomic_add_sharded(unsigned long long* __restrict__ counters,
                                     int num_counters,
                                     int ops_per_thread)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int slot = tid % num_counters;
    for (int i = 0; i < ops_per_thread; ++i) {
        atomicAdd(&counters[slot], 1ull);
    }
}

// 3. Warp-combined atomicAdd.  Each thread has a value; warp sums via
//    shfl_down and the warp leader does ONE atomic.  Cuts ops by 32x.
__global__ void k_atomic_add_warp_combined(
    unsigned long long* __restrict__ counter,
    int ops_per_thread)
{
    int lane = threadIdx.x & 31;
    for (int i = 0; i < ops_per_thread; ++i) {
        unsigned long long my_val = 1;
        // Sum across all 32 lanes via shfl reduction.
        for (int off = 16; off > 0; off >>= 1) {
            my_val += __shfl_down_sync(0xffffffff, my_val, off);
        }
        if (lane == 0) {
            atomicAdd(counter, my_val);
        }
    }
}

// 4. CAS-based spinlock on ONE global lock.  Each op:
//    acquire (spin on atomicCAS), then release (atomicExch back to 0).
//    Worst-case for any STM-style commit protocol.
__global__ void k_cas_spinlock_single(int* __restrict__ lock,
                                      unsigned long long* __restrict__ payload,
                                      int ops_per_thread)
{
    for (int i = 0; i < ops_per_thread; ++i) {
        // acquire
        while (atomicCAS(lock, 0, 1) != 0) { /* spin */ }
        __threadfence();
        // critical section
        unsigned long long v = *payload;
        *payload = v + 1;
        __threadfence();
        // release
        atomicExch(lock, 0);
    }
}

// 5. CAS-based spinlock on N sharded locks.  Sanity that sharding scales.
__global__ void k_cas_spinlock_sharded(int* __restrict__ locks,
                                       unsigned long long* __restrict__ payloads,
                                       int num_slots,
                                       int ops_per_thread)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int slot = tid % num_slots;
    int* lk = &locks[slot];
    unsigned long long* pl = &payloads[slot];
    for (int i = 0; i < ops_per_thread; ++i) {
        while (atomicCAS(lk, 0, 1) != 0) { /* spin */ }
        __threadfence();
        unsigned long long v = *pl;
        *pl = v + 1;
        __threadfence();
        atomicExch(lk, 0);
    }
}

// 6. Open-addressing hash insert with atomicCAS slot claim.
//    Table: keys[CAP], vals[CAP] with CAP power-of-two.  Empty key = 0xFFFFFFFF.
//    Each thread tries to insert OPS_PER_THREAD unique keys derived from tid.
//    On CAS success we then write the value (relaxed); on key match we update.
//    This is the build phase of a hash join, and the row insert of a TXN.
__device__ __forceinline__ uint32_t hash_u32(uint32_t k) {
    // SplitMix-style finaliser.
    uint32_t h = k * 0x9E3779B9u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return h;
}

__global__ void k_hash_insert(uint32_t* __restrict__ keys,
                              uint32_t* __restrict__ vals,
                              uint32_t cap_mask,                 // CAP-1, pow2
                              int ops_per_thread)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = 0; i < ops_per_thread; ++i) {
        uint32_t k = (static_cast<uint32_t>(tid) << 8) ^
                     static_cast<uint32_t>(i) ^ 0x1u; // never the empty sentinel
        uint32_t h = hash_u32(k) & cap_mask;
        for (int probe = 0; probe < 64; ++probe) {
            uint32_t slot = (h + probe) & cap_mask;
            uint32_t prior = atomicCAS(&keys[slot], 0xFFFFFFFFu, k);
            if (prior == 0xFFFFFFFFu || prior == k) {
                vals[slot] = static_cast<uint32_t>(i);     // relaxed
                break;
            }
            // collision -> linear probe
        }
    }
}

// ---------------------------------------------------------------------------
// Bench harness

struct Cfg {
    int threads_per_block = 256;
    int blocks = 0;            // 0 => set to SM_count * 32
    int ops_per_thread = 1024;
    int shard_count = 1024;
    int hash_cap_log2 = 24;     // 16M slots
    const char* csv = nullptr;
};

static double ns_per_op_to_gops(double ns) {
    return 1e9 / ns / 1e9;       // ops/s in Gops
}

struct Result {
    const char* name;
    long long total_ops;
    int threads;
    int blocks;
    double wall_ms;
    double ops_per_sec;
    double ns_per_op;
};

template <class Fn>
static Result run_kernel(const char* name, long long total_ops, int blocks,
                         int tpb, Fn&& launch)
{
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));

    // warm-up
    launch(blocks, tpb);
    CK(cudaDeviceSynchronize());

    CK(cudaEventRecord(e0));
    launch(blocks, tpb);
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));

    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));

    double ops_per_sec = static_cast<double>(total_ops) / (ms / 1e3);
    double ns_per_op  = (ms / 1e3) * 1e9 / static_cast<double>(total_ops);
    return Result{name, total_ops, blocks * tpb, blocks, ms, ops_per_sec, ns_per_op};
}

static void print_header()
{
    std::printf("%-36s %14s %12s %10s %12s %10s\n",
                "test", "total_ops", "threads", "wall_ms",
                "ops/sec", "ns/op");
    std::printf("%-36s %14s %12s %10s %12s %10s\n",
                "----", "---------", "-------", "-------",
                "-------", "-----");
}

static void print_row(const Result& r)
{
    std::printf("%-36s %14lld %12d %10.2f %12.3e %10.2f\n",
                r.name, r.total_ops, r.threads, r.wall_ms,
                r.ops_per_sec, r.ns_per_op);
}

// ---------------------------------------------------------------------------

int main(int argc, char** argv)
{
    Cfg cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* k) {
            return (a == k && i + 1 < argc) ? std::string(argv[++i]) : std::string();
        };
        std::string v;
        if (!(v = need("--threads")).empty())     cfg.threads_per_block = std::atoi(v.c_str());
        else if (!(v = need("--blocks")).empty()) cfg.blocks = std::atoi(v.c_str());
        else if (!(v = need("--ops")).empty())    cfg.ops_per_thread = std::atoi(v.c_str());
        else if (!(v = need("--shards")).empty()) cfg.shard_count = std::atoi(v.c_str());
        else if (!(v = need("--hash-log2")).empty()) cfg.hash_cap_log2 = std::atoi(v.c_str());
        else if (!(v = need("--csv")).empty())    cfg.csv = strdup(v.c_str());
    }

    int dev = 0;
    CK(cudaSetDevice(dev));
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, dev));
    if (cfg.blocks == 0) cfg.blocks = p.multiProcessorCount * 32;

    const int   tpb     = cfg.threads_per_block;
    const int   blocks  = cfg.blocks;
    const int   ops     = cfg.ops_per_thread;
    const long long total_threads = static_cast<long long>(blocks) * tpb;
    const long long total_ops     = total_threads * ops;

    std::printf("device: %s  sm_%d%d  SMs=%d\n",
                p.name, p.major, p.minor, p.multiProcessorCount);
    std::printf("launch: blocks=%d threads/block=%d ops/thread=%d total_threads=%lld total_ops=%lld\n\n",
                blocks, tpb, ops, total_threads, total_ops);

    print_header();

    std::vector<Result> all;

    // ----- 1. atomicAdd single ---------------------------------------
    {
        unsigned long long* d_cnt = nullptr;
        CK(cudaMalloc(&d_cnt, sizeof(*d_cnt)));
        CK(cudaMemset(d_cnt, 0, sizeof(*d_cnt)));
        auto launch = [&](int B, int T) {
            k_atomic_add_single<<<B, T>>>(d_cnt, ops);
        };
        all.push_back(run_kernel("atomicAdd / 1 counter", total_ops, blocks, tpb, launch));
        CK(cudaFree(d_cnt));
        print_row(all.back());
    }

    // ----- 2. atomicAdd sharded --------------------------------------
    {
        unsigned long long* d_cnt = nullptr;
        CK(cudaMalloc(&d_cnt, cfg.shard_count * sizeof(*d_cnt)));
        CK(cudaMemset(d_cnt, 0, cfg.shard_count * sizeof(*d_cnt)));
        int shards = cfg.shard_count;
        auto launch = [&](int B, int T) {
            k_atomic_add_sharded<<<B, T>>>(d_cnt, shards, ops);
        };
        char nm[64];
        std::snprintf(nm, sizeof(nm), "atomicAdd / %d shards", cfg.shard_count);
        all.push_back(run_kernel(nm, total_ops, blocks, tpb, launch));
        CK(cudaFree(d_cnt));
        print_row(all.back());
    }

    // ----- 3. warp-combined atomicAdd --------------------------------
    {
        unsigned long long* d_cnt = nullptr;
        CK(cudaMalloc(&d_cnt, sizeof(*d_cnt)));
        CK(cudaMemset(d_cnt, 0, sizeof(*d_cnt)));
        auto launch = [&](int B, int T) {
            k_atomic_add_warp_combined<<<B, T>>>(d_cnt, ops);
        };
        // total_ops here is per-warp not per-thread.  But the kernel runs
        // ops_per_thread iterations per thread, each warp issues ONE
        // atomicAdd.  Effective ATOMIC ops = total_threads/32 * ops_per_thread.
        long long atomic_ops = (total_threads / 32) * ops;
        all.push_back(run_kernel("atomicAdd warp-combined (1 cnt)",
                                  atomic_ops, blocks, tpb, launch));
        CK(cudaFree(d_cnt));
        print_row(all.back());
    }

    // ----- 4. CAS spinlock single ------------------------------------
    {
        int* d_lk = nullptr;
        unsigned long long* d_pl = nullptr;
        CK(cudaMalloc(&d_lk, sizeof(*d_lk)));
        CK(cudaMalloc(&d_pl, sizeof(*d_pl)));
        CK(cudaMemset(d_lk, 0, sizeof(*d_lk)));
        CK(cudaMemset(d_pl, 0, sizeof(*d_pl)));
        auto launch = [&](int B, int T) {
            k_cas_spinlock_single<<<B, T>>>(d_lk, d_pl, ops);
        };
        // SAFETY: with 65,536 threads * 1024 ops each spinning on a single
        // global lock the kernel could easily run minutes.  Scale way down.
        int b2 = std::min(blocks, p.multiProcessorCount);   // 1 block / SM
        int t2 = std::min(tpb, 32);                          // 32 thr/blk
        int o2 = 64;                                          // 64 ops/thread
        long long ops2 = static_cast<long long>(b2) * t2 * o2;
        auto launch2 = [&](int B, int T) {
            k_cas_spinlock_single<<<B, T>>>(d_lk, d_pl, o2);
        };
        all.push_back(run_kernel("CAS spinlock / 1 lock (scaled-down)",
                                 ops2, b2, t2, launch2));
        CK(cudaFree(d_lk));
        CK(cudaFree(d_pl));
        print_row(all.back());
    }

    // ----- 5. CAS spinlock sharded -----------------------------------
    {
        int  shards = cfg.shard_count;
        int* d_lk = nullptr;
        unsigned long long* d_pl = nullptr;
        CK(cudaMalloc(&d_lk, shards * sizeof(*d_lk)));
        CK(cudaMalloc(&d_pl, shards * sizeof(*d_pl)));
        CK(cudaMemset(d_lk, 0, shards * sizeof(*d_lk)));
        CK(cudaMemset(d_pl, 0, shards * sizeof(*d_pl)));
        auto launch = [&](int B, int T) {
            k_cas_spinlock_sharded<<<B, T>>>(d_lk, d_pl, shards, ops);
        };
        char nm[64];
        std::snprintf(nm, sizeof(nm), "CAS spinlock / %d shards", shards);
        all.push_back(run_kernel(nm, total_ops, blocks, tpb, launch));
        CK(cudaFree(d_lk));
        CK(cudaFree(d_pl));
        print_row(all.back());
    }

    // ----- 6. hash insert ---------------------------------------------
    {
        const uint64_t cap = 1ull << cfg.hash_cap_log2;
        const uint32_t cap_mask = static_cast<uint32_t>(cap - 1);
        uint32_t* d_keys = nullptr;
        uint32_t* d_vals = nullptr;
        CK(cudaMalloc(&d_keys, cap * sizeof(*d_keys)));
        CK(cudaMalloc(&d_vals, cap * sizeof(*d_vals)));
        CK(cudaMemset(d_keys, 0xFF, cap * sizeof(*d_keys)));   // empty=0xFFFFFFFF
        CK(cudaMemset(d_vals, 0,    cap * sizeof(*d_vals)));
        // Keep load factor < 50% so probing terminates.
        int safe_ops = ops;
        if (total_threads * safe_ops > static_cast<long long>(cap) / 2) {
            safe_ops = static_cast<int>(cap / 2 / total_threads);
            if (safe_ops < 1) safe_ops = 1;
        }
        long long ops_h = total_threads * safe_ops;
        auto launch = [&](int B, int T) {
            k_hash_insert<<<B, T>>>(d_keys, d_vals, cap_mask, safe_ops);
        };
        char nm[80];
        std::snprintf(nm, sizeof(nm), "hash insert (CAS, cap=2^%d, ops/thr=%d)",
                      cfg.hash_cap_log2, safe_ops);
        all.push_back(run_kernel(nm, ops_h, blocks, tpb, launch));
        CK(cudaFree(d_keys));
        CK(cudaFree(d_vals));
        print_row(all.back());
    }

    // ----- CSV --------------------------------------------------------
    if (cfg.csv) {
        FILE* fp = std::fopen(cfg.csv, "a");
        if (!fp) {
            std::fprintf(stderr, "ERR: cannot open %s\n", cfg.csv);
            return 2;
        }
        std::fseek(fp, 0, SEEK_END);
        if (std::ftell(fp) == 0) {
            std::fprintf(fp, "test,total_ops,threads,blocks,wall_ms,ops_per_sec,ns_per_op\n");
        }
        for (const auto& r : all) {
            std::fprintf(fp, "\"%s\",%lld,%d,%d,%.6f,%.6e,%.6f\n",
                         r.name, r.total_ops, r.threads, r.blocks,
                         r.wall_ms, r.ops_per_sec, r.ns_per_op);
        }
        std::fclose(fp);
    }

    std::printf("\nDONE\n");
    return 0;
}
