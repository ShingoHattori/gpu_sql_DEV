// txn_stm_v2.cu -- STM throughput tuning beyond the v1 baseline.
//
// The v1 ceiling on H100 was 1.37 G commits/sec at low contention.
// Three variants here, each tries to push past that:
//
//   baseline      v1 algorithm (per-thread atomicCAS, retry on conflict)
//   warp_combined when a warp's lanes pick the SAME row, the warp leader
//                 does ONE atomicCAS for the whole warp (sum of increments)
//                 -- collapses up-to-32-way collision into 1 RPC.
//   batched       per-thread runs N inner txns batched, drops the
//                 per-txn xorshift cost and improves ILP.
//
// Each variant takes the same args; the variant is selected via --variant.
// Reports commits/sec, abort rate, and total wall.
//
// Build: see ../Makefile  (sm_90a)
// Run:   ./txn_stm_v2 --variant {baseline,warp_combined,batched}
//                     [--rows N] [--ops-per-thread N] [--csv F]

#include <cuda_runtime.h>
#include <cuda/atomic>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(expr) do {                                                          \
    cudaError_t _e = (expr);                                                   \
    if (_e != cudaSuccess) {                                                   \
        std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n",                   \
                     cudaGetErrorName(_e), __FILE__, __LINE__,                 \
                     cudaGetErrorString(_e));                                  \
        std::exit(1);                                                          \
    }                                                                          \
} while (0)

__device__ __forceinline__ uint64_t pack(uint32_t v, uint32_t ver) {
    return (static_cast<uint64_t>(ver) << 32) | static_cast<uint64_t>(v);
}
__device__ __forceinline__ uint32_t unpack_value(uint64_t w)   { return static_cast<uint32_t>(w & 0xFFFFFFFFu); }
__device__ __forceinline__ uint32_t unpack_version(uint64_t w) { return static_cast<uint32_t>(w >> 32); }

__device__ __forceinline__ uint32_t xorshift32(uint32_t& s) {
    uint32_t x = s; x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    s = x ? x : 1; return s;
}

// -----------------------------------------------------------------
__global__ void k_init_rows(unsigned long long* __restrict__ rows, uint64_t n)
{
    uint64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = gridDim.x * blockDim.x;
    for (uint64_t i = tid; i < n; i += stride) rows[i] = 0ull;
}

// ----- variant: baseline ----------------------------------------------
__global__ void k_stm_baseline(unsigned long long* __restrict__ rows,
                               uint32_t n_rows,
                               int ops_per_thread,
                               int max_retries,
                               unsigned long long* __restrict__ commit_cnt,
                               unsigned long long* __restrict__ abort_cnt)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t prng = tid * 2654435761u + 0x9E3779B9u; if (prng == 0) prng = 1;
    unsigned long long my_c = 0, my_a = 0;
    for (int op = 0; op < ops_per_thread; ++op) {
        uint32_t row = xorshift32(prng) % n_rows;
        bool ok = false;
        for (int r = 0; r <= max_retries; ++r) {
            unsigned long long w_old = rows[row];
            unsigned long long w_new = pack(unpack_value(w_old) + 1u,
                                            unpack_version(w_old) + 1u);
            if (atomicCAS(&rows[row], w_old, w_new) == w_old) { ok = true; break; }
        }
        if (ok) ++my_c; else ++my_a;
    }
    atomicAdd(commit_cnt, my_c);
    atomicAdd(abort_cnt,  my_a);
}

// ----- variant: warp_combined -----------------------------------------
// Within a warp, if multiple lanes pick the SAME row, designate the
// lowest-lane in the matching group to do ONE atomicCAS that adds the
// group's combined increment.  Lanes whose row is unique fall through to
// the normal per-thread CAS.
//
// Algorithm per inner-iter:
//   row_i = xorshift32() % n_rows
//   for each pair (i,j) in warp: if row_i == row_j, set mask
//   group_mask = warp lanes whose row equals my row
//   group_leader = lowest lane in group_mask
//   if (i am leader): increment_amount = popcount(group_mask)
//                     do atomicCAS adding 'increment_amount' to value,
//                     version bumped by 'increment_amount' as well
//   followers: silently commit (count for stats), no CAS
//
// At rows=1 (max contention) this cuts CAS calls 32x.

__device__ __forceinline__ uint32_t warp_match_mask(uint32_t my_row) {
    // For each other lane, check if their row matches.  __match_any_sync
    // on sm_70+ does this in one instruction.
    return __match_any_sync(0xffffffffu, my_row);
}

__global__ void k_stm_warp_combined(unsigned long long* __restrict__ rows,
                                    uint32_t n_rows,
                                    int ops_per_thread,
                                    int max_retries,
                                    unsigned long long* __restrict__ commit_cnt,
                                    unsigned long long* __restrict__ abort_cnt)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t prng = tid * 2654435761u + 0x9E3779B9u; if (prng == 0) prng = 1;
    int lane = threadIdx.x & 31;
    unsigned long long my_c = 0, my_a = 0;
    for (int op = 0; op < ops_per_thread; ++op) {
        uint32_t row = xorshift32(prng) % n_rows;
        uint32_t mask = warp_match_mask(row);             // lanes with same row
        int leader = __ffs(mask) - 1;                      // lowest lane in group
        int group_n = __popc(mask);                        // count
        bool ok = false;
        if (lane == leader) {
            for (int r = 0; r <= max_retries; ++r) {
                unsigned long long w_old = rows[row];
                uint32_t v_new   = unpack_value(w_old)   + (uint32_t)group_n;
                uint32_t ver_new = unpack_version(w_old) + (uint32_t)group_n;
                unsigned long long w_new = pack(v_new, ver_new);
                if (atomicCAS(&rows[row], w_old, w_new) == w_old) { ok = true; break; }
            }
        }
        // Broadcast leader's success to the rest of the group.
        bool group_ok = __any_sync(mask, ok);
        if (group_ok) ++my_c; else ++my_a;
    }
    atomicAdd(commit_cnt, my_c);
    atomicAdd(abort_cnt,  my_a);
}

// ----- variant: batched -----------------------------------------------
// Run N inner ops, but precompute the row indices into shmem so the
// PRNG path stays in registers and the inner loop is tight.  Mostly
// useful at low contention (PRNG cost was a meaningful fraction).
__global__ void k_stm_batched(unsigned long long* __restrict__ rows,
                              uint32_t n_rows,
                              int ops_per_thread,
                              int max_retries,
                              unsigned long long* __restrict__ commit_cnt,
                              unsigned long long* __restrict__ abort_cnt)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t prng = tid * 2654435761u + 0x9E3779B9u; if (prng == 0) prng = 1;
    unsigned long long my_c = 0, my_a = 0;
    constexpr int BATCH = 4;
    for (int op = 0; op < ops_per_thread; op += BATCH) {
        uint32_t rs[BATCH];
        #pragma unroll
        for (int i = 0; i < BATCH; ++i) rs[i] = xorshift32(prng) % n_rows;
        #pragma unroll
        for (int i = 0; i < BATCH; ++i) {
            bool ok = false;
            for (int r = 0; r <= max_retries; ++r) {
                unsigned long long w_old = rows[rs[i]];
                unsigned long long w_new = pack(unpack_value(w_old) + 1u,
                                                unpack_version(w_old) + 1u);
                if (atomicCAS(&rows[rs[i]], w_old, w_new) == w_old) { ok = true; break; }
            }
            if (ok) ++my_c; else ++my_a;
        }
    }
    atomicAdd(commit_cnt, my_c);
    atomicAdd(abort_cnt,  my_a);
}

// -----------------------------------------------------------------
struct Cfg {
    std::string variant = "baseline";
    uint64_t n_rows         = 1ull << 16;
    int      threads_per_block = 256;
    int      blocks         = 0;
    int      ops_per_thread = 1024;
    int      max_retries    = 1024;
    const char* csv = nullptr;
    const char* label = "";
};

int main(int argc, char** argv) {
    Cfg cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* k) {
            return (a == k && i + 1 < argc) ? std::string(argv[++i]) : std::string();
        };
        std::string v;
        if (!(v = need("--variant")).empty())          cfg.variant = v;
        else if (!(v = need("--rows")).empty())        cfg.n_rows = std::strtoull(v.c_str(), 0, 0);
        else if (!(v = need("--threads")).empty())     cfg.threads_per_block = std::atoi(v.c_str());
        else if (!(v = need("--blocks")).empty())      cfg.blocks = std::atoi(v.c_str());
        else if (!(v = need("--ops-per-thread")).empty()) cfg.ops_per_thread = std::atoi(v.c_str());
        else if (!(v = need("--max-retries")).empty()) cfg.max_retries = std::atoi(v.c_str());
        else if (!(v = need("--csv")).empty())         cfg.csv = strdup(v.c_str());
        else if (!(v = need("--label")).empty())       cfg.label = strdup(v.c_str());
    }

    int dev = 0;
    CK(cudaSetDevice(dev));
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, dev));
    if (cfg.blocks == 0) cfg.blocks = p.multiProcessorCount * 32;

    const int tpb = cfg.threads_per_block;
    const int blocks = cfg.blocks;
    const long long total_threads = static_cast<long long>(blocks) * tpb;
    const long long total_ops     = total_threads * cfg.ops_per_thread;

    std::printf("variant=%s rows=%llu threads=%lld ops/thr=%d total_ops=%lld\n",
                cfg.variant.c_str(),
                (unsigned long long)cfg.n_rows, total_threads,
                cfg.ops_per_thread, total_ops);
    std::printf("  contention: %.3fx threads-per-row\n",
                static_cast<double>(total_threads) / static_cast<double>(cfg.n_rows));

    unsigned long long *d_rows = nullptr, *d_c = nullptr, *d_a = nullptr;
    CK(cudaMalloc(&d_rows, cfg.n_rows * sizeof(*d_rows)));
    CK(cudaMalloc(&d_c, sizeof(*d_c)));
    CK(cudaMalloc(&d_a, sizeof(*d_a)));
    CK(cudaMemset(d_c, 0, sizeof(*d_c)));
    CK(cudaMemset(d_a, 0, sizeof(*d_a)));
    k_init_rows<<<p.multiProcessorCount * 32, 256>>>(d_rows, cfg.n_rows);
    CK(cudaDeviceSynchronize());

    auto launch = [&]() {
        if (cfg.variant == "baseline") {
            k_stm_baseline<<<blocks, tpb>>>(d_rows, (uint32_t)cfg.n_rows,
                                            cfg.ops_per_thread, cfg.max_retries,
                                            d_c, d_a);
        } else if (cfg.variant == "warp_combined") {
            k_stm_warp_combined<<<blocks, tpb>>>(d_rows, (uint32_t)cfg.n_rows,
                                                  cfg.ops_per_thread, cfg.max_retries,
                                                  d_c, d_a);
        } else if (cfg.variant == "batched") {
            k_stm_batched<<<blocks, tpb>>>(d_rows, (uint32_t)cfg.n_rows,
                                           cfg.ops_per_thread, cfg.max_retries,
                                           d_c, d_a);
        } else {
            std::fprintf(stderr, "ERR: unknown variant %s\n", cfg.variant.c_str());
            std::exit(2);
        }
    };

    // warm-up
    launch(); CK(cudaDeviceSynchronize());
    CK(cudaMemset(d_c, 0, sizeof(*d_c)));
    CK(cudaMemset(d_a, 0, sizeof(*d_a)));

    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    launch();
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms = 0.f; CK(cudaEventElapsedTime(&ms, e0, e1));

    unsigned long long h_c = 0, h_a = 0;
    CK(cudaMemcpy(&h_c, d_c, sizeof(h_c), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&h_a, d_a, sizeof(h_a), cudaMemcpyDeviceToHost));

    double commit_per_sec = h_c / (ms / 1e3);
    double total_attempts = static_cast<double>(h_c + h_a);
    double abort_rate = total_attempts ? (h_a / total_attempts) : 0.0;

    std::printf("\nwall=%.3f ms  commits=%llu  aborts=%llu\n", ms, h_c, h_a);
    std::printf("commit_rate=%.3e txn/sec\n", commit_per_sec);
    std::printf("abort_rate=%.3f%%\n", abort_rate * 100.0);

    if (cfg.csv) {
        FILE* fp = std::fopen(cfg.csv, "a");
        if (fp) {
            std::fseek(fp, 0, SEEK_END);
            if (std::ftell(fp) == 0) {
                std::fprintf(fp, "variant,label,rows,threads,ops_per_thread,wall_ms,commits,aborts,commits_per_sec,abort_rate\n");
            }
            std::fprintf(fp, "\"%s\",\"%s\",%llu,%lld,%d,%.6f,%llu,%llu,%.6e,%.6f\n",
                         cfg.variant.c_str(), cfg.label,
                         (unsigned long long)cfg.n_rows, total_threads,
                         cfg.ops_per_thread,
                         ms, h_c, h_a,
                         commit_per_sec, abort_rate);
            std::fclose(fp);
        }
    }
    CK(cudaFree(d_rows));
    CK(cudaFree(d_c));
    CK(cudaFree(d_a));
    std::printf("DONE\n");
    return 0;
}
