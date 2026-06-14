// txn_stm.cu -- software transactional memory micro-bench on a single
// H100, sweep contention to expose the conflict cliff that pessimistic
// locking on GPU SIMT cannot cross.
//
// Each "row" is a 64-bit packed (value, version) word; transaction is:
//   pick row r (deterministic per-thread permutation)
//   BEGIN:   load 64-bit word, parse (v_old, ver_old)
//   COMPUTE: new_value = v_old + 1
//   COMMIT:  atomicCAS the 64-bit word from (v_old, ver_old) to
//            (new_value, ver_old + 1)
//   on CAS success: commit++
//   on CAS fail   : abort++, retry the same row up to MAX_RETRIES
//
// Sweep contention via --rows: fewer rows = more threads collide on
// the same row.
//
// Build:   see ../Makefile
// Run:     ./txn_stm [--rows N] [--threads N] [--blocks N]
//                    [--ops-per-thread N] [--max-retries N] [--csv F]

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

// Packed row: low 32 bits = value, high 32 bits = version.
__device__ __forceinline__ uint64_t pack(uint32_t v, uint32_t ver) {
    return (static_cast<uint64_t>(ver) << 32) | static_cast<uint64_t>(v);
}
__device__ __forceinline__ uint32_t unpack_value(uint64_t w)   { return static_cast<uint32_t>(w & 0xFFFFFFFFu); }
__device__ __forceinline__ uint32_t unpack_version(uint64_t w) { return static_cast<uint32_t>(w >> 32); }

__device__ __forceinline__ uint32_t xorshift32(uint32_t& s) {
    uint32_t x = s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    s = x ? x : 1;
    return s;
}

// -----------------------------------------------------------------
__global__ void k_init_rows(unsigned long long* __restrict__ rows, uint64_t n)
{
    uint64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = gridDim.x * blockDim.x;
    for (uint64_t i = tid; i < n; i += stride) {
        rows[i] = 0ull;             // value=0, version=0
    }
}

// -----------------------------------------------------------------
// Main STM commit kernel.  Each thread runs ops_per_thread transactions.
__global__ void k_stm_commit(unsigned long long* __restrict__ rows,
                             uint32_t n_rows,
                             int ops_per_thread,
                             int max_retries,
                             unsigned long long* __restrict__ commit_cnt,
                             unsigned long long* __restrict__ abort_cnt,
                             unsigned long long* __restrict__ retry_hist) // [max_retries+1]
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t prng = tid * 2654435761u + 0x9E3779B9u;
    if (prng == 0) prng = 1;

    unsigned long long my_commits = 0;
    unsigned long long my_aborts  = 0;

    for (int op = 0; op < ops_per_thread; ++op) {
        uint32_t row = xorshift32(prng) % n_rows;
        bool committed = false;
        int retries = 0;
        for (; retries <= max_retries; ++retries) {
            unsigned long long w_old = rows[row];           // BEGIN: read
            uint32_t v_old   = unpack_value(w_old);
            uint32_t ver_old = unpack_version(w_old);
            uint32_t v_new   = v_old + 1;                    // COMPUTE
            unsigned long long w_new = pack(v_new, ver_old + 1u);
            // COMMIT: 64-bit CAS
            unsigned long long w_seen = atomicCAS(&rows[row], w_old, w_new);
            if (w_seen == w_old) {
                committed = true;
                break;
            }
            // Otherwise some other thread won; retry with fresh snapshot.
        }
        if (committed) {
            ++my_commits;
            if (retry_hist && retries <= max_retries) atomicAdd(&retry_hist[retries], 1ull);
        } else {
            ++my_aborts;
        }
    }
    atomicAdd(commit_cnt, my_commits);
    atomicAdd(abort_cnt,  my_aborts);
}

// -----------------------------------------------------------------
struct Cfg {
    uint64_t n_rows         = 1ull << 20;   // 1M rows
    int      threads_per_block = 256;
    int      blocks         = 0;             // 0 -> SMs * 32
    int      ops_per_thread = 1024;
    int      max_retries    = 1024;
    const char* csv = nullptr;
};

int main(int argc, char** argv)
{
    Cfg cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* k) {
            return (a == k && i + 1 < argc) ? std::string(argv[++i]) : std::string();
        };
        std::string v;
        if (!(v = need("--rows")).empty())            cfg.n_rows = std::strtoull(v.c_str(), 0, 0);
        else if (!(v = need("--threads")).empty())    cfg.threads_per_block = std::atoi(v.c_str());
        else if (!(v = need("--blocks")).empty())     cfg.blocks = std::atoi(v.c_str());
        else if (!(v = need("--ops-per-thread")).empty()) cfg.ops_per_thread = std::atoi(v.c_str());
        else if (!(v = need("--max-retries")).empty()) cfg.max_retries = std::atoi(v.c_str());
        else if (!(v = need("--csv")).empty())        cfg.csv = strdup(v.c_str());
    }

    int dev = 0;
    CK(cudaSetDevice(dev));
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, dev));
    if (cfg.blocks == 0) cfg.blocks = p.multiProcessorCount * 32;

    const int tpb = cfg.threads_per_block;
    const int blocks = cfg.blocks;
    const long long total_threads = static_cast<long long>(blocks) * tpb;
    const long long total_ops     = total_threads * cfg.ops_per_thread;

    std::printf("device: %s sm_%d%d SMs=%d\n", p.name, p.major, p.minor, p.multiProcessorCount);
    std::printf("rows=%llu threads=%lld ops/thr=%d total_ops=%lld\n",
                (unsigned long long)cfg.n_rows, total_threads, cfg.ops_per_thread, total_ops);
    if (cfg.n_rows < (uint64_t)total_threads) {
        std::printf("  contention: %.1fx threads-per-row\n",
                    static_cast<double>(total_threads) / static_cast<double>(cfg.n_rows));
    } else {
        std::printf("  contention: low (%.3fx threads-per-row)\n",
                    static_cast<double>(total_threads) / static_cast<double>(cfg.n_rows));
    }

    // ----- allocate ---------------------------------------------------
    unsigned long long *d_rows = nullptr, *d_commit = nullptr, *d_abort = nullptr, *d_hist = nullptr;
    CK(cudaMalloc(&d_rows, cfg.n_rows * sizeof(*d_rows)));
    CK(cudaMalloc(&d_commit, sizeof(*d_commit)));
    CK(cudaMalloc(&d_abort,  sizeof(*d_abort)));
    CK(cudaMalloc(&d_hist,   (cfg.max_retries + 1) * sizeof(*d_hist)));

    CK(cudaMemset(d_commit, 0, sizeof(*d_commit)));
    CK(cudaMemset(d_abort,  0, sizeof(*d_abort)));
    CK(cudaMemset(d_hist,   0, (cfg.max_retries + 1) * sizeof(*d_hist)));

    int init_blocks = p.multiProcessorCount * 32;
    int init_tpb    = 256;
    k_init_rows<<<init_blocks, init_tpb>>>(d_rows, cfg.n_rows);
    CK(cudaDeviceSynchronize());

    // ----- warm-up ----------------------------------------------------
    k_stm_commit<<<blocks, tpb>>>(d_rows, static_cast<uint32_t>(cfg.n_rows),
                                   /*ops*/1, cfg.max_retries,
                                   d_commit, d_abort, nullptr);
    CK(cudaDeviceSynchronize());
    CK(cudaMemset(d_commit, 0, sizeof(*d_commit)));
    CK(cudaMemset(d_abort,  0, sizeof(*d_abort)));

    // ----- timed run --------------------------------------------------
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    k_stm_commit<<<blocks, tpb>>>(d_rows, static_cast<uint32_t>(cfg.n_rows),
                                   cfg.ops_per_thread, cfg.max_retries,
                                   d_commit, d_abort, d_hist);
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms = 0.f;
    CK(cudaEventElapsedTime(&ms, e0, e1));

    unsigned long long h_commit = 0, h_abort = 0;
    CK(cudaMemcpy(&h_commit, d_commit, sizeof(h_commit), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&h_abort,  d_abort,  sizeof(h_abort),  cudaMemcpyDeviceToHost));

    std::vector<unsigned long long> h_hist(cfg.max_retries + 1, 0);
    CK(cudaMemcpy(h_hist.data(), d_hist,
                  h_hist.size() * sizeof(unsigned long long),
                  cudaMemcpyDeviceToHost));

    // ----- report -----------------------------------------------------
    double commit_per_sec = static_cast<double>(h_commit) / (ms / 1e3);
    double total_attempts = static_cast<double>(h_commit + h_abort);
    double abort_rate     = total_attempts ? (h_abort / total_attempts) : 0.0;

    std::printf("\nwall=%.3f ms  commits=%llu  aborts=%llu\n",
                ms,
                (unsigned long long)h_commit,
                (unsigned long long)h_abort);
    std::printf("commit_rate=%.3e txn/sec\n", commit_per_sec);
    std::printf("abort_rate=%.3f%%\n", abort_rate * 100.0);

    // Retry histogram (only first few buckets; the tail is usually empty).
    std::printf("retry-histogram (commits at retry count i):\n");
    for (int i = 0, shown = 0; i <= cfg.max_retries && shown < 10; ++i) {
        if (h_hist[i] == 0) continue;
        std::printf("  retries=%d : %llu\n", i, (unsigned long long)h_hist[i]);
        ++shown;
    }

    // ----- CSV --------------------------------------------------------
    if (cfg.csv) {
        FILE* fp = std::fopen(cfg.csv, "a");
        if (fp) {
            std::fseek(fp, 0, SEEK_END);
            if (std::ftell(fp) == 0) {
                std::fprintf(fp, "rows,threads,ops_per_thread,wall_ms,commits,aborts,commits_per_sec,abort_rate\n");
            }
            std::fprintf(fp, "%llu,%lld,%d,%.6f,%llu,%llu,%.6e,%.6f\n",
                         (unsigned long long)cfg.n_rows,
                         total_threads,
                         cfg.ops_per_thread,
                         ms,
                         (unsigned long long)h_commit,
                         (unsigned long long)h_abort,
                         commit_per_sec,
                         abort_rate);
            std::fclose(fp);
        }
    }

    CK(cudaFree(d_rows));
    CK(cudaFree(d_commit));
    CK(cudaFree(d_abort));
    CK(cudaFree(d_hist));
    std::printf("\nDONE\n");
    return 0;
}
