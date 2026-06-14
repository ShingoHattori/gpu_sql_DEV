// hash_join.cu -- end-to-end hash join (build + probe + materialise) on
// a single H100, measuring throughput as a function of build/probe sizes.
//
// Tables:
//   R  small ("build" side)    : (key_r, val_r), |R| = build_rows
//   S  large ("probe" side)    : (key_s,)        , |S| = probe_rows
// Output:
//   out: (key, val_r, val_s) for every (r,s) where r.key == s.key
//
// Three kernels:
//   k_build  : insert R into an open-addressing HT (atomicCAS slot claim)
//   k_probe  : scan S, lookup HT, on hit atomicAdd-claim output buffer
//   k_count  : same as probe but writes nothing (gives the "ideal" cost
//              of the lookup path so we can attribute materialise cost)
//
// Keys drawn from [0, key_universe).  Probe keys 50% match (default).
// Reports build GB/s (R bytes / build wall) and probe GB/s (S bytes /
// probe wall) + materialised row count.
//
// Build:  see ../Makefile
// Run:    ./hash_join [--build-rows N] [--probe-rows N] [--match-pct P]
//                     [--ht-load F] [--csv FILE]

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

constexpr uint32_t EMPTY_KEY = 0xFFFFFFFFu;

__device__ __forceinline__ uint32_t splitmix(uint32_t k) {
    uint32_t h = k * 0x9E3779B9u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return h;
}

// xorshift32 PRNG for in-kernel key generation; deterministic per-tid.
__device__ __forceinline__ uint32_t xorshift32(uint32_t& state) {
    uint32_t x = state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
}

// -----------------------------------------------------------------
// Build: each thread inserts a contiguous slice of R.
__global__ void k_build(const uint32_t* __restrict__ R_keys,
                        const uint32_t* __restrict__ R_vals,
                        uint64_t r_rows,
                        uint32_t* __restrict__ ht_keys,
                        uint32_t* __restrict__ ht_vals,
                        uint32_t  cap_mask)
{
    uint64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = gridDim.x * blockDim.x;
    for (uint64_t i = tid; i < r_rows; i += stride) {
        uint32_t k = R_keys[i];
        if (k == EMPTY_KEY) continue;   // skip sentinel
        uint32_t v = R_vals[i];
        uint32_t h = splitmix(k) & cap_mask;
        // linear probe
        for (uint32_t p = 0; p < 64; ++p) {
            uint32_t slot = (h + p) & cap_mask;
            uint32_t prior = atomicCAS(&ht_keys[slot], EMPTY_KEY, k);
            if (prior == EMPTY_KEY) {
                ht_vals[slot] = v;          // we own the slot
                break;
            }
            if (prior == k) {
                // duplicate key in R; last writer wins
                ht_vals[slot] = v;
                break;
            }
        }
    }
}

// -----------------------------------------------------------------
// Probe: scan S, lookup, on match atomic-append a (k, v_r, v_s) triple
// to the output buffer.
__global__ void k_probe(const uint32_t* __restrict__ S_keys,
                        uint64_t s_rows,
                        const uint32_t* __restrict__ ht_keys,
                        const uint32_t* __restrict__ ht_vals,
                        uint32_t  cap_mask,
                        uint32_t* __restrict__ out_keys,
                        uint32_t* __restrict__ out_vr,
                        uint32_t* __restrict__ out_vs,
                        uint64_t  out_cap,
                        unsigned long long* __restrict__ out_cursor)
{
    uint64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = gridDim.x * blockDim.x;
    for (uint64_t i = tid; i < s_rows; i += stride) {
        uint32_t k = S_keys[i];
        if (k == EMPTY_KEY) continue;
        uint32_t h = splitmix(k) & cap_mask;
        for (uint32_t p = 0; p < 64; ++p) {
            uint32_t slot = (h + p) & cap_mask;
            uint32_t hk = ht_keys[slot];
            if (hk == EMPTY_KEY) break;          // miss
            if (hk == k) {
                unsigned long long pos = atomicAdd(out_cursor, 1ull);
                if (pos < out_cap) {
                    out_keys[pos] = k;
                    out_vr[pos]   = ht_vals[slot];
                    out_vs[pos]   = static_cast<uint32_t>(i);
                }
                break;
            }
        }
    }
}

// -----------------------------------------------------------------
// Count-only probe (no materialise; lets us isolate lookup cost).
__global__ void k_probe_count(const uint32_t* __restrict__ S_keys,
                              uint64_t s_rows,
                              const uint32_t* __restrict__ ht_keys,
                              uint32_t  cap_mask,
                              unsigned long long* __restrict__ out_cursor)
{
    uint64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = gridDim.x * blockDim.x;
    unsigned long long local = 0;
    for (uint64_t i = tid; i < s_rows; i += stride) {
        uint32_t k = S_keys[i];
        if (k == EMPTY_KEY) continue;
        uint32_t h = splitmix(k) & cap_mask;
        for (uint32_t p = 0; p < 64; ++p) {
            uint32_t slot = (h + p) & cap_mask;
            uint32_t hk = ht_keys[slot];
            if (hk == EMPTY_KEY) break;
            if (hk == k) { ++local; break; }
        }
    }
    if (local) atomicAdd(out_cursor, local);
}

// -----------------------------------------------------------------
// Synthetic data generation on GPU (saves a host-device copy).
__global__ void k_gen_table(uint32_t* __restrict__ keys,
                            uint32_t* __restrict__ vals,
                            uint64_t n_rows,
                            uint32_t key_universe,
                            uint32_t seed)
{
    uint64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = gridDim.x * blockDim.x;
    for (uint64_t i = tid; i < n_rows; i += stride) {
        uint32_t st = seed ^ static_cast<uint32_t>(i);
        if (st == 0) st = 1;
        uint32_t k = xorshift32(st) % key_universe;
        if (k == EMPTY_KEY) k = 0;
        keys[i] = k;
        if (vals) vals[i] = static_cast<uint32_t>(i);
    }
}

// S keys: match_pct% drawn from R's universe, rest from a disjoint slice.
__global__ void k_gen_probe(uint32_t* __restrict__ keys,
                            uint64_t n_rows,
                            uint32_t key_universe,
                            uint32_t miss_offset,         // disjoint window start
                            uint32_t match_pct_x100,      // 0..10000
                            uint32_t seed)
{
    uint64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = gridDim.x * blockDim.x;
    for (uint64_t i = tid; i < n_rows; i += stride) {
        uint32_t st = seed ^ static_cast<uint32_t>(i) ^ 0xCAFEBABEu;
        if (st == 0) st = 1;
        uint32_t r = xorshift32(st);
        uint32_t k;
        if ((r % 10000u) < match_pct_x100) {
            k = xorshift32(st) % key_universe;            // hit window
        } else {
            k = miss_offset + (xorshift32(st) % key_universe);  // miss window
        }
        if (k == EMPTY_KEY) k = 0;
        keys[i] = k;
    }
}

// -----------------------------------------------------------------

struct Cfg {
    uint64_t build_rows = 1ull << 22;   // 4M
    uint64_t probe_rows = 1ull << 24;   // 16M
    int      match_pct  = 50;           // 50% of probe keys hit
    double   ht_load    = 0.5;          // HT capacity = build_rows / ht_load
    const char* csv = nullptr;
};

static double rate_gbps(uint64_t bytes, float ms) {
    return (static_cast<double>(bytes) / 1e9) / (ms / 1e3);
}

int main(int argc, char** argv)
{
    Cfg cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* k) {
            return (a == k && i + 1 < argc) ? std::string(argv[++i]) : std::string();
        };
        std::string v;
        if (!(v = need("--build-rows")).empty())   cfg.build_rows = std::strtoull(v.c_str(), 0, 0);
        else if (!(v = need("--probe-rows")).empty()) cfg.probe_rows = std::strtoull(v.c_str(), 0, 0);
        else if (!(v = need("--match-pct")).empty()) cfg.match_pct = std::atoi(v.c_str());
        else if (!(v = need("--ht-load")).empty())   cfg.ht_load = std::atof(v.c_str());
        else if (!(v = need("--csv")).empty())       cfg.csv = strdup(v.c_str());
    }

    int dev = 0;
    CK(cudaSetDevice(dev));
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, dev));
    const int sm = p.multiProcessorCount;

    // Round HT capacity to next pow2 that gives load <= ht_load.
    uint64_t cap = 1;
    while (static_cast<double>(cfg.build_rows) / static_cast<double>(cap) > cfg.ht_load) cap <<= 1;
    const uint32_t cap_mask = static_cast<uint32_t>(cap - 1);
    const uint32_t key_universe = static_cast<uint32_t>(cfg.build_rows * 4);  // sparse

    std::printf("device: %s sm_%d%d SMs=%d\n", p.name, p.major, p.minor, sm);
    std::printf("build_rows=%llu probe_rows=%llu match_pct=%d ht_cap=%llu (load=%.3f)\n",
                (unsigned long long)cfg.build_rows,
                (unsigned long long)cfg.probe_rows,
                cfg.match_pct,
                (unsigned long long)cap,
                static_cast<double>(cfg.build_rows) / static_cast<double>(cap));

    // ----- allocate ----------------------------------------------------
    uint32_t *d_Rk = nullptr, *d_Rv = nullptr;
    uint32_t *d_Sk = nullptr;
    uint32_t *d_HTk = nullptr, *d_HTv = nullptr;
    uint32_t *d_Ok = nullptr, *d_Ovr = nullptr, *d_Ovs = nullptr;
    unsigned long long *d_cursor = nullptr;
    CK(cudaMalloc(&d_Rk,  cfg.build_rows * sizeof(uint32_t)));
    CK(cudaMalloc(&d_Rv,  cfg.build_rows * sizeof(uint32_t)));
    CK(cudaMalloc(&d_Sk,  cfg.probe_rows * sizeof(uint32_t)));
    CK(cudaMalloc(&d_HTk, cap * sizeof(uint32_t)));
    CK(cudaMalloc(&d_HTv, cap * sizeof(uint32_t)));
    // Output cap = probe_rows (worst-case 100% match).
    const uint64_t out_cap = cfg.probe_rows;
    CK(cudaMalloc(&d_Ok,  out_cap * sizeof(uint32_t)));
    CK(cudaMalloc(&d_Ovr, out_cap * sizeof(uint32_t)));
    CK(cudaMalloc(&d_Ovs, out_cap * sizeof(uint32_t)));
    CK(cudaMalloc(&d_cursor, sizeof(*d_cursor)));

    // ----- generate ----------------------------------------------------
    const int gen_blocks = sm * 32;
    const int gen_tpb    = 256;
    k_gen_table<<<gen_blocks, gen_tpb>>>(d_Rk, d_Rv, cfg.build_rows,
                                          key_universe, 0xC0FFEEu);
    k_gen_probe<<<gen_blocks, gen_tpb>>>(d_Sk, cfg.probe_rows,
                                          key_universe,
                                          key_universe,                // miss window
                                          cfg.match_pct * 100,
                                          0xDEADBEEFu);
    CK(cudaMemset(d_HTk, 0xFF, cap * sizeof(uint32_t)));
    CK(cudaMemset(d_HTv, 0,    cap * sizeof(uint32_t)));
    CK(cudaDeviceSynchronize());

    // ----- build -------------------------------------------------------
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));

    int blocks = sm * 32;
    int tpb    = 256;

    CK(cudaEventRecord(e0));
    k_build<<<blocks, tpb>>>(d_Rk, d_Rv, cfg.build_rows,
                             d_HTk, d_HTv, cap_mask);
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float build_ms = 0.f;
    CK(cudaEventElapsedTime(&build_ms, e0, e1));

    // ----- probe count-only -------------------------------------------
    CK(cudaMemset(d_cursor, 0, sizeof(*d_cursor)));
    CK(cudaEventRecord(e0));
    k_probe_count<<<blocks, tpb>>>(d_Sk, cfg.probe_rows,
                                    d_HTk, cap_mask, d_cursor);
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float pcount_ms = 0.f;
    CK(cudaEventElapsedTime(&pcount_ms, e0, e1));
    unsigned long long h_hits_count = 0;
    CK(cudaMemcpy(&h_hits_count, d_cursor, sizeof(h_hits_count), cudaMemcpyDeviceToHost));

    // ----- probe materialise ------------------------------------------
    CK(cudaMemset(d_cursor, 0, sizeof(*d_cursor)));
    CK(cudaEventRecord(e0));
    k_probe<<<blocks, tpb>>>(d_Sk, cfg.probe_rows,
                              d_HTk, d_HTv, cap_mask,
                              d_Ok, d_Ovr, d_Ovs,
                              out_cap, d_cursor);
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float probe_ms = 0.f;
    CK(cudaEventElapsedTime(&probe_ms, e0, e1));
    unsigned long long h_hits = 0;
    CK(cudaMemcpy(&h_hits, d_cursor, sizeof(h_hits), cudaMemcpyDeviceToHost));

    // ----- report ------------------------------------------------------
    const uint64_t build_bytes = cfg.build_rows * 2 * sizeof(uint32_t);
    const uint64_t probe_bytes = cfg.probe_rows * sizeof(uint32_t);
    std::printf("\n%-22s %10s %12s %10s\n",
                "phase", "wall_ms", "GB/s", "ops/s");
    std::printf("%-22s %10.3f %12.3f %10.3e\n",
                "build (R inserts)", build_ms,
                rate_gbps(build_bytes, build_ms),
                cfg.build_rows / (build_ms / 1e3));
    std::printf("%-22s %10.3f %12.3f %10.3e   (hits=%llu count-path)\n",
                "probe count-only", pcount_ms,
                rate_gbps(probe_bytes, pcount_ms),
                cfg.probe_rows / (pcount_ms / 1e3),
                h_hits_count);
    std::printf("%-22s %10.3f %12.3f %10.3e   (hits=%llu materialised)\n",
                "probe + materialise", probe_ms,
                rate_gbps(probe_bytes, probe_ms),
                cfg.probe_rows / (probe_ms / 1e3),
                h_hits);
    std::printf("%-22s %10.3f\n",
                "total (build+probe)", build_ms + probe_ms);

    // ----- CSV ---------------------------------------------------------
    if (cfg.csv) {
        FILE* fp = std::fopen(cfg.csv, "a");
        if (fp) {
            std::fseek(fp, 0, SEEK_END);
            if (std::ftell(fp) == 0) {
                std::fprintf(fp, "phase,build_rows,probe_rows,match_pct,ht_cap,"
                                  "wall_ms,gbps,ops_per_sec,hits\n");
            }
            std::fprintf(fp, "\"build\",%llu,%llu,%d,%llu,%.6f,%.6f,%.6e,%llu\n",
                         (unsigned long long)cfg.build_rows,
                         (unsigned long long)cfg.probe_rows,
                         cfg.match_pct, (unsigned long long)cap,
                         build_ms, rate_gbps(build_bytes, build_ms),
                         cfg.build_rows / (build_ms / 1e3),
                         (unsigned long long)cfg.build_rows);
            std::fprintf(fp, "\"probe_count\",%llu,%llu,%d,%llu,%.6f,%.6f,%.6e,%llu\n",
                         (unsigned long long)cfg.build_rows,
                         (unsigned long long)cfg.probe_rows,
                         cfg.match_pct, (unsigned long long)cap,
                         pcount_ms, rate_gbps(probe_bytes, pcount_ms),
                         cfg.probe_rows / (pcount_ms / 1e3),
                         h_hits_count);
            std::fprintf(fp, "\"probe_materialise\",%llu,%llu,%d,%llu,%.6f,%.6f,%.6e,%llu\n",
                         (unsigned long long)cfg.build_rows,
                         (unsigned long long)cfg.probe_rows,
                         cfg.match_pct, (unsigned long long)cap,
                         probe_ms, rate_gbps(probe_bytes, probe_ms),
                         cfg.probe_rows / (probe_ms / 1e3),
                         h_hits);
            std::fclose(fp);
        }
    }

    CK(cudaFree(d_Rk));
    CK(cudaFree(d_Rv));
    CK(cudaFree(d_Sk));
    CK(cudaFree(d_HTk));
    CK(cudaFree(d_HTv));
    CK(cudaFree(d_Ok));
    CK(cudaFree(d_Ovr));
    CK(cudaFree(d_Ovs));
    CK(cudaFree(d_cursor));
    std::printf("\nDONE\n");
    return 0;
}
