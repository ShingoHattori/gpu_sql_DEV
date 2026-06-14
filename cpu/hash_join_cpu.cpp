// hash_join_cpu.cpp -- CPU baseline for join/hash_join.cu.
// Same workload shape, same open-addressing HT, same splitmix hash,
// same key universe.  Pure in-memory; no I/O.  Single source: -O3
// with optional OpenMP.
//
// Build:  see ../Makefile
// Run:    ./hash_join_cpu [--build-rows N] [--probe-rows N]
//                         [--match-pct P] [--ht-load F]
//                         [--threads T]      // 0 -> hw threads
//                         [--csv FILE]

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#ifdef _OPENMP
  #include <omp.h>
#endif

static constexpr uint32_t EMPTY_KEY = 0xFFFFFFFFu;

static inline uint32_t splitmix(uint32_t k) {
    uint32_t h = k * 0x9E3779B9u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return h;
}

static inline uint32_t xorshift32(uint32_t& s) {
    uint32_t x = s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    s = x ? x : 1;
    return s;
}

struct Cfg {
    uint64_t build_rows = 1ull << 22;
    uint64_t probe_rows = 1ull << 24;
    int      match_pct  = 50;
    double   ht_load    = 0.5;
    int      threads    = 0;
    const char* csv = nullptr;
};

static double rate_gbps(uint64_t bytes, double ms) {
    return (static_cast<double>(bytes) / 1e9) / (ms / 1e3);
}

static double now_ms() {
    using clk = std::chrono::high_resolution_clock;
    auto t = clk::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(t).count() / 1e6;
}

int main(int argc, char** argv) {
    Cfg cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* k) {
            return (a == k && i + 1 < argc) ? std::string(argv[++i]) : std::string();
        };
        std::string v;
        if (!(v = need("--build-rows")).empty())   cfg.build_rows = std::strtoull(v.c_str(), 0, 0);
        else if (!(v = need("--probe-rows")).empty()) cfg.probe_rows = std::strtoull(v.c_str(), 0, 0);
        else if (!(v = need("--match-pct")).empty())  cfg.match_pct = std::atoi(v.c_str());
        else if (!(v = need("--ht-load")).empty())    cfg.ht_load = std::atof(v.c_str());
        else if (!(v = need("--threads")).empty())    cfg.threads = std::atoi(v.c_str());
        else if (!(v = need("--csv")).empty())        cfg.csv = strdup(v.c_str());
    }

    if (cfg.threads <= 0) {
        cfg.threads = static_cast<int>(std::thread::hardware_concurrency());
        if (cfg.threads <= 0) cfg.threads = 1;
    }
#ifdef _OPENMP
    omp_set_num_threads(cfg.threads);
#endif

    uint64_t cap = 1;
    while (static_cast<double>(cfg.build_rows) / static_cast<double>(cap) > cfg.ht_load) cap <<= 1;
    const uint32_t cap_mask = static_cast<uint32_t>(cap - 1);
    const uint32_t key_universe = static_cast<uint32_t>(cfg.build_rows * 4);

    std::printf("cpu_baseline threads=%d  build_rows=%llu probe_rows=%llu match_pct=%d ht_cap=%llu (load=%.3f)\n",
                cfg.threads,
                (unsigned long long)cfg.build_rows,
                (unsigned long long)cfg.probe_rows,
                cfg.match_pct,
                (unsigned long long)cap,
                static_cast<double>(cfg.build_rows) / static_cast<double>(cap));

    // ----- allocate ----------------------------------------------------
    std::vector<uint32_t> R_keys(cfg.build_rows), R_vals(cfg.build_rows);
    std::vector<uint32_t> S_keys(cfg.probe_rows);
    // Use std::atomic<uint32_t> arrays for the HT so writers race lock-free.
    std::vector<std::atomic<uint32_t>> HT_keys(cap), HT_vals(cap);
    for (uint64_t i = 0; i < cap; ++i) {
        HT_keys[i].store(EMPTY_KEY, std::memory_order_relaxed);
        HT_vals[i].store(0,         std::memory_order_relaxed);
    }
    std::vector<uint32_t> O_keys(cfg.probe_rows), O_vr(cfg.probe_rows), O_vs(cfg.probe_rows);

    // ----- generate (mirrors the GPU generator) ----------------------
    auto gen_ms_0 = now_ms();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (long long i = 0; i < (long long)cfg.build_rows; ++i) {
        uint32_t st = 0xC0FFEEu ^ static_cast<uint32_t>(i);
        if (st == 0) st = 1;
        uint32_t k = xorshift32(st) % key_universe;
        if (k == EMPTY_KEY) k = 0;
        R_keys[i] = k;
        R_vals[i] = static_cast<uint32_t>(i);
    }
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (long long i = 0; i < (long long)cfg.probe_rows; ++i) {
        uint32_t st = 0xDEADBEEFu ^ static_cast<uint32_t>(i) ^ 0xCAFEBABEu;
        if (st == 0) st = 1;
        uint32_t r = xorshift32(st);
        uint32_t k;
        if ((r % 10000u) < (uint32_t)(cfg.match_pct * 100)) {
            k = xorshift32(st) % key_universe;
        } else {
            k = key_universe + (xorshift32(st) % key_universe);
        }
        if (k == EMPTY_KEY) k = 0;
        S_keys[i] = k;
    }
    auto gen_ms = now_ms() - gen_ms_0;

    // ----- build -------------------------------------------------------
    auto build_t0 = now_ms();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (long long i = 0; i < (long long)cfg.build_rows; ++i) {
        uint32_t k = R_keys[i];
        if (k == EMPTY_KEY) continue;
        uint32_t v = R_vals[i];
        uint32_t h = splitmix(k) & cap_mask;
        for (uint32_t p = 0; p < 64; ++p) {
            uint32_t slot = (h + p) & cap_mask;
            uint32_t expected = EMPTY_KEY;
            if (HT_keys[slot].compare_exchange_strong(expected, k,
                                                      std::memory_order_acq_rel,
                                                      std::memory_order_acquire)) {
                HT_vals[slot].store(v, std::memory_order_release);
                break;
            }
            if (expected == k) {
                HT_vals[slot].store(v, std::memory_order_release);
                break;
            }
        }
    }
    double build_ms = now_ms() - build_t0;

    // ----- probe count-only -------------------------------------------
    std::atomic<unsigned long long> hits_count{0};
    auto pcount_t0 = now_ms();
#ifdef _OPENMP
    #pragma omp parallel
    {
        unsigned long long local = 0;
        #pragma omp for schedule(static)
        for (long long i = 0; i < (long long)cfg.probe_rows; ++i) {
            uint32_t k = S_keys[i];
            if (k == EMPTY_KEY) continue;
            uint32_t h = splitmix(k) & cap_mask;
            for (uint32_t p = 0; p < 64; ++p) {
                uint32_t slot = (h + p) & cap_mask;
                uint32_t hk = HT_keys[slot].load(std::memory_order_acquire);
                if (hk == EMPTY_KEY) break;
                if (hk == k) { ++local; break; }
            }
        }
        hits_count.fetch_add(local, std::memory_order_relaxed);
    }
#else
    {
        unsigned long long local = 0;
        for (long long i = 0; i < (long long)cfg.probe_rows; ++i) {
            uint32_t k = S_keys[i];
            if (k == EMPTY_KEY) continue;
            uint32_t h = splitmix(k) & cap_mask;
            for (uint32_t p = 0; p < 64; ++p) {
                uint32_t slot = (h + p) & cap_mask;
                uint32_t hk = HT_keys[slot].load(std::memory_order_acquire);
                if (hk == EMPTY_KEY) break;
                if (hk == k) { ++local; break; }
            }
        }
        hits_count.fetch_add(local, std::memory_order_relaxed);
    }
#endif
    double pcount_ms = now_ms() - pcount_t0;

    // ----- probe + materialise ---------------------------------------
    std::atomic<unsigned long long> cursor{0};
    auto probe_t0 = now_ms();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (long long i = 0; i < (long long)cfg.probe_rows; ++i) {
        uint32_t k = S_keys[i];
        if (k == EMPTY_KEY) continue;
        uint32_t h = splitmix(k) & cap_mask;
        for (uint32_t p = 0; p < 64; ++p) {
            uint32_t slot = (h + p) & cap_mask;
            uint32_t hk = HT_keys[slot].load(std::memory_order_acquire);
            if (hk == EMPTY_KEY) break;
            if (hk == k) {
                unsigned long long pos = cursor.fetch_add(1, std::memory_order_relaxed);
                if (pos < cfg.probe_rows) {
                    O_keys[pos] = k;
                    O_vr[pos]   = HT_vals[slot].load(std::memory_order_acquire);
                    O_vs[pos]   = static_cast<uint32_t>(i);
                }
                break;
            }
        }
    }
    double probe_ms = now_ms() - probe_t0;
    unsigned long long hits_mat = cursor.load();

    const uint64_t build_bytes = cfg.build_rows * 2 * sizeof(uint32_t);
    const uint64_t probe_bytes = cfg.probe_rows * sizeof(uint32_t);
    std::printf("\n%-22s %10s %12s %10s\n",
                "phase", "wall_ms", "GB/s", "ops/s");
    std::printf("%-22s %10.3f\n", "data gen", gen_ms);
    std::printf("%-22s %10.3f %12.3f %10.3e\n",
                "build (R inserts)", build_ms,
                rate_gbps(build_bytes, build_ms),
                cfg.build_rows / (build_ms / 1e3));
    std::printf("%-22s %10.3f %12.3f %10.3e   (hits=%llu)\n",
                "probe count-only", pcount_ms,
                rate_gbps(probe_bytes, pcount_ms),
                cfg.probe_rows / (pcount_ms / 1e3),
                (unsigned long long)hits_count.load());
    std::printf("%-22s %10.3f %12.3f %10.3e   (hits=%llu)\n",
                "probe + materialise", probe_ms,
                rate_gbps(probe_bytes, probe_ms),
                cfg.probe_rows / (probe_ms / 1e3),
                hits_mat);
    std::printf("%-22s %10.3f\n",
                "total (build+probe)", build_ms + probe_ms);

    if (cfg.csv) {
        FILE* fp = std::fopen(cfg.csv, "a");
        if (fp) {
            std::fseek(fp, 0, SEEK_END);
            if (std::ftell(fp) == 0) {
                std::fprintf(fp, "phase,threads,build_rows,probe_rows,match_pct,ht_cap,wall_ms,gbps,ops_per_sec,hits\n");
            }
            std::fprintf(fp, "\"build\",%d,%llu,%llu,%d,%llu,%.6f,%.6f,%.6e,%llu\n",
                         cfg.threads,
                         (unsigned long long)cfg.build_rows,
                         (unsigned long long)cfg.probe_rows,
                         cfg.match_pct, (unsigned long long)cap,
                         build_ms, rate_gbps(build_bytes, build_ms),
                         cfg.build_rows / (build_ms / 1e3),
                         (unsigned long long)cfg.build_rows);
            std::fprintf(fp, "\"probe_count\",%d,%llu,%llu,%d,%llu,%.6f,%.6f,%.6e,%llu\n",
                         cfg.threads,
                         (unsigned long long)cfg.build_rows,
                         (unsigned long long)cfg.probe_rows,
                         cfg.match_pct, (unsigned long long)cap,
                         pcount_ms, rate_gbps(probe_bytes, pcount_ms),
                         cfg.probe_rows / (pcount_ms / 1e3),
                         (unsigned long long)hits_count.load());
            std::fprintf(fp, "\"probe_materialise\",%d,%llu,%llu,%d,%llu,%.6f,%.6f,%.6e,%llu\n",
                         cfg.threads,
                         (unsigned long long)cfg.build_rows,
                         (unsigned long long)cfg.probe_rows,
                         cfg.match_pct, (unsigned long long)cap,
                         probe_ms, rate_gbps(probe_bytes, probe_ms),
                         cfg.probe_rows / (probe_ms / 1e3),
                         hits_mat);
            std::fclose(fp);
        }
    }
    std::printf("\nDONE\n");
    return 0;
}
