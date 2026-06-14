// ssb_q21_cpu.cpp -- CPU baseline for SSB Q2.1.  Same algorithm as
// ssb_q21.cu (build 3 dim HTs, scan LINEORDER, group by year x brand,
// sum revenue), same splitmix hash, same open-addressing layout.
// std::atomic<uint64_t> CAS for HT inserts, std::atomic<uint64_t>
// fetch_add for output aggregation.  OpenMP parallel everywhere.
//
// Goal: show the CPU/GPU gap on a 4-table multi-join workload.

#include "../ssb/ssb_schema.h"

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
    h ^= h >> 16; h *= 0x85EBCA6Bu; h ^= h >> 13;
    h *= 0xC2B2AE35u; h ^= h >> 16; return h;
}
static inline uint32_t xorshift32(uint32_t& s) {
    uint32_t x = s; x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    s = x ? x : 1; return s;
}
static double now_ms() {
    using clk = std::chrono::high_resolution_clock;
    auto t = clk::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(t).count() / 1e6;
}

struct Cfg {
    double      sf   = 10.0;
    uint8_t     cat_target = 1;
    uint8_t     reg_target = 1;
    int         threads = 0;
    const char* csv = nullptr;
};

int main(int argc, char** argv) {
    Cfg cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* k) {
            return (a == k && i + 1 < argc) ? std::string(argv[++i]) : std::string();
        };
        std::string v;
        if (!(v = need("--sf")).empty()) cfg.sf = std::atof(v.c_str());
        else if (!(v = need("--cat")).empty()) cfg.cat_target = (uint8_t)std::atoi(v.c_str());
        else if (!(v = need("--reg")).empty()) cfg.reg_target = (uint8_t)std::atoi(v.c_str());
        else if (!(v = need("--threads")).empty()) cfg.threads = std::atoi(v.c_str());
        else if (!(v = need("--csv")).empty()) cfg.csv = strdup(v.c_str());
    }
    if (cfg.threads <= 0) {
        cfg.threads = (int)std::thread::hardware_concurrency();
        if (cfg.threads <= 0) cfg.threads = 1;
    }
#ifdef _OPENMP
    omp_set_num_threads(cfg.threads);
#endif

    const uint64_t n_lo = ssb::lineorder_rows_for_sf(cfg.sf);
    const uint32_t n_dt = ssb::SSB_DATE_ROWS;
    const uint32_t n_pa = ssb::SSB_PART_ROWS;
    const uint32_t n_su = (uint32_t)ssb::supp_rows_for_sf(cfg.sf);
    const uint32_t n_cu = (uint32_t)ssb::cust_rows_for_sf(cfg.sf);

    std::printf("ssb_q21_cpu threads=%d sf=%.1f n_LO=%llu n_DT=%u n_P=%u n_S=%u\n",
                cfg.threads, cfg.sf,
                (unsigned long long)n_lo, n_dt, n_pa, n_su);

    auto pow2 = [](uint32_t needed){ uint32_t c=1; while(c<needed)c<<=1; return c; };
    const uint32_t cap_p = pow2(n_pa * 2);
    const uint32_t cap_s = pow2(n_su * 2);
    const uint32_t cap_d = pow2(n_dt * 2);
    const uint32_t cm_p = cap_p - 1, cm_s = cap_s - 1, cm_d = cap_d - 1;

    // ----- generate (matches GPU gen pattern) -------------------------
    auto gen_t0 = now_ms();
    std::vector<uint32_t> dkey(n_dt), dyear(n_dt);
    for (uint32_t i = 0; i < n_dt; ++i) {
        uint32_t y = i / 365u; uint32_t d = i % 365u;
        dkey[i]  = (ssb::SSB_DATE_YEAR_BASE + y) * 10000u + (d / 31u + 1u) * 100u + (d % 31u + 1u);
        dyear[i] = ssb::SSB_DATE_YEAR_BASE + y;
    }
    std::vector<uint32_t> pkey(n_pa);
    std::vector<uint8_t>  pcat(n_pa), pbrand(n_pa);
    for (uint32_t i = 0; i < n_pa; ++i) {
        pkey[i]   = i + 1;
        pcat[i]   = (uint8_t)(1u + (i % ssb::SSB_PART_CAT_N));
        pbrand[i] = (uint8_t)(1u + (i % ssb::SSB_PART_BRAND_N));
    }
    std::vector<uint32_t> skey(n_su);
    std::vector<uint8_t>  sreg(n_su);
    for (uint32_t i = 0; i < n_su; ++i) {
        skey[i] = i + 1;
        sreg[i] = (uint8_t)(1u + (i % ssb::SSB_REGION_N));
    }
    std::vector<uint32_t> lo_od(n_lo), lo_pk(n_lo), lo_sk(n_lo), lo_rev(n_lo);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (long long i = 0; i < (long long)n_lo; ++i) {
        uint32_t st = 0xACE10001u ^ (uint32_t)i; if (st == 0) st = 1;
        uint32_t r1 = xorshift32(st);
        xorshift32(st); xorshift32(st); xorshift32(st);
        uint32_t r5 = xorshift32(st);
        uint32_t r6 = xorshift32(st);
        xorshift32(st);
        uint32_t r8 = xorshift32(st);
        lo_od [i] = dkey[r1 % n_dt];
        lo_pk [i] = 1u + (r5 % n_pa);
        lo_sk [i] = 1u + (r6 % n_su);
        lo_rev[i] = 100u + (r8 % 1000000u);
    }
    double gen_ms = now_ms() - gen_t0;

    // ----- HT alloc + build -------------------------------------------
    std::vector<std::atomic<uint32_t>> ht_p_key(cap_p), ht_s_key(cap_s), ht_d_key(cap_d);
    std::vector<uint8_t>  ht_p_brand(cap_p);
    std::vector<uint16_t> ht_d_yoff(cap_d);
    for (auto& a : ht_p_key) a.store(EMPTY_KEY, std::memory_order_relaxed);
    for (auto& a : ht_s_key) a.store(EMPTY_KEY, std::memory_order_relaxed);
    for (auto& a : ht_d_key) a.store(EMPTY_KEY, std::memory_order_relaxed);

    auto build_t0 = now_ms();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (long long i = 0; i < (long long)n_pa; ++i) {
        if (pcat[i] != cfg.cat_target) continue;
        uint32_t k = pkey[i]; uint8_t b = pbrand[i];
        uint32_t h = splitmix(k) & cm_p;
        for (uint32_t p = 0; p < 64; ++p) {
            uint32_t slot = (h + p) & cm_p;
            uint32_t expected = EMPTY_KEY;
            if (ht_p_key[slot].compare_exchange_strong(expected, k,
                    std::memory_order_acq_rel, std::memory_order_acquire)) {
                ht_p_brand[slot] = b; break;
            }
            if (expected == k) { ht_p_brand[slot] = b; break; }
        }
    }
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (long long i = 0; i < (long long)n_su; ++i) {
        if (sreg[i] != cfg.reg_target) continue;
        uint32_t k = skey[i];
        uint32_t h = splitmix(k) & cm_s;
        for (uint32_t p = 0; p < 64; ++p) {
            uint32_t slot = (h + p) & cm_s;
            uint32_t expected = EMPTY_KEY;
            if (ht_s_key[slot].compare_exchange_strong(expected, k,
                    std::memory_order_acq_rel, std::memory_order_acquire)) break;
            if (expected == k) break;
        }
    }
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (long long i = 0; i < (long long)n_dt; ++i) {
        uint32_t k = dkey[i];
        uint16_t yo = (uint16_t)(dyear[i] - ssb::SSB_DATE_YEAR_BASE);
        uint32_t h = splitmix(k) & cm_d;
        for (uint32_t p = 0; p < 64; ++p) {
            uint32_t slot = (h + p) & cm_d;
            uint32_t expected = EMPTY_KEY;
            if (ht_d_key[slot].compare_exchange_strong(expected, k,
                    std::memory_order_acq_rel, std::memory_order_acquire)) {
                ht_d_yoff[slot] = yo; break;
            }
            if (expected == k) { ht_d_yoff[slot] = yo; break; }
        }
    }
    double build_ms = now_ms() - build_t0;

    // ----- probe -------------------------------------------------------
    const uint32_t years  = ssb::SSB_DATE_YEARS;
    const uint32_t brands = ssb::SSB_PART_BRAND_N;
    const uint32_t groups = years * brands;
    std::vector<std::atomic<uint64_t>> out_groups(groups);
    for (auto& a : out_groups) a.store(0, std::memory_order_relaxed);

    auto probe_t0 = now_ms();
#ifdef _OPENMP
    #pragma omp parallel
    {
        std::vector<uint64_t> local(groups, 0);
        #pragma omp for schedule(static)
        for (long long i = 0; i < (long long)n_lo; ++i) {
            uint32_t pk = lo_pk[i];
            uint32_t hp = splitmix(pk) & cm_p;
            uint8_t brand = 0; bool hit_p = false;
            for (uint32_t p = 0; p < 64; ++p) {
                uint32_t slot = (hp + p) & cm_p;
                uint32_t k = ht_p_key[slot].load(std::memory_order_acquire);
                if (k == EMPTY_KEY) break;
                if (k == pk) { brand = ht_p_brand[slot]; hit_p = true; break; }
            }
            if (!hit_p) continue;
            uint32_t sk = lo_sk[i];
            uint32_t hs = splitmix(sk) & cm_s;
            bool hit_s = false;
            for (uint32_t p = 0; p < 64; ++p) {
                uint32_t slot = (hs + p) & cm_s;
                uint32_t k = ht_s_key[slot].load(std::memory_order_acquire);
                if (k == EMPTY_KEY) break;
                if (k == sk) { hit_s = true; break; }
            }
            if (!hit_s) continue;
            uint32_t od = lo_od[i];
            uint32_t hd = splitmix(od) & cm_d;
            uint16_t yo = 0; bool hit_d = false;
            for (uint32_t p = 0; p < 64; ++p) {
                uint32_t slot = (hd + p) & cm_d;
                uint32_t k = ht_d_key[slot].load(std::memory_order_acquire);
                if (k == EMPTY_KEY) break;
                if (k == od) { yo = ht_d_yoff[slot]; hit_d = true; break; }
            }
            if (!hit_d) continue;
            uint32_t g = (uint32_t)yo * brands + (brand - 1);
            if (g < groups) local[g] += lo_rev[i];
        }
        for (uint32_t g = 0; g < groups; ++g) {
            if (local[g])
                out_groups[g].fetch_add(local[g], std::memory_order_relaxed);
        }
    }
#endif
    double probe_ms = now_ms() - probe_t0;

    uint64_t total = 0;
    int nonzero = 0;
    for (auto& a : out_groups) {
        uint64_t v = a.load();
        total += v;
        if (v) ++nonzero;
    }

    const uint64_t probe_scan_bytes = n_lo * (sizeof(uint32_t) * 4);
    double probe_gbps = (probe_scan_bytes / 1e9) / (probe_ms / 1e3);

    std::printf("\n%-22s %12s\n", "phase", "wall_ms");
    std::printf("%-22s %12.3f\n", "data gen", gen_ms);
    std::printf("%-22s %12.3f\n", "build (3 HTs)", build_ms);
    std::printf("%-22s %12.3f   probe scan %.3f GB/s  (LO scan %.3f GB)\n",
                "probe Q2.1", probe_ms, probe_gbps, probe_scan_bytes / 1e9);
    std::printf("total revenue = %llu  nonzero_groups = %d / %u\n",
                (unsigned long long)total, nonzero, groups);
    std::printf("end-to-end (build + probe) = %.3f ms\n", build_ms + probe_ms);

    if (cfg.csv) {
        FILE* fp = std::fopen(cfg.csv, "a");
        if (fp) {
            std::fseek(fp, 0, SEEK_END);
            if (std::ftell(fp) == 0) {
                std::fprintf(fp, "query,mode,threads,sf,n_lo,build_ms,probe_ms,probe_gbps,total,end_to_end_ms\n");
            }
            std::fprintf(fp, "\"Q2.1\",\"cpu\",%d,%.3f,%llu,%.3f,%.3f,%.3f,%llu,%.3f\n",
                         cfg.threads, cfg.sf, (unsigned long long)n_lo,
                         build_ms, probe_ms, probe_gbps,
                         (unsigned long long)total,
                         build_ms + probe_ms);
            std::fclose(fp);
        }
    }
    std::printf("DONE\n");
    return 0;
}
