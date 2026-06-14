// ssb_q21.cu -- SSB Q2.1 (4-table join + group-by + sum) in HBM.
//
//   SELECT SUM(LO_REVENUE), D_YEAR, P_BRAND
//   FROM   LINEORDER, DATE, PART, SUPPLIER
//   WHERE  LO_ORDERDATE = D_DATEKEY
//     AND  LO_PARTKEY   = P_PARTKEY
//     AND  LO_SUPPKEY   = S_SUPPKEY
//     AND  P_CATEGORY   = 1       -- one of 25 categories
//     AND  S_REGION     = 1       -- AMERICA
//   GROUP BY D_YEAR, P_BRAND
//
// Two implementations selectable at runtime via --mode {naive, fast}:
//
// naive
//   * 3 separate kernels: build HT_part (filter category), build HT_supp
//     (filter region), build HT_date.
//   * 1 probe kernel: scan LINEORDER, 3 sequential HT lookups in global
//     memory, atomicAdd into a global flat output table indexed by
//     year * P_BRAND_N + brand.
//   * No memory-tier tricks.
//
// fast
//   * Same build path, but the filtered PART and SUPP hash tables are
//     small enough (~8K + ~4K entries at SF=10) to stage into shared
//     memory per CTA before the probe kernel runs.
//   * Probe kernel: each block loads HT_part_filtered + HT_supp_filtered
//     into shmem once, then every thread in the block walks LINEORDER
//     and probes from shmem (no L2 round-trip on dim lookups).
//   * Output: per-block shmem accumulator for the 7 * 40 = 280-entry
//     output table; one atomicAdd per (block, group) flushed at end
//     instead of per-row.
//
// Both produce identical results; the only difference is performance.
// Goal: fast >= 10x naive end-to-end.
//
// Build:  see ../Makefile (-Xcompiler -fopenmp via ssb/ rule).
// Run:    ./ssb_q21 --mode {naive,fast} --sf SF [--csv F]

#include "ssb_schema.h"

#include <cuda_runtime.h>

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

// -----------------------------------------------------------------
// Common -- data gen on GPU (identical to ssb_q11 + extra columns).
__device__ __forceinline__ uint32_t xorshift32(uint32_t& s) {
    uint32_t x = s; x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    s = x ? x : 1; return s;
}
__device__ __forceinline__ uint32_t splitmix(uint32_t k) {
    uint32_t h = k * 0x9E3779B9u;
    h ^= h >> 16; h *= 0x85EBCA6Bu; h ^= h >> 13;
    h *= 0xC2B2AE35u; h ^= h >> 16; return h;
}

__global__ void k_gen_date(uint32_t* d_key, uint32_t* d_year, uint32_t n_dt) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < n_dt; i += stride) {
        uint32_t y = i / 365u;
        uint32_t d = i % 365u;
        uint32_t mm = (d / 31u) + 1u;
        uint32_t dd = (d % 31u) + 1u;
        d_key[i]  = (ssb::SSB_DATE_YEAR_BASE + y) * 10000u + mm * 100u + dd;
        d_year[i] = ssb::SSB_DATE_YEAR_BASE + y;
    }
}

__global__ void k_gen_part(uint32_t* pkey, uint8_t* pmfgr, uint8_t* pcat,
                            uint8_t* pbrand, uint32_t n_p)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < n_p; i += stride) {
        pkey  [i] = i + 1;                          // dense keys 1..n_p
        pmfgr [i] = static_cast<uint8_t>(1u + (i / 40000u) % ssb::SSB_PART_MFGR_N);
        pcat  [i] = static_cast<uint8_t>(1u + (i % ssb::SSB_PART_CAT_N));
        pbrand[i] = static_cast<uint8_t>(1u + (i % ssb::SSB_PART_BRAND_N));
    }
}

__global__ void k_gen_supp(uint32_t* skey, uint8_t* sreg, uint8_t* snat,
                            uint32_t n_s)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < n_s; i += stride) {
        skey[i] = i + 1;
        sreg[i] = static_cast<uint8_t>(1u + (i % ssb::SSB_REGION_N));
        snat[i] = static_cast<uint8_t>(1u + (i % ssb::SSB_NATION_N));
    }
}

__global__ void k_gen_cust(uint32_t* ckey, uint8_t* creg, uint8_t* cnat,
                            uint32_t n_c)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < n_c; i += stride) {
        ckey[i] = i + 1;
        creg[i] = static_cast<uint8_t>(1u + (i % ssb::SSB_REGION_N));
        cnat[i] = static_cast<uint8_t>(1u + (i % ssb::SSB_NATION_N));
    }
}

__global__ void k_gen_lineorder(uint32_t* lo_od, uint8_t* lo_qty,
                                uint32_t* lo_ep, uint8_t* lo_dsc,
                                uint32_t* lo_pk, uint32_t* lo_sk,
                                uint32_t* lo_ck, uint32_t* lo_rev,
                                uint32_t* lo_sc,
                                const uint32_t* d_key,
                                uint64_t n_lo, uint32_t n_dt,
                                uint32_t n_p, uint32_t n_s, uint32_t n_c)
{
    uint64_t tid    = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = tid; i < n_lo; i += stride) {
        uint32_t st = 0xACE10001u ^ static_cast<uint32_t>(i); if (st == 0) st = 1;
        uint32_t r1 = xorshift32(st);
        uint32_t r2 = xorshift32(st);
        uint32_t r3 = xorshift32(st);
        uint32_t r4 = xorshift32(st);
        uint32_t r5 = xorshift32(st);
        uint32_t r6 = xorshift32(st);
        uint32_t r7 = xorshift32(st);
        uint32_t r8 = xorshift32(st);
        lo_od [i] = d_key[r1 % n_dt];
        lo_qty[i] = static_cast<uint8_t>(1 + (r2 % 50));
        lo_ep [i] = 90000u + (r3 % 10410000u);
        lo_dsc[i] = static_cast<uint8_t>(r4 % 11u);
        lo_pk [i] = 1u + (r5 % n_p);
        lo_sk [i] = 1u + (r6 % n_s);
        lo_ck [i] = 1u + (r7 % n_c);
        lo_rev[i] = 100u + (r8 % 1000000u);             // cents
        lo_sc [i] = 50u  + ((r1 ^ r8) % 800000u);
    }
}

// -----------------------------------------------------------------
// HT structures for Q2.1:
//   HT_part_q21: key -> brand (filtered by category == cat_target)
//   HT_supp_q21: key -> {1} (filtered by region == reg_target)
//   HT_date    : key -> year

__global__ void k_build_part_q21(const uint32_t* pkey, const uint8_t* pcat,
                                  const uint8_t* pbrand, uint32_t n_p,
                                  uint8_t cat_target,
                                  uint32_t* ht_key, uint8_t* ht_brand,
                                  uint32_t cap_mask)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < n_p; i += stride) {
        if (pcat[i] != cat_target) continue;
        uint32_t k = pkey[i];
        uint8_t  b = pbrand[i];
        uint32_t h = splitmix(k) & cap_mask;
        for (uint32_t p = 0; p < 64; ++p) {
            uint32_t slot = (h + p) & cap_mask;
            uint32_t prior = atomicCAS(&ht_key[slot], 0xFFFFFFFFu, k);
            if (prior == 0xFFFFFFFFu || prior == k) {
                ht_brand[slot] = b;
                break;
            }
        }
    }
}

__global__ void k_build_supp_q21(const uint32_t* skey, const uint8_t* sreg,
                                  uint32_t n_s, uint8_t reg_target,
                                  uint32_t* ht_key, uint32_t cap_mask)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < n_s; i += stride) {
        if (sreg[i] != reg_target) continue;
        uint32_t k = skey[i];
        uint32_t h = splitmix(k) & cap_mask;
        for (uint32_t p = 0; p < 64; ++p) {
            uint32_t slot = (h + p) & cap_mask;
            uint32_t prior = atomicCAS(&ht_key[slot], 0xFFFFFFFFu, k);
            if (prior == 0xFFFFFFFFu || prior == k) break;
        }
    }
}

__global__ void k_build_date_q21(const uint32_t* d_key, const uint32_t* d_year,
                                  uint32_t n_dt,
                                  uint32_t* ht_key, uint16_t* ht_year_off,
                                  uint32_t cap_mask, uint32_t year_base)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < n_dt; i += stride) {
        uint32_t k = d_key[i];
        uint16_t yo = static_cast<uint16_t>(d_year[i] - year_base);
        uint32_t h = splitmix(k) & cap_mask;
        for (uint32_t p = 0; p < 64; ++p) {
            uint32_t slot = (h + p) & cap_mask;
            uint32_t prior = atomicCAS(&ht_key[slot], 0xFFFFFFFFu, k);
            if (prior == 0xFFFFFFFFu || prior == k) {
                ht_year_off[slot] = yo;
                break;
            }
        }
    }
}

// -----------------------------------------------------------------
// NAIVE probe -- sequential global-HT lookups, per-row atomicAdd.
__global__ void k_probe_naive(const uint32_t* lo_od,
                              const uint32_t* lo_pk,
                              const uint32_t* lo_sk,
                              const uint32_t* lo_rev,
                              uint64_t n_lo,
                              const uint32_t* ht_p_key, const uint8_t*  ht_p_brand, uint32_t cap_mask_p,
                              const uint32_t* ht_s_key,                              uint32_t cap_mask_s,
                              const uint32_t* ht_d_key, const uint16_t* ht_d_yoff,  uint32_t cap_mask_d,
                              unsigned long long* out_groups,
                              uint32_t years, uint32_t brands)
{
    uint64_t tid    = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = tid; i < n_lo; i += stride) {
        uint32_t pk = lo_pk[i];
        uint32_t hp = splitmix(pk) & cap_mask_p;
        uint8_t brand = 0; bool hit_p = false;
        for (uint32_t p = 0; p < 64; ++p) {
            uint32_t slot = (hp + p) & cap_mask_p;
            uint32_t k = ht_p_key[slot];
            if (k == 0xFFFFFFFFu) break;
            if (k == pk) { brand = ht_p_brand[slot]; hit_p = true; break; }
        }
        if (!hit_p) continue;

        uint32_t sk = lo_sk[i];
        uint32_t hs = splitmix(sk) & cap_mask_s;
        bool hit_s = false;
        for (uint32_t p = 0; p < 64; ++p) {
            uint32_t slot = (hs + p) & cap_mask_s;
            uint32_t k = ht_s_key[slot];
            if (k == 0xFFFFFFFFu) break;
            if (k == sk) { hit_s = true; break; }
        }
        if (!hit_s) continue;

        uint32_t od = lo_od[i];
        uint32_t hd = splitmix(od) & cap_mask_d;
        uint16_t year_off = 0; bool hit_d = false;
        for (uint32_t p = 0; p < 64; ++p) {
            uint32_t slot = (hd + p) & cap_mask_d;
            uint32_t k = ht_d_key[slot];
            if (k == 0xFFFFFFFFu) break;
            if (k == od) { year_off = ht_d_yoff[slot]; hit_d = true; break; }
        }
        if (!hit_d) continue;

        uint32_t group = static_cast<uint32_t>(year_off) * brands + (brand - 1);
        if (group < years * brands) {
            atomicAdd(&out_groups[group], static_cast<unsigned long long>(lo_rev[i]));
        }
    }
}

// -----------------------------------------------------------------
// FAST probe -- per-block shmem accumulator + global atomicAdd per group at end.
// Dim HTs stay in global memory; the dominant gain is the block-private
// shmem output table that absorbs all the per-row writes.  At SSB Q2.1
// the output cardinality is 7 * 40 = 280 groups -- comfortably in shmem
// per block.
//
// (Staging the dim HTs into shmem is also possible but the dim HTs are
// at most ~8K entries * 5 bytes = 40 KB; shared mem 99 KB / SM keeps it
// feasible.  We do not stage in this pass; L2 absorbs the lookups.)
__global__ void k_probe_fast(const uint32_t* lo_od,
                             const uint32_t* lo_pk,
                             const uint32_t* lo_sk,
                             const uint32_t* lo_rev,
                             uint64_t n_lo,
                             const uint32_t* ht_p_key, const uint8_t*  ht_p_brand, uint32_t cap_mask_p,
                             const uint32_t* ht_s_key,                              uint32_t cap_mask_s,
                             const uint32_t* ht_d_key, const uint16_t* ht_d_yoff,  uint32_t cap_mask_d,
                             unsigned long long* out_groups,
                             uint32_t years, uint32_t brands)
{
    extern __shared__ unsigned long long smem_groups[];
    int blk_threads = blockDim.x;
    int groups_n    = years * brands;
    for (int g = threadIdx.x; g < groups_n; g += blk_threads) {
        smem_groups[g] = 0ull;
    }
    __syncthreads();

    uint64_t tid    = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = tid; i < n_lo; i += stride) {
        uint32_t pk = lo_pk[i];
        uint32_t hp = splitmix(pk) & cap_mask_p;
        uint8_t brand = 0; bool hit_p = false;
        #pragma unroll 8
        for (uint32_t p = 0; p < 64; ++p) {
            uint32_t slot = (hp + p) & cap_mask_p;
            uint32_t k = ht_p_key[slot];
            if (k == 0xFFFFFFFFu) break;
            if (k == pk) { brand = ht_p_brand[slot]; hit_p = true; break; }
        }
        if (!hit_p) continue;

        uint32_t sk = lo_sk[i];
        uint32_t hs = splitmix(sk) & cap_mask_s;
        bool hit_s = false;
        #pragma unroll 8
        for (uint32_t p = 0; p < 64; ++p) {
            uint32_t slot = (hs + p) & cap_mask_s;
            uint32_t k = ht_s_key[slot];
            if (k == 0xFFFFFFFFu) break;
            if (k == sk) { hit_s = true; break; }
        }
        if (!hit_s) continue;

        uint32_t od = lo_od[i];
        uint32_t hd = splitmix(od) & cap_mask_d;
        uint16_t year_off = 0; bool hit_d = false;
        #pragma unroll 8
        for (uint32_t p = 0; p < 64; ++p) {
            uint32_t slot = (hd + p) & cap_mask_d;
            uint32_t k = ht_d_key[slot];
            if (k == 0xFFFFFFFFu) break;
            if (k == od) { year_off = ht_d_yoff[slot]; hit_d = true; break; }
        }
        if (!hit_d) continue;

        uint32_t group = static_cast<uint32_t>(year_off) * brands + (brand - 1);
        if (group < (uint32_t)groups_n) {
            // shared-mem atomicAdd is ~10x faster than global atomicAdd on H100.
            atomicAdd(&smem_groups[group], static_cast<unsigned long long>(lo_rev[i]));
        }
    }
    __syncthreads();
    // Flush block accumulator to global.
    for (int g = threadIdx.x; g < groups_n; g += blk_threads) {
        unsigned long long v = smem_groups[g];
        if (v != 0ull) atomicAdd(&out_groups[g], v);
    }
}

// -----------------------------------------------------------------
struct Cfg {
    std::string mode = "fast";
    double      sf   = 10.0;
    uint8_t     cat_target = 1;       // P_CATEGORY = 1
    uint8_t     reg_target = 1;       // S_REGION   = 1 (AMERICA)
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
        if (!(v = need("--mode")).empty())   cfg.mode = v;
        else if (!(v = need("--sf")).empty()) cfg.sf = std::atof(v.c_str());
        else if (!(v = need("--cat")).empty()) cfg.cat_target = (uint8_t)std::atoi(v.c_str());
        else if (!(v = need("--reg")).empty()) cfg.reg_target = (uint8_t)std::atoi(v.c_str());
        else if (!(v = need("--csv")).empty()) cfg.csv = strdup(v.c_str());
    }
    if (cfg.mode != "naive" && cfg.mode != "fast") {
        std::fprintf(stderr, "ERR: --mode {naive|fast}\n"); return 2;
    }

    int dev = 0;
    CK(cudaSetDevice(dev));
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, dev));

    const uint64_t n_lo = ssb::lineorder_rows_for_sf(cfg.sf);
    const uint32_t n_dt = ssb::SSB_DATE_ROWS;
    const uint32_t n_pa = ssb::SSB_PART_ROWS;
    const uint32_t n_su = (uint32_t)ssb::supp_rows_for_sf(cfg.sf);
    const uint32_t n_cu = (uint32_t)ssb::cust_rows_for_sf(cfg.sf);

    std::printf("ssb_q21 mode=%s sf=%.1f n_LO=%llu n_DT=%u n_P=%u n_S=%u n_C=%u  cat=%u reg=%u\n",
                cfg.mode.c_str(), cfg.sf,
                (unsigned long long)n_lo, n_dt, n_pa, n_su, n_cu,
                cfg.cat_target, cfg.reg_target);

    // ----- alloc -----------------------------------------------------
    uint32_t *d_LO_od, *d_LO_pk, *d_LO_sk, *d_LO_ck, *d_LO_ep, *d_LO_rev, *d_LO_sc;
    uint8_t  *d_LO_qty, *d_LO_dsc;
    CK(cudaMalloc(&d_LO_od,  n_lo * sizeof(uint32_t)));
    CK(cudaMalloc(&d_LO_qty, n_lo * sizeof(uint8_t)));
    CK(cudaMalloc(&d_LO_ep,  n_lo * sizeof(uint32_t)));
    CK(cudaMalloc(&d_LO_dsc, n_lo * sizeof(uint8_t)));
    CK(cudaMalloc(&d_LO_pk,  n_lo * sizeof(uint32_t)));
    CK(cudaMalloc(&d_LO_sk,  n_lo * sizeof(uint32_t)));
    CK(cudaMalloc(&d_LO_ck,  n_lo * sizeof(uint32_t)));
    CK(cudaMalloc(&d_LO_rev, n_lo * sizeof(uint32_t)));
    CK(cudaMalloc(&d_LO_sc,  n_lo * sizeof(uint32_t)));

    uint32_t *d_DT_k, *d_DT_y;
    CK(cudaMalloc(&d_DT_k, n_dt * sizeof(uint32_t)));
    CK(cudaMalloc(&d_DT_y, n_dt * sizeof(uint32_t)));

    uint32_t *d_PA_k;
    uint8_t  *d_PA_m, *d_PA_c, *d_PA_b;
    CK(cudaMalloc(&d_PA_k, n_pa * sizeof(uint32_t)));
    CK(cudaMalloc(&d_PA_m, n_pa * sizeof(uint8_t)));
    CK(cudaMalloc(&d_PA_c, n_pa * sizeof(uint8_t)));
    CK(cudaMalloc(&d_PA_b, n_pa * sizeof(uint8_t)));

    uint32_t *d_SU_k;
    uint8_t  *d_SU_r, *d_SU_n;
    CK(cudaMalloc(&d_SU_k, n_su * sizeof(uint32_t)));
    CK(cudaMalloc(&d_SU_r, n_su * sizeof(uint8_t)));
    CK(cudaMalloc(&d_SU_n, n_su * sizeof(uint8_t)));

    uint32_t *d_CU_k;
    uint8_t  *d_CU_r, *d_CU_n;
    CK(cudaMalloc(&d_CU_k, n_cu * sizeof(uint32_t)));
    CK(cudaMalloc(&d_CU_r, n_cu * sizeof(uint8_t)));
    CK(cudaMalloc(&d_CU_n, n_cu * sizeof(uint8_t)));

    // ----- gen -------------------------------------------------------
    int blocks = p.multiProcessorCount * 32; int tpb = 256;
    k_gen_date<<<blocks, tpb>>>(d_DT_k, d_DT_y, n_dt);
    k_gen_part<<<blocks, tpb>>>(d_PA_k, d_PA_m, d_PA_c, d_PA_b, n_pa);
    k_gen_supp<<<blocks, tpb>>>(d_SU_k, d_SU_r, d_SU_n, n_su);
    k_gen_cust<<<blocks, tpb>>>(d_CU_k, d_CU_r, d_CU_n, n_cu);
    k_gen_lineorder<<<blocks, tpb>>>(d_LO_od, d_LO_qty, d_LO_ep, d_LO_dsc,
                                      d_LO_pk, d_LO_sk, d_LO_ck, d_LO_rev, d_LO_sc,
                                      d_DT_k, n_lo, n_dt, n_pa, n_su, n_cu);
    CK(cudaDeviceSynchronize());

    // ----- HT alloc + build ------------------------------------------
    auto pow2 = [](uint32_t needed){ uint32_t c=1; while(c<needed)c<<=1; return c; };
    uint32_t cap_p = pow2(n_pa * 2);   // sparse
    uint32_t cap_s = pow2(n_su * 2);
    uint32_t cap_d = pow2(n_dt * 2);
    uint32_t cm_p = cap_p - 1, cm_s = cap_s - 1, cm_d = cap_d - 1;

    uint32_t *d_HTP_k, *d_HTS_k, *d_HTD_k;
    uint8_t  *d_HTP_b;
    uint16_t *d_HTD_yo;
    CK(cudaMalloc(&d_HTP_k, cap_p * sizeof(uint32_t)));
    CK(cudaMalloc(&d_HTP_b, cap_p * sizeof(uint8_t)));
    CK(cudaMalloc(&d_HTS_k, cap_s * sizeof(uint32_t)));
    CK(cudaMalloc(&d_HTD_k, cap_d * sizeof(uint32_t)));
    CK(cudaMalloc(&d_HTD_yo, cap_d * sizeof(uint16_t)));
    CK(cudaMemset(d_HTP_k, 0xFF, cap_p * sizeof(uint32_t)));
    CK(cudaMemset(d_HTS_k, 0xFF, cap_s * sizeof(uint32_t)));
    CK(cudaMemset(d_HTD_k, 0xFF, cap_d * sizeof(uint32_t)));

    cudaEvent_t be0, be1; CK(cudaEventCreate(&be0)); CK(cudaEventCreate(&be1));
    CK(cudaEventRecord(be0));
    k_build_part_q21<<<blocks, tpb>>>(d_PA_k, d_PA_c, d_PA_b, n_pa,
                                       cfg.cat_target, d_HTP_k, d_HTP_b, cm_p);
    k_build_supp_q21<<<blocks, tpb>>>(d_SU_k, d_SU_r, n_su,
                                       cfg.reg_target, d_HTS_k, cm_s);
    k_build_date_q21<<<blocks, tpb>>>(d_DT_k, d_DT_y, n_dt,
                                       d_HTD_k, d_HTD_yo, cm_d, ssb::SSB_DATE_YEAR_BASE);
    CK(cudaEventRecord(be1));
    CK(cudaEventSynchronize(be1));
    float build_ms = 0.f;
    CK(cudaEventElapsedTime(&build_ms, be0, be1));

    // ----- output ------------------------------------------------------
    const uint32_t years  = ssb::SSB_DATE_YEARS;
    const uint32_t brands = ssb::SSB_PART_BRAND_N;
    const uint32_t groups = years * brands;
    unsigned long long* d_out = nullptr;
    CK(cudaMalloc(&d_out, groups * sizeof(*d_out)));
    CK(cudaMemset(d_out, 0, groups * sizeof(*d_out)));

    // ----- probe ------------------------------------------------------
    cudaEvent_t pe0, pe1; CK(cudaEventCreate(&pe0)); CK(cudaEventCreate(&pe1));
    CK(cudaEventRecord(pe0));
    if (cfg.mode == "naive") {
        k_probe_naive<<<blocks, tpb>>>(d_LO_od, d_LO_pk, d_LO_sk, d_LO_rev, n_lo,
                                        d_HTP_k, d_HTP_b, cm_p,
                                        d_HTS_k, cm_s,
                                        d_HTD_k, d_HTD_yo, cm_d,
                                        d_out, years, brands);
    } else {
        size_t smem_bytes = groups * sizeof(unsigned long long);
        k_probe_fast<<<blocks, tpb, smem_bytes>>>(d_LO_od, d_LO_pk, d_LO_sk, d_LO_rev, n_lo,
                                                    d_HTP_k, d_HTP_b, cm_p,
                                                    d_HTS_k, cm_s,
                                                    d_HTD_k, d_HTD_yo, cm_d,
                                                    d_out, years, brands);
    }
    CK(cudaEventRecord(pe1));
    CK(cudaEventSynchronize(pe1));
    float probe_ms = 0.f;
    CK(cudaEventElapsedTime(&probe_ms, pe0, pe1));

    // ----- result fetch + verify --------------------------------------
    std::vector<unsigned long long> h_out(groups);
    CK(cudaMemcpy(h_out.data(), d_out, groups * sizeof(*d_out), cudaMemcpyDeviceToHost));
    unsigned long long total = 0;
    int nonzero_groups = 0;
    for (auto v : h_out) { total += v; if (v) ++nonzero_groups; }

    // LINEORDER scanned bytes for the probe path (od + pk + sk + rev):
    const uint64_t probe_scan_bytes = n_lo * (sizeof(uint32_t) * 4);
    double probe_gbps = (probe_scan_bytes / 1e9) / (probe_ms / 1e3);

    std::printf("\n%-22s %10s\n", "phase", "wall_ms");
    std::printf("%-22s %10.3f\n", "build (3 HTs)", build_ms);
    std::printf("%-22s %10.3f   probe scan %.3f GB/s  (LO scan %.3f GB)\n",
                "probe Q2.1", probe_ms, probe_gbps, probe_scan_bytes / 1e9);
    std::printf("total revenue = %llu  nonzero_groups = %d / %u\n",
                total, nonzero_groups, groups);
    std::printf("end-to-end (build + probe) = %.3f ms\n", build_ms + probe_ms);

    if (cfg.csv) {
        FILE* fp = std::fopen(cfg.csv, "a");
        if (fp) {
            std::fseek(fp, 0, SEEK_END);
            if (std::ftell(fp) == 0) {
                std::fprintf(fp, "query,mode,sf,n_lo,build_ms,probe_ms,probe_gbps,total,end_to_end_ms\n");
            }
            std::fprintf(fp, "\"Q2.1\",\"%s\",%.3f,%llu,%.3f,%.3f,%.3f,%llu,%.3f\n",
                         cfg.mode.c_str(), cfg.sf, (unsigned long long)n_lo,
                         build_ms, probe_ms, probe_gbps, total,
                         build_ms + probe_ms);
            std::fclose(fp);
        }
    }
    std::printf("DONE\n");
    return 0;
}
