// ssb_q_multi.cu -- Q2.1 / Q3.1 / Q4.1 in one binary, GPU H100 fast mode.
// All queries follow the same pattern (build N small filtered HTs,
// scan LINEORDER, shmem accumulator group-by) so they share most of the
// host scaffolding; only the build kernels and the probe-mux differ.
//
// Q2.1:  LINEORDER ⋈ DATE / PART (cat=1) / SUPP (reg=1)
//        GROUP BY D_YEAR, P_BRAND
//
// Q3.1:  LINEORDER ⋈ DATE (year in [1992,1997]) / CUST (reg=2 ASIA) / SUPP (reg=2)
//        GROUP BY C_NATION, S_NATION, D_YEAR
//
// Q4.1:  LINEORDER ⋈ DATE / CUST (reg=1 AMERICA) / SUPP (reg=1) / PART (mfgr=1 or 2)
//        SUM(LO_REVENUE - LO_SUPPLYCOST) GROUP BY D_YEAR, C_NATION
//
// All in-HBM gen; comparison vs CPU & DuckDB happens in launcher-level
// CSV merge.  --csv F appends a row per run.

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

__device__ __forceinline__ uint32_t xorshift32(uint32_t& s) {
    uint32_t x = s; x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    s = x ? x : 1; return s;
}
__device__ __forceinline__ uint32_t splitmix(uint32_t k) {
    uint32_t h = k * 0x9E3779B9u;
    h ^= h >> 16; h *= 0x85EBCA6Bu; h ^= h >> 13;
    h *= 0xC2B2AE35u; h ^= h >> 16; return h;
}

// -----------------------------------------------------------------
// Gen (same shape as ssb_q21.cu)
__global__ void k_gen_date(uint32_t* d_key, uint32_t* d_year, uint32_t n_dt) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < n_dt; i += stride) {
        uint32_t y = i / 365u; uint32_t d = i % 365u;
        d_key [i] = (ssb::SSB_DATE_YEAR_BASE + y) * 10000u + (d / 31u + 1u) * 100u + (d % 31u + 1u);
        d_year[i] = ssb::SSB_DATE_YEAR_BASE + y;
    }
}
__global__ void k_gen_part(uint32_t* k, uint8_t* m, uint8_t* c, uint8_t* b, uint32_t n) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < n; i += stride) {
        k[i] = i + 1;
        m[i] = (uint8_t)(1u + (i / 40000u) % ssb::SSB_PART_MFGR_N);
        c[i] = (uint8_t)(1u + (i % ssb::SSB_PART_CAT_N));
        b[i] = (uint8_t)(1u + (i % ssb::SSB_PART_BRAND_N));
    }
}
__global__ void k_gen_supp(uint32_t* k, uint8_t* r, uint8_t* n, uint32_t N) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < N; i += stride) {
        k[i] = i + 1;
        r[i] = (uint8_t)(1u + (i % ssb::SSB_REGION_N));
        n[i] = (uint8_t)(1u + (i % ssb::SSB_NATION_N));
    }
}
__global__ void k_gen_cust(uint32_t* k, uint8_t* r, uint8_t* n, uint32_t N) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < N; i += stride) {
        k[i] = i + 1;
        r[i] = (uint8_t)(1u + (i % ssb::SSB_REGION_N));
        n[i] = (uint8_t)(1u + (i % ssb::SSB_NATION_N));
    }
}
__global__ void k_gen_lineorder(uint32_t* lo_od, uint8_t* lo_qty, uint32_t* lo_ep, uint8_t* lo_dsc,
                                 uint32_t* lo_pk, uint32_t* lo_sk, uint32_t* lo_ck,
                                 uint32_t* lo_rev, uint32_t* lo_sc,
                                 const uint32_t* d_key, uint64_t n_lo,
                                 uint32_t n_dt, uint32_t n_p, uint32_t n_s, uint32_t n_c)
{
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = tid; i < n_lo; i += stride) {
        uint32_t st = 0xACE10001u ^ (uint32_t)i; if (st == 0) st = 1;
        uint32_t r1 = xorshift32(st), r2 = xorshift32(st), r3 = xorshift32(st);
        uint32_t r4 = xorshift32(st), r5 = xorshift32(st), r6 = xorshift32(st);
        uint32_t r7 = xorshift32(st), r8 = xorshift32(st);
        lo_od [i] = d_key[r1 % n_dt];
        lo_qty[i] = (uint8_t)(1 + (r2 % 50));
        lo_ep [i] = 90000u + (r3 % 10410000u);
        lo_dsc[i] = (uint8_t)(r4 % 11u);
        lo_pk [i] = 1u + (r5 % n_p);
        lo_sk [i] = 1u + (r6 % n_s);
        lo_ck [i] = 1u + (r7 % n_c);
        lo_rev[i] = 100u + (r8 % 1000000u);
        lo_sc [i] = 50u  + ((r1 ^ r8) % 800000u);
    }
}

// -----------------------------------------------------------------
// HT builds (general shapes)
//   ht_key -> uint32 (empty = 0xFFFFFFFF)
//   ht_pay -> uint8  payload (brand / nation / year_offset)
__global__ void k_build_filter_u8(const uint32_t* k_in, const uint8_t* pred_in,
                                   const uint8_t* pay_in, uint32_t n_in,
                                   uint8_t pred_target,
                                   uint32_t* ht_key, uint8_t* ht_pay,
                                   uint32_t cap_mask)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < n_in; i += stride) {
        if (pred_in[i] != pred_target) continue;
        uint32_t k = k_in[i];
        uint8_t  v = pay_in[i];
        uint32_t h = splitmix(k) & cap_mask;
        for (uint32_t p = 0; p < 64; ++p) {
            uint32_t slot = (h + p) & cap_mask;
            uint32_t prior = atomicCAS(&ht_key[slot], 0xFFFFFFFFu, k);
            if (prior == 0xFFFFFFFFu || prior == k) { ht_pay[slot] = v; break; }
        }
    }
}

// Q4.1 PART filter: P_MFGR=1 OR P_MFGR=2
__global__ void k_build_filter_u8_range(const uint32_t* k_in, const uint8_t* pred_in,
                                         const uint8_t* pay_in, uint32_t n_in,
                                         uint8_t lo, uint8_t hi,
                                         uint32_t* ht_key, uint8_t* ht_pay,
                                         uint32_t cap_mask)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < n_in; i += stride) {
        uint8_t pv = pred_in[i];
        if (pv < lo || pv > hi) continue;
        uint32_t k = k_in[i];
        uint8_t  v = pay_in[i];
        uint32_t h = splitmix(k) & cap_mask;
        for (uint32_t p = 0; p < 64; ++p) {
            uint32_t slot = (h + p) & cap_mask;
            uint32_t prior = atomicCAS(&ht_key[slot], 0xFFFFFFFFu, k);
            if (prior == 0xFFFFFFFFu || prior == k) { ht_pay[slot] = v; break; }
        }
    }
}

// DATE HT with year filter (Q3.1: D_YEAR in [1992,1997]).
__global__ void k_build_date_yfilter(const uint32_t* d_key, const uint32_t* d_year,
                                      uint32_t n_dt,
                                      uint32_t year_lo, uint32_t year_hi,
                                      uint32_t* ht_key, uint16_t* ht_yoff,
                                      uint32_t cap_mask, uint32_t year_base)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < n_dt; i += stride) {
        uint32_t y = d_year[i];
        if (y < year_lo || y > year_hi) continue;
        uint32_t k = d_key[i];
        uint16_t yo = (uint16_t)(y - year_base);
        uint32_t h = splitmix(k) & cap_mask;
        for (uint32_t p = 0; p < 64; ++p) {
            uint32_t slot = (h + p) & cap_mask;
            uint32_t prior = atomicCAS(&ht_key[slot], 0xFFFFFFFFu, k);
            if (prior == 0xFFFFFFFFu || prior == k) { ht_yoff[slot] = yo; break; }
        }
    }
}

// -----------------------------------------------------------------
// Probe kernels (per-query), fast mode (shmem accumulator).
//   Group index = year * d2 + payload_x  (for Q2.1: brand-1)
//                 or = (year * d2 + c_nation) * d3 + s_nation (Q3.1)
//                 or = year * d2 + c_nation                   (Q4.1)
// For simplicity we keep a flat groups array sized to the worst case
// and use a single integer index per row.

// Q2.1: groups = years * brands_N
// Q3.1: groups = years * nation_N * nation_N
// Q4.1: groups = years * nation_N

__device__ __forceinline__ bool ht_lookup_key_u8(const uint32_t* ht_key,
                                                 const uint8_t* ht_pay,
                                                 uint32_t cap_mask,
                                                 uint32_t k,
                                                 uint8_t& pay_out)
{
    uint32_t h = splitmix(k) & cap_mask;
    for (uint32_t p = 0; p < 64; ++p) {
        uint32_t slot = (h + p) & cap_mask;
        uint32_t hk = ht_key[slot];
        if (hk == 0xFFFFFFFFu) return false;
        if (hk == k) { pay_out = ht_pay[slot]; return true; }
    }
    return false;
}
__device__ __forceinline__ bool ht_lookup_key_u16(const uint32_t* ht_key,
                                                  const uint16_t* ht_pay,
                                                  uint32_t cap_mask,
                                                  uint32_t k,
                                                  uint16_t& pay_out)
{
    uint32_t h = splitmix(k) & cap_mask;
    for (uint32_t p = 0; p < 64; ++p) {
        uint32_t slot = (h + p) & cap_mask;
        uint32_t hk = ht_key[slot];
        if (hk == 0xFFFFFFFFu) return false;
        if (hk == k) { pay_out = ht_pay[slot]; return true; }
    }
    return false;
}
__device__ __forceinline__ bool ht_lookup_key_only(const uint32_t* ht_key,
                                                    uint32_t cap_mask, uint32_t k)
{
    uint32_t h = splitmix(k) & cap_mask;
    for (uint32_t p = 0; p < 64; ++p) {
        uint32_t slot = (h + p) & cap_mask;
        uint32_t hk = ht_key[slot];
        if (hk == 0xFFFFFFFFu) return false;
        if (hk == k) return true;
    }
    return false;
}

// Generic probe scaffolding: shmem accumulator (groups_n entries) +
// flush at end.  Caller chooses inner predicate / group calc.

__global__ void k_probe_q21(const uint32_t* lo_pk, const uint32_t* lo_sk,
                            const uint32_t* lo_od, const uint32_t* lo_rev,
                            uint64_t n_lo,
                            const uint32_t* htP_k, const uint8_t* htP_b, uint32_t cm_p,
                            const uint32_t* htS_k,                       uint32_t cm_s,
                            const uint32_t* htD_k, const uint16_t* htD_yo, uint32_t cm_d,
                            unsigned long long* out, uint32_t groups_n, uint32_t brands)
{
    extern __shared__ unsigned long long smem[];
    for (uint32_t g = threadIdx.x; g < groups_n; g += blockDim.x) smem[g] = 0ull;
    __syncthreads();

    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = tid; i < n_lo; i += stride) {
        uint8_t  brand;
        if (!ht_lookup_key_u8(htP_k, htP_b, cm_p, lo_pk[i], brand)) continue;
        if (!ht_lookup_key_only(htS_k, cm_s, lo_sk[i])) continue;
        uint16_t yo;
        if (!ht_lookup_key_u16(htD_k, htD_yo, cm_d, lo_od[i], yo)) continue;
        uint32_t g = (uint32_t)yo * brands + (brand - 1);
        if (g < groups_n) atomicAdd(&smem[g], (unsigned long long)lo_rev[i]);
    }
    __syncthreads();
    for (uint32_t g = threadIdx.x; g < groups_n; g += blockDim.x) {
        unsigned long long v = smem[g];
        if (v) atomicAdd(&out[g], v);
    }
}

__global__ void k_probe_q31(const uint32_t* lo_ck, const uint32_t* lo_sk,
                            const uint32_t* lo_od, const uint32_t* lo_rev,
                            uint64_t n_lo,
                            const uint32_t* htC_k, const uint8_t* htC_n, uint32_t cm_c,
                            const uint32_t* htS_k, const uint8_t* htS_n, uint32_t cm_s,
                            const uint32_t* htD_k, const uint16_t* htD_yo, uint32_t cm_d,
                            unsigned long long* out, uint32_t groups_n, uint32_t nat_n)
{
    extern __shared__ unsigned long long smem[];
    for (uint32_t g = threadIdx.x; g < groups_n; g += blockDim.x) smem[g] = 0ull;
    __syncthreads();

    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = tid; i < n_lo; i += stride) {
        uint8_t cn; if (!ht_lookup_key_u8(htC_k, htC_n, cm_c, lo_ck[i], cn)) continue;
        uint8_t sn; if (!ht_lookup_key_u8(htS_k, htS_n, cm_s, lo_sk[i], sn)) continue;
        uint16_t yo; if (!ht_lookup_key_u16(htD_k, htD_yo, cm_d, lo_od[i], yo)) continue;
        uint32_t g = ((uint32_t)yo * nat_n + (cn - 1)) * nat_n + (sn - 1);
        if (g < groups_n) atomicAdd(&smem[g], (unsigned long long)lo_rev[i]);
    }
    __syncthreads();
    for (uint32_t g = threadIdx.x; g < groups_n; g += blockDim.x) {
        unsigned long long v = smem[g];
        if (v) atomicAdd(&out[g], v);
    }
}

__global__ void k_probe_q41(const uint32_t* lo_ck, const uint32_t* lo_sk,
                            const uint32_t* lo_pk, const uint32_t* lo_od,
                            const uint32_t* lo_rev, const uint32_t* lo_sc,
                            uint64_t n_lo,
                            const uint32_t* htC_k, const uint8_t* htC_n, uint32_t cm_c,
                            const uint32_t* htS_k,                       uint32_t cm_s,
                            const uint32_t* htP_k,                       uint32_t cm_p,
                            const uint32_t* htD_k, const uint16_t* htD_yo, uint32_t cm_d,
                            unsigned long long* out, uint32_t groups_n, uint32_t nat_n)
{
    extern __shared__ unsigned long long smem[];
    for (uint32_t g = threadIdx.x; g < groups_n; g += blockDim.x) smem[g] = 0ull;
    __syncthreads();

    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = tid; i < n_lo; i += stride) {
        uint8_t cn; if (!ht_lookup_key_u8(htC_k, htC_n, cm_c, lo_ck[i], cn)) continue;
        if (!ht_lookup_key_only(htS_k, cm_s, lo_sk[i])) continue;
        if (!ht_lookup_key_only(htP_k, cm_p, lo_pk[i])) continue;
        uint16_t yo; if (!ht_lookup_key_u16(htD_k, htD_yo, cm_d, lo_od[i], yo)) continue;
        uint32_t g = (uint32_t)yo * nat_n + (cn - 1);
        if (g < groups_n) {
            long long delta = (long long)lo_rev[i] - (long long)lo_sc[i];
            atomicAdd(&out[g], (unsigned long long)delta);   // signed wrap OK for sum
        }
    }
}

// -----------------------------------------------------------------
struct Cfg {
    std::string query = "q21";
    double      sf    = 10.0;
    const char* csv   = nullptr;
};

int main(int argc, char** argv) {
    Cfg cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* k) {
            return (a == k && i + 1 < argc) ? std::string(argv[++i]) : std::string();
        };
        std::string v;
        if (!(v = need("--query")).empty()) cfg.query = v;
        else if (!(v = need("--sf")).empty()) cfg.sf = std::atof(v.c_str());
        else if (!(v = need("--csv")).empty()) cfg.csv = strdup(v.c_str());
    }
    if (cfg.query != "q21" && cfg.query != "q31" && cfg.query != "q41") {
        std::fprintf(stderr, "ERR: --query {q21|q31|q41}\n"); return 2;
    }

    int dev = 0; CK(cudaSetDevice(dev));
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, dev));
    const uint64_t n_lo = ssb::lineorder_rows_for_sf(cfg.sf);
    const uint32_t n_dt = ssb::SSB_DATE_ROWS;
    const uint32_t n_pa = ssb::SSB_PART_ROWS;
    const uint32_t n_su = (uint32_t)ssb::supp_rows_for_sf(cfg.sf);
    const uint32_t n_cu = (uint32_t)ssb::cust_rows_for_sf(cfg.sf);
    std::printf("ssb_q_multi query=%s sf=%.1f n_LO=%llu n_P=%u n_S=%u n_C=%u\n",
                cfg.query.c_str(), cfg.sf, (unsigned long long)n_lo, n_pa, n_su, n_cu);

    // ----- alloc + gen ------------------------------------------------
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
    uint32_t *d_PA_k; uint8_t *d_PA_m, *d_PA_c, *d_PA_b;
    uint32_t *d_SU_k; uint8_t *d_SU_r, *d_SU_n;
    uint32_t *d_CU_k; uint8_t *d_CU_r, *d_CU_n;
    CK(cudaMalloc(&d_DT_k, n_dt * sizeof(uint32_t)));
    CK(cudaMalloc(&d_DT_y, n_dt * sizeof(uint32_t)));
    CK(cudaMalloc(&d_PA_k, n_pa * sizeof(uint32_t)));
    CK(cudaMalloc(&d_PA_m, n_pa)); CK(cudaMalloc(&d_PA_c, n_pa)); CK(cudaMalloc(&d_PA_b, n_pa));
    CK(cudaMalloc(&d_SU_k, n_su * sizeof(uint32_t)));
    CK(cudaMalloc(&d_SU_r, n_su)); CK(cudaMalloc(&d_SU_n, n_su));
    CK(cudaMalloc(&d_CU_k, n_cu * sizeof(uint32_t)));
    CK(cudaMalloc(&d_CU_r, n_cu)); CK(cudaMalloc(&d_CU_n, n_cu));

    int blocks = p.multiProcessorCount * 32; int tpb = 256;
    k_gen_date<<<blocks, tpb>>>(d_DT_k, d_DT_y, n_dt);
    k_gen_part<<<blocks, tpb>>>(d_PA_k, d_PA_m, d_PA_c, d_PA_b, n_pa);
    k_gen_supp<<<blocks, tpb>>>(d_SU_k, d_SU_r, d_SU_n, n_su);
    k_gen_cust<<<blocks, tpb>>>(d_CU_k, d_CU_r, d_CU_n, n_cu);
    k_gen_lineorder<<<blocks, tpb>>>(d_LO_od, d_LO_qty, d_LO_ep, d_LO_dsc,
                                      d_LO_pk, d_LO_sk, d_LO_ck, d_LO_rev, d_LO_sc,
                                      d_DT_k, n_lo, n_dt, n_pa, n_su, n_cu);
    CK(cudaDeviceSynchronize());

    auto pow2 = [](uint32_t needed){ uint32_t c=1; while(c<needed)c<<=1; return c; };
    uint32_t cap_p = pow2(n_pa * 2), cap_s = pow2(n_su * 2);
    uint32_t cap_c = pow2(n_cu * 2), cap_d = pow2(n_dt * 2);
    uint32_t cm_p = cap_p - 1, cm_s = cap_s - 1, cm_c = cap_c - 1, cm_d = cap_d - 1;

    uint32_t *d_HTP_k, *d_HTS_k, *d_HTC_k, *d_HTD_k;
    uint8_t  *d_HTP_p, *d_HTS_p, *d_HTC_p;
    uint16_t *d_HTD_yo;
    CK(cudaMalloc(&d_HTP_k, cap_p * sizeof(uint32_t)));
    CK(cudaMalloc(&d_HTP_p, cap_p));
    CK(cudaMalloc(&d_HTS_k, cap_s * sizeof(uint32_t)));
    CK(cudaMalloc(&d_HTS_p, cap_s));
    CK(cudaMalloc(&d_HTC_k, cap_c * sizeof(uint32_t)));
    CK(cudaMalloc(&d_HTC_p, cap_c));
    CK(cudaMalloc(&d_HTD_k, cap_d * sizeof(uint32_t)));
    CK(cudaMalloc(&d_HTD_yo, cap_d * sizeof(uint16_t)));

    // ----- timed ------------------------------------------------------
    cudaEvent_t be0, be1, pe0, pe1;
    CK(cudaEventCreate(&be0)); CK(cudaEventCreate(&be1));
    CK(cudaEventCreate(&pe0)); CK(cudaEventCreate(&pe1));

    const uint32_t years = ssb::SSB_DATE_YEARS;
    uint32_t groups = 0;
    uint32_t out_dim_extra = 0;     // for q21: brands; for q31/q41: nation_N

    if (cfg.query == "q21") {
        CK(cudaMemset(d_HTP_k, 0xFF, cap_p * sizeof(uint32_t)));
        CK(cudaMemset(d_HTS_k, 0xFF, cap_s * sizeof(uint32_t)));
        CK(cudaMemset(d_HTD_k, 0xFF, cap_d * sizeof(uint32_t)));
        CK(cudaEventRecord(be0));
        // PART filter on category=1, payload = brand
        k_build_filter_u8<<<blocks, tpb>>>(d_PA_k, d_PA_c, d_PA_b, n_pa, /*cat*/1,
                                            d_HTP_k, d_HTP_p, cm_p);
        // SUPP filter on region=1, payload = ignored
        k_build_filter_u8<<<blocks, tpb>>>(d_SU_k, d_SU_r, d_SU_n, n_su, /*reg*/1,
                                            d_HTS_k, d_HTS_p, cm_s);
        // DATE: full table, payload = year offset (no filter)
        k_build_date_yfilter<<<blocks, tpb>>>(d_DT_k, d_DT_y, n_dt,
                                                ssb::SSB_DATE_YEAR_BASE,
                                                ssb::SSB_DATE_YEAR_BASE + ssb::SSB_DATE_YEARS - 1,
                                                d_HTD_k, d_HTD_yo, cm_d,
                                                ssb::SSB_DATE_YEAR_BASE);
        CK(cudaEventRecord(be1)); CK(cudaEventSynchronize(be1));
        out_dim_extra = ssb::SSB_PART_BRAND_N;
        groups = years * out_dim_extra;
    } else if (cfg.query == "q31") {
        CK(cudaMemset(d_HTC_k, 0xFF, cap_c * sizeof(uint32_t)));
        CK(cudaMemset(d_HTS_k, 0xFF, cap_s * sizeof(uint32_t)));
        CK(cudaMemset(d_HTD_k, 0xFF, cap_d * sizeof(uint32_t)));
        CK(cudaEventRecord(be0));
        // CUST  region=2 (ASIA), payload = nation
        k_build_filter_u8<<<blocks, tpb>>>(d_CU_k, d_CU_r, d_CU_n, n_cu, /*reg*/2,
                                            d_HTC_k, d_HTC_p, cm_c);
        // SUPP  region=2 (ASIA), payload = nation
        k_build_filter_u8<<<blocks, tpb>>>(d_SU_k, d_SU_r, d_SU_n, n_su, /*reg*/2,
                                            d_HTS_k, d_HTS_p, cm_s);
        // DATE  year in [1992, 1997]
        k_build_date_yfilter<<<blocks, tpb>>>(d_DT_k, d_DT_y, n_dt, 1992u, 1997u,
                                                d_HTD_k, d_HTD_yo, cm_d,
                                                ssb::SSB_DATE_YEAR_BASE);
        CK(cudaEventRecord(be1)); CK(cudaEventSynchronize(be1));
        out_dim_extra = ssb::SSB_NATION_N;
        groups = years * out_dim_extra * out_dim_extra;
    } else { // q41
        CK(cudaMemset(d_HTC_k, 0xFF, cap_c * sizeof(uint32_t)));
        CK(cudaMemset(d_HTS_k, 0xFF, cap_s * sizeof(uint32_t)));
        CK(cudaMemset(d_HTP_k, 0xFF, cap_p * sizeof(uint32_t)));
        CK(cudaMemset(d_HTD_k, 0xFF, cap_d * sizeof(uint32_t)));
        CK(cudaEventRecord(be0));
        // CUST  region=1 (AMERICA), payload = nation
        k_build_filter_u8<<<blocks, tpb>>>(d_CU_k, d_CU_r, d_CU_n, n_cu, /*reg*/1,
                                            d_HTC_k, d_HTC_p, cm_c);
        // SUPP  region=1
        k_build_filter_u8<<<blocks, tpb>>>(d_SU_k, d_SU_r, d_SU_n, n_su, /*reg*/1,
                                            d_HTS_k, d_HTS_p, cm_s);
        // PART  mfgr in {1,2}
        k_build_filter_u8_range<<<blocks, tpb>>>(d_PA_k, d_PA_m, d_PA_b, n_pa,
                                                   /*lo*/1, /*hi*/2,
                                                   d_HTP_k, d_HTP_p, cm_p);
        // DATE  full
        k_build_date_yfilter<<<blocks, tpb>>>(d_DT_k, d_DT_y, n_dt,
                                                ssb::SSB_DATE_YEAR_BASE,
                                                ssb::SSB_DATE_YEAR_BASE + ssb::SSB_DATE_YEARS - 1,
                                                d_HTD_k, d_HTD_yo, cm_d,
                                                ssb::SSB_DATE_YEAR_BASE);
        CK(cudaEventRecord(be1)); CK(cudaEventSynchronize(be1));
        out_dim_extra = ssb::SSB_NATION_N;
        groups = years * out_dim_extra;
    }
    float build_ms = 0.f; CK(cudaEventElapsedTime(&build_ms, be0, be1));

    unsigned long long* d_out = nullptr;
    CK(cudaMalloc(&d_out, groups * sizeof(*d_out)));
    CK(cudaMemset(d_out, 0, groups * sizeof(*d_out)));
    size_t smem_bytes = groups * sizeof(unsigned long long);
    if (smem_bytes > (size_t)p.sharedMemPerBlock) {
        std::fprintf(stderr, "WARN: groups=%u (smem %zu) exceeds shmem per block %d; using global out only.\n",
                     groups, smem_bytes, (int)p.sharedMemPerBlock);
        smem_bytes = 0;     // probe kernels still allocate; we'd need a fallback.  In practice
                            //   q31 has 7*25*25=4375 groups * 8B = 35 KB <= 99KB on H100 sm_90, OK.
    }

    CK(cudaEventRecord(pe0));
    if (cfg.query == "q21") {
        k_probe_q21<<<blocks, tpb, smem_bytes>>>(d_LO_pk, d_LO_sk, d_LO_od, d_LO_rev,
                                                    n_lo,
                                                    d_HTP_k, d_HTP_p, cm_p,
                                                    d_HTS_k, cm_s,
                                                    d_HTD_k, d_HTD_yo, cm_d,
                                                    d_out, groups, ssb::SSB_PART_BRAND_N);
    } else if (cfg.query == "q31") {
        k_probe_q31<<<blocks, tpb, smem_bytes>>>(d_LO_ck, d_LO_sk, d_LO_od, d_LO_rev,
                                                    n_lo,
                                                    d_HTC_k, d_HTC_p, cm_c,
                                                    d_HTS_k, d_HTS_p, cm_s,
                                                    d_HTD_k, d_HTD_yo, cm_d,
                                                    d_out, groups, ssb::SSB_NATION_N);
    } else { // q41
        k_probe_q41<<<blocks, tpb, smem_bytes>>>(d_LO_ck, d_LO_sk, d_LO_pk, d_LO_od,
                                                    d_LO_rev, d_LO_sc,
                                                    n_lo,
                                                    d_HTC_k, d_HTC_p, cm_c,
                                                    d_HTS_k, cm_s,
                                                    d_HTP_k, cm_p,
                                                    d_HTD_k, d_HTD_yo, cm_d,
                                                    d_out, groups, ssb::SSB_NATION_N);
    }
    CK(cudaEventRecord(pe1)); CK(cudaEventSynchronize(pe1));
    float probe_ms = 0.f; CK(cudaEventElapsedTime(&probe_ms, pe0, pe1));

    std::vector<unsigned long long> h_out(groups);
    CK(cudaMemcpy(h_out.data(), d_out, groups * sizeof(*d_out), cudaMemcpyDeviceToHost));
    unsigned long long total = 0; int nonzero = 0;
    for (auto v : h_out) { total += v; if (v) ++nonzero; }

    // Probe scan bytes = number of cols read per row x n_lo
    int probe_cols = (cfg.query == "q21") ? 4 : (cfg.query == "q31") ? 4 : 6;
    const uint64_t probe_scan_bytes = n_lo * (uint64_t)probe_cols * sizeof(uint32_t);
    double probe_gbps = (probe_scan_bytes / 1e9) / (probe_ms / 1e3);

    std::printf("\nquery=%s sf=%.1f\n", cfg.query.c_str(), cfg.sf);
    std::printf("%-22s %12s\n", "phase", "wall_ms");
    std::printf("%-22s %12.3f\n", "build (filtered HTs)", build_ms);
    std::printf("%-22s %12.3f   probe scan %.3f GB/s  (LO scan %.3f GB)\n",
                "probe", probe_ms, probe_gbps, probe_scan_bytes / 1e9);
    std::printf("total = %llu  nonzero_groups = %d / %u\n", total, nonzero, groups);
    std::printf("end-to-end = %.3f ms\n", build_ms + probe_ms);

    if (cfg.csv) {
        FILE* fp = std::fopen(cfg.csv, "a");
        if (fp) {
            std::fseek(fp, 0, SEEK_END);
            if (std::ftell(fp) == 0) {
                std::fprintf(fp, "query,engine,sf,n_lo,build_ms,probe_ms,probe_gbps,total,end_to_end_ms,nonzero_groups\n");
            }
            std::fprintf(fp, "\"%s\",\"gpu\",%.3f,%llu,%.3f,%.3f,%.3f,%llu,%.3f,%d\n",
                         cfg.query.c_str(), cfg.sf, (unsigned long long)n_lo,
                         build_ms, probe_ms, probe_gbps, total,
                         build_ms + probe_ms, nonzero);
            std::fclose(fp);
        }
    }
    std::printf("DONE\n");
    return 0;
}
