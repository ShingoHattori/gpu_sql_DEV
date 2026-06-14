// ssb_q11.cu -- Star Schema Benchmark Q1.1 on a single H100, with
// 5 storage tiers selectable at runtime.
//
//   SELECT SUM(LO_EXTENDEDPRICE * LO_DISCOUNT) AS revenue
//   FROM   LINEORDER, DATE
//   WHERE  LO_ORDERDATE = D_DATEKEY
//     AND  D_YEAR        = 1993
//     AND  LO_DISCOUNT  BETWEEN 1 AND 3
//     AND  LO_QUANTITY  < 25
//
// Tiers:
//   hbm    : generate LINEORDER + DATE directly in HBM via GPU kernels
//   dram   : generate in DRAM, then cudaMemcpy to HBM, run on GPU
//   nvme   : POSIX pread from /scr/$USER/<prefix>, cudaMemcpy to HBM
//   lustre : POSIX pread from /work/<prefix>,      cudaMemcpy to HBM
//   chfs   : chfs_bind GPU-direct pread into HBM tensor.data_ptr()
//            (mirror of bench/python/kv_prefix_sharing_bench.py:_CHFS)
//
// All five run the SAME compute kernel; the wall-clock split tells us
// load vs compute.  Load is sized as part of the comparison: HBM/DRAM
// load = data-gen wall, NVMe/Lustre/CHFS load = file-read wall.

#include "ssb_schema.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <chrono>
#include <future>
#include <thread>
#include <dlfcn.h>     // CHFS dlopen path

using ssb::SSB_DATE_ROWS;
using ssb::SSB_DATE_YEAR_BASE;

#define CK(expr) do {                                                          \
    cudaError_t _e = (expr);                                                   \
    if (_e != cudaSuccess) {                                                   \
        std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n",                   \
                     cudaGetErrorName(_e), __FILE__, __LINE__,                 \
                     cudaGetErrorString(_e));                                  \
        std::exit(1);                                                          \
    }                                                                          \
} while (0)

static inline double now_ms() {
    using clk = std::chrono::high_resolution_clock;
    auto t = clk::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(t).count() / 1e6;
}

// -----------------------------------------------------------------
// Synthetic data generation (kept on GPU for hbm tier; on CPU for dram).
__device__ __forceinline__ uint32_t xorshift32(uint32_t& s) {
    uint32_t x = s; x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    s = x ? x : 1; return s;
}
static inline uint32_t xorshift32_h(uint32_t& s) {
    uint32_t x = s; x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    s = x ? x : 1; return s;
}

__global__ void k_gen_date(uint32_t* __restrict__ d_key,
                           uint32_t* __restrict__ d_year,
                           uint32_t  n_dt,
                           uint32_t  year_base)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < n_dt; i += stride) {
        uint32_t y = i / 365u;
        uint32_t d = i % 365u;
        uint32_t mm = (d / 31u) + 1u;
        uint32_t dd = (d % 31u) + 1u;
        d_key [i] = (year_base + y) * 10000u + mm * 100u + dd;
        d_year[i] = year_base + y;
    }
}

__global__ void k_gen_lineorder(uint32_t* __restrict__ lo_od,
                                uint8_t*  __restrict__ lo_qty,
                                uint32_t* __restrict__ lo_ep,
                                uint8_t*  __restrict__ lo_dsc,
                                const uint32_t* __restrict__ d_key,
                                uint64_t n_lo, uint32_t n_dt)
{
    uint64_t tid    = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = tid; i < n_lo; i += stride) {
        uint32_t st = 0xACE10001u ^ static_cast<uint32_t>(i);
        if (st == 0) st = 1;
        uint32_t r1 = xorshift32(st);
        uint32_t r2 = xorshift32(st);
        uint32_t r3 = xorshift32(st);
        uint32_t r4 = xorshift32(st);
        lo_od [i] = d_key[r1 % n_dt];
        lo_qty[i] = static_cast<uint8_t>(1 + (r2 % 50));
        lo_ep [i] = 90000u + (r3 % 10410000u);
        lo_dsc[i] = static_cast<uint8_t>(r4 % 11u);
    }
}

// -----------------------------------------------------------------
// Q1.1 kernel: filter LINEORDER predicates, hash-lookup DATE filter,
// per-warp reduce -> per-block reduce -> single global atomicAdd.

__device__ __forceinline__ uint32_t splitmix(uint32_t k) {
    uint32_t h = k * 0x9E3779B9u;
    h ^= h >> 16; h *= 0x85EBCA6Bu; h ^= h >> 13;
    h *= 0xC2B2AE35u; h ^= h >> 16; return h;
}

// Mark DATE rows that satisfy D_YEAR=year_target into a bitmap-shaped HT
// of size cap (pow2).  We store the DATE key whose year matches; rest =
// EMPTY (= 0xFFFFFFFF).  Probe checks D_KEY == LO_ORDERDATE && match.
__global__ void k_build_date_filter(const uint32_t* __restrict__ d_key,
                                    const uint32_t* __restrict__ d_year,
                                    uint32_t  n_dt,
                                    uint32_t  year_target,
                                    uint32_t* __restrict__ ht_keys,
                                    uint32_t  cap_mask)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < n_dt; i += stride) {
        if (d_year[i] != year_target) continue;
        uint32_t k = d_key[i];
        uint32_t h = splitmix(k) & cap_mask;
        for (uint32_t p = 0; p < 64; ++p) {
            uint32_t slot = (h + p) & cap_mask;
            uint32_t prior = atomicCAS(&ht_keys[slot], 0xFFFFFFFFu, k);
            if (prior == 0xFFFFFFFFu || prior == k) break;
        }
    }
}

__global__ void k_probe_q11(const uint32_t* __restrict__ lo_od,
                            const uint8_t*  __restrict__ lo_qty,
                            const uint32_t* __restrict__ lo_ep,
                            const uint8_t*  __restrict__ lo_dsc,
                            uint64_t n_lo,
                            const uint32_t* __restrict__ ht_keys,
                            uint32_t cap_mask,
                            unsigned long long* __restrict__ revenue,
                            unsigned long long* __restrict__ matched_cnt)
{
    __shared__ unsigned long long blk_revenue;
    __shared__ unsigned long long blk_matched;
    if (threadIdx.x == 0) { blk_revenue = 0; blk_matched = 0; }
    __syncthreads();

    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    unsigned long long local_rev = 0;
    unsigned long long local_cnt = 0;
    for (uint64_t i = tid; i < n_lo; i += stride) {
        uint8_t  dsc = lo_dsc[i];
        if (dsc < 1 || dsc > 3) continue;
        uint8_t  qty = lo_qty[i];
        if (qty >= 25) continue;
        uint32_t od  = lo_od [i];
        uint32_t h = splitmix(od) & cap_mask;
        bool hit = false;
        for (uint32_t p = 0; p < 64; ++p) {
            uint32_t slot = (h + p) & cap_mask;
            uint32_t hk = ht_keys[slot];
            if (hk == 0xFFFFFFFFu) break;
            if (hk == od) { hit = true; break; }
        }
        if (!hit) continue;
        local_rev += static_cast<unsigned long long>(lo_ep[i]) *
                     static_cast<unsigned long long>(dsc);
        ++local_cnt;
    }
    atomicAdd(&blk_revenue, local_rev);
    atomicAdd(&blk_matched, local_cnt);
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(revenue,     blk_revenue);
        atomicAdd(matched_cnt, blk_matched);
    }
}

// -----------------------------------------------------------------
// Tier loader -- fills the four LINEORDER columns + DATE columns into
// device buffers and returns the wall-clock for the "load" phase.
//
// Tier behaviour:
//   hbm    : pure GPU gen, no host transfer.
//   dram   : CPU gen + cudaMemcpy(H2D).
//   nvme/lustre : POSIX pread from <prefix> + cudaMemcpy(H2D).
//   chfs   : runtime-load libchfs.so + chfs_pread into device pointer
//            (CHFS_GPU_DIRECT=1 must be set in env).

enum class Tier { HBM, DRAM, NVMe, Lustre, CHFS };

static Tier tier_from_str(const std::string& s) {
    if (s == "hbm")    return Tier::HBM;
    if (s == "dram")   return Tier::DRAM;
    if (s == "nvme")   return Tier::NVMe;
    if (s == "lustre") return Tier::Lustre;
    if (s == "chfs")   return Tier::CHFS;
    std::fprintf(stderr, "ERR: unknown tier %s\n", s.c_str());
    std::exit(2);
}

struct DevTables {
    // LINEORDER columns on device
    uint32_t* lo_od     = nullptr;
    uint8_t*  lo_qty    = nullptr;
    uint32_t* lo_ep     = nullptr;
    uint8_t*  lo_dsc    = nullptr;
    uint64_t  n_lo      = 0;
    // DATE columns on device
    uint32_t* d_key     = nullptr;
    uint32_t* d_year    = nullptr;
    uint32_t  n_dt      = 0;
};

// POSIX pread -> host buffer -> cudaMemcpy(H2D).
static void posix_load_into_device(const std::string& path, void* dev_dst, uint64_t bytes) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { std::perror(("open " + path).c_str()); std::exit(2); }
    std::vector<char> host(bytes);
    char* p = host.data();
    uint64_t left = bytes; off_t off = 0;
    while (left) {
        ssize_t r = ::pread(fd, p, left, off);
        if (r < 0) { std::perror("pread"); std::exit(2); }
        if (r == 0) { std::fprintf(stderr, "EOF on %s\n", path.c_str()); std::exit(2); }
        p += r; left -= r; off += r;
    }
    ::close(fd);
    CK(cudaMemcpy(dev_dst, host.data(), bytes, cudaMemcpyHostToDevice));
}

// ------- CHFS user-space RDMA loader -----------------------------
// Minimal dlopen wrapper around libchfs.so that mirrors what
// pegasus/llm/python/chfs_bind.py does in python.  Lets us read a chfs
// file straight into a device pointer when CHFS_GPU_DIRECT=1.
struct ChfsLib {
    void* h = nullptr;
    int  (*init)(const char*) = nullptr;
    int  (*term)()            = nullptr;
    void (*set_bulk_cache)(int) = nullptr;
    int  (*open)(const char*, int) = nullptr;
    int  (*close)(int) = nullptr;
    ssize_t (*pread)(int, void*, size_t, off_t) = nullptr;

    bool load() {
        const char* env_so = std::getenv("CHFS_LIB");
        const char* inst   = std::getenv("CHFS_INSTALL");
        std::string so;
        if (env_so && *env_so) so = env_so;
        else if (inst && *inst) so = std::string(inst) + "/lib/libchfs.so";
        else                    so = "libchfs.so";
        // Preload dependencies (margo / mercury / argobots) RTLD_GLOBAL
        // exactly like the python wrapper does.
        const char* deps[] = {"libabt.so", "libfabric.so", "libjson-c.so",
                              "libmercury_util.so", "libmercury.so", "libmargo.so", nullptr};
        for (int i = 0; deps[i]; ++i) {
            dlopen(deps[i], RTLD_GLOBAL | RTLD_NOW);
        }
        h = dlopen(so.c_str(), RTLD_GLOBAL | RTLD_NOW);
        if (!h) { std::fprintf(stderr, "dlopen %s: %s\n", so.c_str(), dlerror()); return false; }
        init    = (int(*)(const char*))   dlsym(h, "chfs_init");
        term    = (int(*)())              dlsym(h, "chfs_term");
        set_bulk_cache = (void(*)(int))   dlsym(h, "chfs_set_bulk_cache");
        open    = (int(*)(const char*,int)) dlsym(h, "chfs_open");
        close   = (int(*)(int))           dlsym(h, "chfs_close");
        pread   = (ssize_t(*)(int, void*, size_t, off_t)) dlsym(h, "chfs_pread");
        if (!init || !pread || !open || !close) {
            std::fprintf(stderr, "ERR: chfs symbols missing\n");
            return false;
        }
        return true;
    }
};

enum class ChfsMode { GpuDirect, HostBounce, Concurrent };

static void chfs_load_into_device(ChfsLib& lib, const std::string& path,
                                  void* dev_dst, uint64_t bytes)
{
    int fd = lib.open(path.c_str(), 0);  // O_RDONLY
    if (fd < 0) { std::fprintf(stderr, "ERR: chfs_open %s -> %d\n", path.c_str(), fd); std::exit(2); }
    char* p = static_cast<char*>(dev_dst);
    uint64_t left = bytes; off_t off = 0;
    while (left) {
        ssize_t r = lib.pread(fd, p, left, off);
        if (r < 0) { std::fprintf(stderr, "ERR: chfs_pread %s -> %zd\n", path.c_str(), r); std::exit(2); }
        if (r == 0) { std::fprintf(stderr, "EOF on chfs %s\n", path.c_str()); std::exit(2); }
        p += r; left -= r; off += r;
    }
    lib.close(fd);
}

// Read CHFS file into a HOST buffer, then cudaMemcpy(H2D).  Isolates the
// GPU-direct path -- if HostBounce gives the right answer and GpuDirect
// does not, the bug is in the libchfs CUDA-pointer code path on this
// install rather than in our staging.
static void chfs_load_into_device_host_bounce(ChfsLib& lib, const std::string& path,
                                              void* dev_dst, uint64_t bytes)
{
    int fd = lib.open(path.c_str(), 0);
    if (fd < 0) { std::fprintf(stderr, "ERR: chfs_open %s -> %d\n", path.c_str(), fd); std::exit(2); }
    std::vector<char> host(bytes);
    char* p = host.data();
    uint64_t left = bytes; off_t off = 0;
    while (left) {
        ssize_t r = lib.pread(fd, p, left, off);
        if (r < 0) { std::fprintf(stderr, "ERR: chfs_pread %s -> %zd\n", path.c_str(), r); std::exit(2); }
        if (r == 0) { std::fprintf(stderr, "EOF on chfs %s\n", path.c_str()); std::exit(2); }
        p += r; left -= r; off += r;
    }
    lib.close(fd);
    CK(cudaMemcpy(dev_dst, host.data(), bytes, cudaMemcpyHostToDevice));
}

// Concurrent pread: split into chunk-sized slices, fan out across N
// worker threads.  Mirrors fix #1 from
// CHFS-UM_DEV/bench/results/CHFS_SLOWNESS_NOTES.md ("the bottleneck is
// 1 inflight Mercury bulk RPC; let multiple workers issue RPCs").
// Each worker opens its own fd (chfs_open is cheap) so they don't share
// any libchfs-internal cursor.
static void chfs_load_into_device_concurrent(ChfsLib& lib, const std::string& path,
                                             void* dev_dst, uint64_t bytes,
                                             int concurrency,
                                             uint64_t chunk_bytes)
{
    if (concurrency <= 1 || bytes <= chunk_bytes) {
        chfs_load_into_device(lib, path, dev_dst, bytes);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(concurrency);
    std::vector<std::pair<uint64_t,uint64_t>> slices;
    for (uint64_t off = 0; off < bytes; off += chunk_bytes) {
        uint64_t sz = std::min<uint64_t>(chunk_bytes, bytes - off);
        slices.emplace_back(off, sz);
    }
    std::atomic<size_t> next_slice{0};
    char* dst_base = static_cast<char*>(dev_dst);
    for (int t = 0; t < concurrency; ++t) {
        workers.emplace_back([&, t]() {
            int fd = lib.open(path.c_str(), 0);
            if (fd < 0) {
                std::fprintf(stderr, "ERR: chfs_open(t=%d, %s) -> %d\n", t, path.c_str(), fd);
                std::exit(2);
            }
            for (;;) {
                size_t idx = next_slice.fetch_add(1, std::memory_order_relaxed);
                if (idx >= slices.size()) break;
                uint64_t off = slices[idx].first;
                uint64_t sz  = slices[idx].second;
                char* p = dst_base + off;
                uint64_t left = sz; uint64_t cur = off;
                while (left) {
                    ssize_t r = lib.pread(fd, p, left, static_cast<off_t>(cur));
                    if (r < 0) {
                        std::fprintf(stderr, "ERR: chfs_pread(t=%d) -> %zd\n", t, r);
                        std::exit(2);
                    }
                    if (r == 0) { std::fprintf(stderr, "EOF on chfs %s\n", path.c_str()); std::exit(2); }
                    p += r; left -= r; cur += r;
                }
            }
            lib.close(fd);
        });
    }
    for (auto& w : workers) w.join();
}

// -----------------------------------------------------------------
struct Cfg {
    Tier        tier = Tier::HBM;
    double      sf   = 1.0;
    std::string prefix;          // file path prefix for nvme/lustre/chfs
    int         year_target = 1993;
    ChfsMode    chfs_mode = ChfsMode::HostBounce;   // safe default; correctness first
    int         chfs_concurrency = 8;
    uint64_t    chfs_chunk_bytes = 64ull * 1024 * 1024;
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
        if (!(v = need("--tier")).empty())         cfg.tier = tier_from_str(v);
        else if (!(v = need("--sf")).empty())      cfg.sf = std::atof(v.c_str());
        else if (!(v = need("--prefix")).empty())  cfg.prefix = v;
        else if (!(v = need("--year")).empty())    cfg.year_target = std::atoi(v.c_str());
        else if (!(v = need("--csv")).empty())     cfg.csv = strdup(v.c_str());
        else if (!(v = need("--label")).empty())   cfg.label = strdup(v.c_str());
        else if (!(v = need("--chfs-mode")).empty()) {
            if (v == "gpu-direct")     cfg.chfs_mode = ChfsMode::GpuDirect;
            else if (v == "host-bounce") cfg.chfs_mode = ChfsMode::HostBounce;
            else if (v == "concurrent")  cfg.chfs_mode = ChfsMode::Concurrent;
            else { std::fprintf(stderr, "ERR: unknown --chfs-mode %s\n", v.c_str()); return 2; }
        }
        else if (!(v = need("--chfs-conc")).empty()) cfg.chfs_concurrency = std::atoi(v.c_str());
        else if (!(v = need("--chfs-chunk-mib")).empty()) cfg.chfs_chunk_bytes = (uint64_t)std::atoi(v.c_str()) * 1024 * 1024;
    }

    int dev = 0;
    CK(cudaSetDevice(dev));
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, dev));

    const uint64_t n_lo = ssb::lineorder_rows_for_sf(cfg.sf);
    const uint32_t n_dt = SSB_DATE_ROWS;

    static const char* tier_names[] = {"hbm","dram","nvme","lustre","chfs"};
    std::printf("ssb_q11 tier=%s sf=%.3f n_LINEORDER=%llu n_DATE=%u\n",
                tier_names[(int)cfg.tier], cfg.sf, (unsigned long long)n_lo, n_dt);

    // ----- alloc device buffers ----------------------------------------
    DevTables T;
    T.n_lo = n_lo;
    T.n_dt = n_dt;
    CK(cudaMalloc(&T.lo_od,  n_lo * sizeof(uint32_t)));
    CK(cudaMalloc(&T.lo_qty, n_lo * sizeof(uint8_t)));
    CK(cudaMalloc(&T.lo_ep,  n_lo * sizeof(uint32_t)));
    CK(cudaMalloc(&T.lo_dsc, n_lo * sizeof(uint8_t)));
    CK(cudaMalloc(&T.d_key,  n_dt * sizeof(uint32_t)));
    CK(cudaMalloc(&T.d_year, n_dt * sizeof(uint32_t)));

    // ----- LOAD -------------------------------------------------------
    cudaEvent_t le0, le1; CK(cudaEventCreate(&le0)); CK(cudaEventCreate(&le1));
    CK(cudaEventRecord(le0));

    double load_wall = 0;
    if (cfg.tier == Tier::HBM) {
        int blocks = p.multiProcessorCount * 32;
        int tpb    = 256;
        k_gen_date<<<blocks, tpb>>>(T.d_key, T.d_year, n_dt, SSB_DATE_YEAR_BASE);
        k_gen_lineorder<<<blocks, tpb>>>(T.lo_od, T.lo_qty, T.lo_ep, T.lo_dsc,
                                          T.d_key, n_lo, n_dt);
        CK(cudaDeviceSynchronize());
    }
    else if (cfg.tier == Tier::DRAM) {
        std::vector<uint32_t> h_dk(n_dt), h_dy(n_dt);
        for (uint32_t i = 0; i < n_dt; ++i) {
            uint32_t y = i / 365u;
            uint32_t d = i % 365u;
            uint32_t mm = (d / 31u) + 1u;
            uint32_t dd = (d % 31u) + 1u;
            h_dk[i] = (SSB_DATE_YEAR_BASE + y) * 10000u + mm * 100u + dd;
            h_dy[i] = SSB_DATE_YEAR_BASE + y;
        }
        std::vector<uint32_t> h_od(n_lo), h_ep(n_lo);
        std::vector<uint8_t>  h_qt(n_lo), h_ds(n_lo);
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static)
        #endif
        for (long long i = 0; i < (long long)n_lo; ++i) {
            uint32_t st = 0xACE10001u ^ static_cast<uint32_t>(i); if (st == 0) st = 1;
            uint32_t r1 = xorshift32_h(st);
            uint32_t r2 = xorshift32_h(st);
            uint32_t r3 = xorshift32_h(st);
            uint32_t r4 = xorshift32_h(st);
            h_od[i] = h_dk[r1 % n_dt];
            h_qt[i] = static_cast<uint8_t>(1 + (r2 % 50));
            h_ep[i] = 90000u + (r3 % 10410000u);
            h_ds[i] = static_cast<uint8_t>(r4 % 11u);
        }
        CK(cudaMemcpy(T.d_key,  h_dk.data(), n_dt * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(T.d_year, h_dy.data(), n_dt * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(T.lo_od,  h_od.data(), n_lo * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(T.lo_qty, h_qt.data(), n_lo * sizeof(uint8_t),  cudaMemcpyHostToDevice));
        CK(cudaMemcpy(T.lo_ep,  h_ep.data(), n_lo * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(T.lo_dsc, h_ds.data(), n_lo * sizeof(uint8_t),  cudaMemcpyHostToDevice));
    }
    else if (cfg.tier == Tier::NVMe || cfg.tier == Tier::Lustre) {
        if (cfg.prefix.empty()) { std::fprintf(stderr, "ERR: --prefix required\n"); return 2; }
        posix_load_into_device(ssb::path_d_datekey       (cfg.prefix), T.d_key,  n_dt * sizeof(uint32_t));
        posix_load_into_device(ssb::path_d_year          (cfg.prefix), T.d_year, n_dt * sizeof(uint32_t));
        posix_load_into_device(ssb::path_lo_orderdate    (cfg.prefix), T.lo_od,  n_lo * sizeof(uint32_t));
        posix_load_into_device(ssb::path_lo_quantity     (cfg.prefix), T.lo_qty, n_lo * sizeof(uint8_t));
        posix_load_into_device(ssb::path_lo_extendedprice(cfg.prefix), T.lo_ep,  n_lo * sizeof(uint32_t));
        posix_load_into_device(ssb::path_lo_discount     (cfg.prefix), T.lo_dsc, n_lo * sizeof(uint8_t));
    }
    else if (cfg.tier == Tier::CHFS) {
        if (cfg.prefix.empty()) { std::fprintf(stderr, "ERR: --prefix required (chfs path)\n"); return 2; }
        ChfsLib lib;
        if (!lib.load()) { std::fprintf(stderr, "ERR: cannot load libchfs\n"); return 2; }
        const char* server = std::getenv("CHFS_SERVER");
        if (lib.init(server) != 0) { std::fprintf(stderr, "ERR: chfs_init failed (CHFS_SERVER=%s)\n", server ? server : "(null)"); return 2; }
        if (lib.set_bulk_cache) lib.set_bulk_cache(1);
        auto load_one = [&](const std::string& path, void* dst, uint64_t bytes) {
            switch (cfg.chfs_mode) {
                case ChfsMode::GpuDirect:
                    chfs_load_into_device(lib, path, dst, bytes); break;
                case ChfsMode::HostBounce:
                    chfs_load_into_device_host_bounce(lib, path, dst, bytes); break;
                case ChfsMode::Concurrent:
                    chfs_load_into_device_concurrent(lib, path, dst, bytes,
                                                      cfg.chfs_concurrency,
                                                      cfg.chfs_chunk_bytes); break;
            }
        };
        load_one(ssb::path_d_datekey       (cfg.prefix), T.d_key,  n_dt * sizeof(uint32_t));
        load_one(ssb::path_d_year          (cfg.prefix), T.d_year, n_dt * sizeof(uint32_t));
        load_one(ssb::path_lo_orderdate    (cfg.prefix), T.lo_od,  n_lo * sizeof(uint32_t));
        load_one(ssb::path_lo_quantity     (cfg.prefix), T.lo_qty, n_lo * sizeof(uint8_t));
        load_one(ssb::path_lo_extendedprice(cfg.prefix), T.lo_ep,  n_lo * sizeof(uint32_t));
        load_one(ssb::path_lo_discount     (cfg.prefix), T.lo_dsc, n_lo * sizeof(uint8_t));
        lib.term();
    }
    CK(cudaEventRecord(le1));
    CK(cudaEventSynchronize(le1));
    float load_ms = 0.f;
    CK(cudaEventElapsedTime(&load_ms, le0, le1));
    load_wall = load_ms;

    // ----- BUILD DATE FILTER ------------------------------------------
    uint32_t cap = 1;
    while (cap < (uint32_t)n_dt * 2u) cap <<= 1;
    uint32_t cap_mask = cap - 1;
    uint32_t* d_ht = nullptr;
    CK(cudaMalloc(&d_ht, cap * sizeof(uint32_t)));
    CK(cudaMemset(d_ht, 0xFF, cap * sizeof(uint32_t)));

    cudaEvent_t ce0, ce1; CK(cudaEventCreate(&ce0)); CK(cudaEventCreate(&ce1));
    CK(cudaEventRecord(ce0));
    k_build_date_filter<<<p.multiProcessorCount * 32, 256>>>(
        T.d_key, T.d_year, n_dt, (uint32_t)cfg.year_target,
        d_ht, cap_mask);
    CK(cudaEventRecord(ce1));
    CK(cudaEventSynchronize(ce1));
    float build_ms = 0.f;
    CK(cudaEventElapsedTime(&build_ms, ce0, ce1));

    // ----- PROBE Q1.1 -------------------------------------------------
    unsigned long long *d_rev = nullptr, *d_cnt = nullptr;
    CK(cudaMalloc(&d_rev, sizeof(*d_rev)));
    CK(cudaMalloc(&d_cnt, sizeof(*d_cnt)));
    CK(cudaMemset(d_rev, 0, sizeof(*d_rev)));
    CK(cudaMemset(d_cnt, 0, sizeof(*d_cnt)));

    cudaEvent_t pe0, pe1; CK(cudaEventCreate(&pe0)); CK(cudaEventCreate(&pe1));
    CK(cudaEventRecord(pe0));
    k_probe_q11<<<p.multiProcessorCount * 32, 256>>>(
        T.lo_od, T.lo_qty, T.lo_ep, T.lo_dsc, n_lo,
        d_ht, cap_mask, d_rev, d_cnt);
    CK(cudaEventRecord(pe1));
    CK(cudaEventSynchronize(pe1));
    float probe_ms = 0.f;
    CK(cudaEventElapsedTime(&probe_ms, pe0, pe1));

    unsigned long long h_rev = 0, h_cnt = 0;
    CK(cudaMemcpy(&h_rev, d_rev, sizeof(h_rev), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&h_cnt, d_cnt, sizeof(h_cnt), cudaMemcpyDeviceToHost));

    const uint64_t lo_bytes  = ssb::lo_bytes(n_lo);
    const double   lo_gb     = lo_bytes / 1e9;
    const double   probe_gbps = lo_gb / (probe_ms / 1e3);

    std::printf("\n%-22s %12s\n", "phase", "wall_ms");
    std::printf("%-22s %12.3f   (tier=%s)\n",
                "load", load_wall, tier_names[(int)cfg.tier]);
    std::printf("%-22s %12.3f\n", "build (DATE filter)", build_ms);
    std::printf("%-22s %12.3f   probe %.3f GB/s (LINEORDER %.3f GB)\n",
                "probe Q1.1", probe_ms, probe_gbps, lo_gb);
    std::printf("answer: revenue=%llu matched=%llu (of %llu)\n",
                h_rev, h_cnt, (unsigned long long)n_lo);
    std::printf("\n");
    std::printf("end-to-end (load+build+probe) = %.3f ms\n",
                load_wall + build_ms + probe_ms);

    if (cfg.csv) {
        FILE* fp = std::fopen(cfg.csv, "a");
        if (fp) {
            std::fseek(fp, 0, SEEK_END);
            if (std::ftell(fp) == 0) {
                std::fprintf(fp, "query,tier,label,sf,n_lo,load_ms,build_ms,probe_ms,probe_gbps,revenue,matched,end_to_end_ms\n");
            }
            std::fprintf(fp, "\"Q1.1\",\"%s\",\"%s\",%.3f,%llu,%.3f,%.3f,%.3f,%.3f,%llu,%llu,%.3f\n",
                         tier_names[(int)cfg.tier], cfg.label, cfg.sf,
                         (unsigned long long)n_lo,
                         load_wall, build_ms, probe_ms, probe_gbps,
                         h_rev, h_cnt,
                         load_wall + build_ms + probe_ms);
            std::fclose(fp);
        }
    }
    CK(cudaFree(T.lo_od));
    CK(cudaFree(T.lo_qty));
    CK(cudaFree(T.lo_ep));
    CK(cudaFree(T.lo_dsc));
    CK(cudaFree(T.d_key));
    CK(cudaFree(T.d_year));
    CK(cudaFree(d_ht));
    CK(cudaFree(d_rev));
    CK(cudaFree(d_cnt));
    std::printf("DONE\n");
    return 0;
}
