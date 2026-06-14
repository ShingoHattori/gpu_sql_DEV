// ssb_gen -- write a synthetic SSB dataset to disk (column-per-file).
// Usage:
//   ssb_gen --sf SF --out-prefix PATH [--threads T]
//
// Produces:
//   PATH.LINEORDER.{orderdate,quantity,extendedprice,discount}.bin
//   PATH.DATE.{datekey,year}.bin
//
// Distributions follow the SSB spec roughly:
//   LO_ORDERDATE  uniform across the DATE window
//   LO_QUANTITY   uniform [1,50]
//   LO_DISCOUNT   uniform [0,10]
//   LO_EXTENDEDPRICE in cents, uniform [900_00, 105_000_00]
//                   (close enough to SSB's price range)
// Deterministic per seed.

#include "ssb_schema.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <thread>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

#ifdef _OPENMP
  #include <omp.h>
#endif

using ssb::SSB_DATE_ROWS;
using ssb::SSB_DATE_YEAR_BASE;
using ssb::SSB_DATE_YEARS;

static inline uint32_t xorshift32(uint32_t& s) {
    uint32_t x = s; x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    s = x ? x : 1; return s;
}

static void write_file(const std::string& path, const void* data, uint64_t bytes) {
    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) { std::perror(("open " + path).c_str()); std::exit(2); }
    const char* p = static_cast<const char*>(data);
    uint64_t left = bytes;
    while (left) {
        ssize_t w = ::write(fd, p, left);
        if (w < 0) { std::perror("write"); std::exit(2); }
        p   += w;
        left -= static_cast<uint64_t>(w);
    }
    ::fsync(fd);
    ::close(fd);
}

int main(int argc, char** argv) {
    double sf = 1.0;
    std::string outp;
    int threads = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* k) {
            return (a == k && i + 1 < argc) ? std::string(argv[++i]) : std::string();
        };
        std::string v;
        if (!(v = need("--sf")).empty())        sf = std::atof(v.c_str());
        else if (!(v = need("--out-prefix")).empty()) outp = v;
        else if (!(v = need("--threads")).empty()) threads = std::atoi(v.c_str());
    }
    if (outp.empty()) { std::fprintf(stderr, "ERR: --out-prefix required\n"); return 2; }
    if (threads <= 0) {
        threads = static_cast<int>(std::thread::hardware_concurrency());
        if (threads <= 0) threads = 1;
    }
#ifdef _OPENMP
    omp_set_num_threads(threads);
#endif

    const uint64_t n_lo = ssb::lineorder_rows_for_sf(sf);
    const uint64_t n_dt = SSB_DATE_ROWS;
    std::printf("ssb_gen sf=%.3f n_LINEORDER=%llu n_DATE=%llu threads=%d out=%s\n",
                sf, (unsigned long long)n_lo, (unsigned long long)n_dt, threads, outp.c_str());

    // DATE -- deterministic table.
    std::vector<uint32_t> d_key(n_dt), d_year(n_dt);
    for (int y = 0; y < SSB_DATE_YEARS; ++y) {
        int year = SSB_DATE_YEAR_BASE + y;
        for (int d = 0; d < ssb::SSB_DATE_ROWS_PER_YEAR; ++d) {
            uint64_t idx = static_cast<uint64_t>(y) * ssb::SSB_DATE_ROWS_PER_YEAR + d;
            // Pack as YYYYMMDD-ish; not strictly real calendar but stable.
            uint32_t mm = (d / 31) + 1;
            uint32_t dd = (d % 31) + 1;
            d_key[idx]  = static_cast<uint32_t>(year * 10000u + mm * 100u + dd);
            d_year[idx] = static_cast<uint32_t>(year);
        }
    }
    write_file(ssb::path_d_datekey(outp), d_key.data(), n_dt * sizeof(uint32_t));
    write_file(ssb::path_d_year(outp),    d_year.data(), n_dt * sizeof(uint32_t));

    // LINEORDER -- 4 columns generated in parallel.
    std::vector<uint32_t> lo_od (n_lo);
    std::vector<uint8_t>  lo_qty(n_lo);
    std::vector<uint32_t> lo_ep (n_lo);
    std::vector<uint8_t>  lo_dsc(n_lo);

    auto t0 = std::chrono::high_resolution_clock::now();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (long long i = 0; i < (long long)n_lo; ++i) {
        uint32_t st = 0xACE10001u ^ static_cast<uint32_t>(i);
        if (st == 0) st = 1;
        uint32_t r1 = xorshift32(st);                              // date pick
        uint32_t r2 = xorshift32(st);                              // qty
        uint32_t r3 = xorshift32(st);                              // price
        uint32_t r4 = xorshift32(st);                              // discount
        lo_od [i] = d_key[r1 % n_dt];
        lo_qty[i] = static_cast<uint8_t>(1 + (r2 % 50));            // 1..50
        // price cents: uniform [900_00, 105_000_00]
        lo_ep [i] = 900'00u + (r3 % (104'100'00u));
        lo_dsc[i] = static_cast<uint8_t>(r4 % 11u);                 // 0..10
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double gen_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("LINEORDER gen done in %.3f ms\n", gen_ms);

    auto t2 = std::chrono::high_resolution_clock::now();
    write_file(ssb::path_lo_orderdate    (outp), lo_od .data(), n_lo * sizeof(uint32_t));
    write_file(ssb::path_lo_quantity     (outp), lo_qty.data(), n_lo * sizeof(uint8_t));
    write_file(ssb::path_lo_extendedprice(outp), lo_ep .data(), n_lo * sizeof(uint32_t));
    write_file(ssb::path_lo_discount     (outp), lo_dsc.data(), n_lo * sizeof(uint8_t));
    auto t3 = std::chrono::high_resolution_clock::now();
    double write_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    std::printf("LINEORDER write %.3f ms (=%.2f MB/s)\n",
                write_ms,
                (n_lo * (2.0 * sizeof(uint32_t) + 2.0 * sizeof(uint8_t)) / 1e6) /
                    (write_ms / 1e3));
    std::printf("DONE\n");
    return 0;
}
