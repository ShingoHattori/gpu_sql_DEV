// SSB minimal schema -- LINEORDER + DATE (enough for Q1.1).
// All numeric fields packed as int32 / int64 for simplicity (the real
// SSB spec uses richer types; we keep what the queries actually touch).
//
// File format on disk (--tier nvme/lustre/chfs):
//   <prefix>.LINEORDER.<col>.bin  (one column per file, row-major, no header)
//   <prefix>.DATE.<col>.bin
//
// Column files are loaded into a fixed-layout in-memory struct.
//
// Data sizes (SF = scale factor):
//   LINEORDER rows ~ 6_000_000 * SF
//   DATE       rows = 2556  (7 years x ~365 days)
#pragma once
#include <cstdint>
#include <string>

namespace ssb {

constexpr int      SSB_DATE_ROWS_PER_YEAR = 365;
constexpr int      SSB_DATE_YEARS         = 7;       // 1992..1998
constexpr int      SSB_DATE_YEAR_BASE     = 1992;
constexpr int      SSB_DATE_ROWS          = SSB_DATE_YEARS * SSB_DATE_ROWS_PER_YEAR;
                                                       // = 2555 (close to spec 2556)

constexpr uint32_t SSB_DATE_KEY_BASE      = 19920101u;
constexpr uint32_t SSB_DATE_KEY_INVALID   = 0xFFFFFFFFu;

// LINEORDER columns we touch for Q1.1:
//   LO_ORDERDATE      (uint32)  date key (YYYYMMDD form)
//   LO_QUANTITY       (uint8)   1..50
//   LO_EXTENDEDPRICE  (uint32)  cents
//   LO_DISCOUNT       (uint8)   0..10
// For later queries we add columns; keep the array-of-columns layout.
struct LineOrderCols {
    uint32_t* orderdate     = nullptr;
    uint8_t*  quantity      = nullptr;
    uint32_t* extendedprice = nullptr;
    uint8_t*  discount      = nullptr;
    uint64_t  n_rows        = 0;
};

struct DateCols {
    uint32_t* datekey       = nullptr;
    uint32_t* year          = nullptr;
    uint64_t  n_rows        = 0;
};

inline uint64_t lineorder_rows_for_sf(double sf) {
    return static_cast<uint64_t>(6'000'000.0 * sf);
}

inline std::string path_lo_orderdate(const std::string& base) {
    return base + ".LINEORDER.orderdate.bin";
}
inline std::string path_lo_quantity(const std::string& base) {
    return base + ".LINEORDER.quantity.bin";
}
inline std::string path_lo_extendedprice(const std::string& base) {
    return base + ".LINEORDER.extendedprice.bin";
}
inline std::string path_lo_discount(const std::string& base) {
    return base + ".LINEORDER.discount.bin";
}
inline std::string path_d_datekey(const std::string& base) {
    return base + ".DATE.datekey.bin";
}
inline std::string path_d_year(const std::string& base) {
    return base + ".DATE.year.bin";
}

inline uint64_t lo_bytes(uint64_t n_rows) {
    return n_rows * (sizeof(uint32_t) + sizeof(uint8_t) +
                     sizeof(uint32_t) + sizeof(uint8_t));
}
inline uint64_t date_bytes() {
    return SSB_DATE_ROWS * (sizeof(uint32_t) + sizeof(uint32_t));
}

}  // namespace ssb
