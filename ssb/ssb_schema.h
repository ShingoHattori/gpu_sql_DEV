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

// LINEORDER columns we touch for Q1.1..Q4.1:
//   LO_ORDERDATE      (uint32)  date key (YYYYMMDD form)
//   LO_QUANTITY       (uint8)   1..50
//   LO_EXTENDEDPRICE  (uint32)  cents
//   LO_DISCOUNT       (uint8)   0..10
//   LO_PARTKEY        (uint32)  Q2/Q4
//   LO_SUPPKEY        (uint32)  Q2/Q3/Q4
//   LO_CUSTKEY        (uint32)  Q3/Q4
//   LO_REVENUE        (uint32)  cents, Q2/Q3
//   LO_SUPPLYCOST     (uint32)  cents, Q4
struct LineOrderCols {
    uint32_t* orderdate     = nullptr;
    uint8_t*  quantity      = nullptr;
    uint32_t* extendedprice = nullptr;
    uint8_t*  discount      = nullptr;
    uint32_t* partkey       = nullptr;
    uint32_t* suppkey       = nullptr;
    uint32_t* custkey       = nullptr;
    uint32_t* revenue       = nullptr;
    uint32_t* supplycost    = nullptr;
    uint64_t  n_rows        = 0;
};

struct DateCols {
    uint32_t* datekey       = nullptr;
    uint32_t* year          = nullptr;
    uint64_t  n_rows        = 0;
};

// SSB PART: 200K rows independent of SF.
// In real SSB the textual columns ('MFGR#1', 'MFGR#12', 'BRAND#1') are
// 1-step lookups; we pack them as compact ints (1..5, 1..25, 1..40).
constexpr uint32_t SSB_PART_ROWS    = 200000;
constexpr uint32_t SSB_PART_MFGR_N  = 5;       // 1..5
constexpr uint32_t SSB_PART_CAT_N   = 25;      // 1..25
constexpr uint32_t SSB_PART_BRAND_N = 40;      // 1..40
struct PartCols {
    uint32_t* partkey  = nullptr;
    uint8_t*  mfgr     = nullptr;
    uint8_t*  category = nullptr;
    uint8_t*  brand    = nullptr;
    uint64_t  n_rows   = 0;
};

// SSB SUPPLIER: 2_000 * SF rows.
// REGION 1..5 (AMERICA=1, ASIA=2, EUROPE=3, AFRICA=4, MIDDLE EAST=5)
// NATION 1..25 (5 per region)
constexpr uint32_t SSB_SUPP_PER_SF = 2000;
constexpr uint32_t SSB_REGION_N    = 5;
constexpr uint32_t SSB_NATION_N    = 25;
struct SupplierCols {
    uint32_t* suppkey = nullptr;
    uint8_t*  region  = nullptr;
    uint8_t*  nation  = nullptr;
    uint64_t  n_rows  = 0;
};

// SSB CUSTOMER: 30_000 * SF rows.
constexpr uint32_t SSB_CUST_PER_SF = 30000;
struct CustomerCols {
    uint32_t* custkey = nullptr;
    uint8_t*  region  = nullptr;
    uint8_t*  nation  = nullptr;
    uint64_t  n_rows  = 0;
};

inline uint64_t part_rows()              { return SSB_PART_ROWS; }
inline uint64_t supp_rows_for_sf(double sf) { return static_cast<uint64_t>(SSB_SUPP_PER_SF * sf + 0.5); }
inline uint64_t cust_rows_for_sf(double sf) { return static_cast<uint64_t>(SSB_CUST_PER_SF * sf + 0.5); }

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

inline std::string path_lo_partkey(const std::string& base)    { return base + ".LINEORDER.partkey.bin"; }
inline std::string path_lo_suppkey(const std::string& base)    { return base + ".LINEORDER.suppkey.bin"; }
inline std::string path_lo_custkey(const std::string& base)    { return base + ".LINEORDER.custkey.bin"; }
inline std::string path_lo_revenue(const std::string& base)    { return base + ".LINEORDER.revenue.bin"; }
inline std::string path_lo_supplycost(const std::string& base) { return base + ".LINEORDER.supplycost.bin"; }
inline std::string path_part_key(const std::string& base)      { return base + ".PART.key.bin"; }
inline std::string path_part_mfgr(const std::string& base)     { return base + ".PART.mfgr.bin"; }
inline std::string path_part_cat(const std::string& base)      { return base + ".PART.cat.bin"; }
inline std::string path_part_brand(const std::string& base)    { return base + ".PART.brand.bin"; }
inline std::string path_supp_key(const std::string& base)      { return base + ".SUPP.key.bin"; }
inline std::string path_supp_region(const std::string& base)   { return base + ".SUPP.region.bin"; }
inline std::string path_supp_nation(const std::string& base)   { return base + ".SUPP.nation.bin"; }
inline std::string path_cust_key(const std::string& base)      { return base + ".CUST.key.bin"; }
inline std::string path_cust_region(const std::string& base)   { return base + ".CUST.region.bin"; }
inline std::string path_cust_nation(const std::string& base)   { return base + ".CUST.nation.bin"; }

inline uint64_t lo_bytes(uint64_t n_rows) {
    return n_rows * (sizeof(uint32_t) + sizeof(uint8_t) +
                     sizeof(uint32_t) + sizeof(uint8_t));
}
inline uint64_t date_bytes() {
    return SSB_DATE_ROWS * (sizeof(uint32_t) + sizeof(uint32_t));
}

}  // namespace ssb
