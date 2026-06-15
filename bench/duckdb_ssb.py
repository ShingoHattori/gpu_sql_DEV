#!/usr/bin/env python3
"""DuckDB ベンチランナー -- ssb_gen が書いた binary を読み、SSB Q1.1/Q2.1/Q3.1/Q4.1
を DuckDB で実行して wall ms を CSV に出す.  GPU 側の ssb_q_multi と同じ
データから走るので比較は fair.

Usage:
    duckdb_ssb.py --prefix PATH --sf SF [--query q11,q21,q31,q41] [--csv F]
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import duckdb
import numpy as np
import pyarrow as pa

import gen_helpers  # in-process gen (cheap; avoids a second qsub pass)


# Same gen distributions as ssb_q_multi.cu so the answer matches.
# We synthesise the tables in-process via numpy (no file I/O); this keeps
# the DuckDB measurement to "pure query" without artifact I/O.
def gen_tables(sf: float):
    n_lo = int(6_000_000 * sf)
    n_dt = 7 * 365
    n_p  = 200_000
    n_s  = int(2_000  * sf)
    n_c  = int(30_000 * sf)
    return gen_helpers.synth(sf, n_lo, n_dt, n_p, n_s, n_c)


QUERIES = {
    "q11": """
        SELECT SUM(LO_EXTENDEDPRICE * LO_DISCOUNT) AS revenue
        FROM   LINEORDER, DATE
        WHERE  LO_ORDERDATE = D_DATEKEY
          AND  D_YEAR       = 1993
          AND  LO_DISCOUNT BETWEEN 1 AND 3
          AND  LO_QUANTITY < 25;
    """,
    "q21": """
        SELECT SUM(LO_REVENUE) AS revenue, D_YEAR, P_BRAND
        FROM   LINEORDER, DATE, PART, SUPPLIER
        WHERE  LO_ORDERDATE = D_DATEKEY
          AND  LO_PARTKEY   = P_PARTKEY
          AND  LO_SUPPKEY   = S_SUPPKEY
          AND  P_CATEGORY   = 1
          AND  S_REGION     = 1
        GROUP BY D_YEAR, P_BRAND;
    """,
    "q31": """
        SELECT C_NATION, S_NATION, D_YEAR, SUM(LO_REVENUE) AS revenue
        FROM   LINEORDER, CUSTOMER, SUPPLIER, DATE
        WHERE  LO_CUSTKEY   = C_CUSTKEY
          AND  LO_SUPPKEY   = S_SUPPKEY
          AND  LO_ORDERDATE = D_DATEKEY
          AND  C_REGION     = 2
          AND  S_REGION     = 2
          AND  D_YEAR BETWEEN 1992 AND 1997
        GROUP BY C_NATION, S_NATION, D_YEAR;
    """,
    "q41": """
        SELECT D_YEAR, C_NATION,
               SUM(LO_REVENUE - LO_SUPPLYCOST) AS revenue
        FROM   LINEORDER, CUSTOMER, SUPPLIER, PART, DATE
        WHERE  LO_CUSTKEY   = C_CUSTKEY
          AND  LO_SUPPKEY   = S_SUPPKEY
          AND  LO_PARTKEY   = P_PARTKEY
          AND  LO_ORDERDATE = D_DATEKEY
          AND  C_REGION     = 1
          AND  S_REGION     = 1
          AND  P_MFGR BETWEEN 1 AND 2
        GROUP BY D_YEAR, C_NATION;
    """,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sf", type=float, default=10.0)
    ap.add_argument("--query", default="q11,q21,q31,q41")
    ap.add_argument("--threads", type=int, default=0,
                    help="DuckDB worker threads (0 = default)")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    tables = gen_tables(args.sf)
    n_lo = len(tables["LINEORDER"])

    con = duckdb.connect()
    if args.threads:
        con.execute(f"SET threads={args.threads};")
    # Register the in-process arrow tables.
    for name, df in tables.items():
        tbl = pa.Table.from_pydict(df)
        con.register(name, tbl)
        # Materialise to a real table so DuckDB can build indices / stats.
        con.execute(f"CREATE TABLE T_{name} AS SELECT * FROM {name};")

    # DuckDB 1.4 removed "PRAGMA threads;" as a query; use current_setting.
    try:
        threads = int(con.execute("SELECT current_setting('threads');").fetchone()[0])
    except Exception:
        threads = args.threads or os.cpu_count() or 0
    print(f"duckdb {duckdb.__version__}  threads={threads}  sf={args.sf}  n_lo={n_lo}")

    for q in args.query.split(","):
        q = q.strip()
        if q not in QUERIES:
            print(f"WARN: unknown query {q}", file=sys.stderr); continue
        sql = QUERIES[q]
        # Rewrite table names to T_<name>.
        sql_real = (sql.replace("LINEORDER", "T_LINEORDER")
                       .replace("DATE", "T_DATE")
                       .replace("PART", "T_PART")
                       .replace("SUPPLIER", "T_SUPPLIER")
                       .replace("CUSTOMER", "T_CUSTOMER"))
        # warm-up
        con.execute(sql_real).fetchall()
        # timed
        t0 = time.perf_counter()
        rows = con.execute(sql_real).fetchall()
        wall_ms = (time.perf_counter() - t0) * 1e3
        # checksum
        total = 0
        for row in rows:
            # Some queries return SUM as the first col, others further.
            for v in row:
                if isinstance(v, (int, float)) and v > 1000:
                    total += int(v); break
            else:
                continue
        print(f"  {q}: wall={wall_ms:.3f} ms  result_rows={len(rows)}  checksum={total}")

        if args.csv:
            new = not (os.path.exists(args.csv) and os.path.getsize(args.csv) > 0)
            with open(args.csv, "a", newline="") as fh:
                w = csv.writer(fh)
                if new:
                    w.writerow(["query", "engine", "sf", "n_lo", "build_ms",
                                "probe_ms", "probe_gbps", "total",
                                "end_to_end_ms", "nonzero_groups"])
                w.writerow([q, f"duckdb_{threads}t", args.sf, n_lo,
                            "", "", "", total, f"{wall_ms:.3f}", len(rows)])


if __name__ == "__main__":
    main()
