"""SSB data synthesiser in numpy.  Same xorshift seed pattern as the
GPU ssb_q_multi.cu k_gen_lineorder so totals/checksums match exactly."""

from __future__ import annotations

import numpy as np


def _xorshift32(state: np.ndarray) -> np.ndarray:
    """Advance the in-place state and return a SNAPSHOT (copy) of the new
    value.  Callers store `r1, r2, ...` and expect them not to alias the
    state buffer -- without the copy() every r* would still point at the
    final state, silently corrupting all the downstream data.  This bug
    drove a 5x checksum mismatch with the GPU side before being fixed."""
    state ^= state << np.uint32(13)
    state ^= state >> np.uint32(17)
    state ^= state << np.uint32(5)
    state[state == 0] = 1
    return state.copy()


def synth(sf, n_lo, n_dt, n_p, n_s, n_c):
    # DATE
    y_arr = np.arange(n_dt, dtype=np.uint32) // np.uint32(365)
    d_arr = np.arange(n_dt, dtype=np.uint32) % np.uint32(365)
    mm = d_arr // np.uint32(31) + np.uint32(1)
    dd = d_arr % np.uint32(31) + np.uint32(1)
    year_base = 1992
    dkey  = (year_base + y_arr) * np.uint32(10000) + mm * np.uint32(100) + dd
    dyear = (year_base + y_arr).astype(np.uint32)

    # PART (200K)
    pi = np.arange(n_p, dtype=np.uint32)
    pkey  = pi + np.uint32(1)
    pmfgr = (np.uint32(1) + (pi // np.uint32(40000)) % np.uint32(5)).astype(np.uint32)
    pcat  = (np.uint32(1) + (pi % np.uint32(25))).astype(np.uint32)
    pbrand = (np.uint32(1) + (pi % np.uint32(40))).astype(np.uint32)

    si = np.arange(n_s, dtype=np.uint32)
    skey  = si + np.uint32(1)
    sreg  = (np.uint32(1) + (si % np.uint32(5))).astype(np.uint32)
    snat  = (np.uint32(1) + (si % np.uint32(25))).astype(np.uint32)

    ci = np.arange(n_c, dtype=np.uint32)
    ckey  = ci + np.uint32(1)
    creg  = (np.uint32(1) + (ci % np.uint32(5))).astype(np.uint32)
    cnat  = (np.uint32(1) + (ci % np.uint32(25))).astype(np.uint32)

    # LINEORDER -- same xorshift sequence as GPU/CPU.
    i = np.arange(n_lo, dtype=np.uint32)
    st = np.uint32(0xACE10001) ^ i
    st[st == 0] = 1
    r1 = _xorshift32(st)
    r2 = _xorshift32(st)
    r3 = _xorshift32(st)
    r4 = _xorshift32(st)
    r5 = _xorshift32(st)
    r6 = _xorshift32(st)
    r7 = _xorshift32(st)
    r8 = _xorshift32(st)
    lo_od  = dkey[r1 % np.uint32(n_dt)]
    lo_qty = (np.uint32(1) + (r2 % np.uint32(50))).astype(np.uint32)
    lo_ep  = (np.uint32(90000) + (r3 % np.uint32(10410000))).astype(np.uint32)
    lo_dsc = (r4 % np.uint32(11)).astype(np.uint32)
    lo_pk  = (np.uint32(1) + (r5 % np.uint32(n_p))).astype(np.uint32)
    lo_sk  = (np.uint32(1) + (r6 % np.uint32(n_s))).astype(np.uint32)
    lo_ck  = (np.uint32(1) + (r7 % np.uint32(n_c))).astype(np.uint32)
    lo_rev = (np.uint32(100) + (r8 % np.uint32(1000000))).astype(np.uint32)
    lo_sc  = (np.uint32(50)  + ((r1 ^ r8) % np.uint32(800000))).astype(np.uint32)

    return {
        "LINEORDER": dict(LO_ORDERDATE=lo_od, LO_QUANTITY=lo_qty,
                          LO_EXTENDEDPRICE=lo_ep, LO_DISCOUNT=lo_dsc,
                          LO_PARTKEY=lo_pk, LO_SUPPKEY=lo_sk,
                          LO_CUSTKEY=lo_ck, LO_REVENUE=lo_rev,
                          LO_SUPPLYCOST=lo_sc),
        "DATE":     dict(D_DATEKEY=dkey, D_YEAR=dyear),
        "PART":     dict(P_PARTKEY=pkey, P_MFGR=pmfgr,
                         P_CATEGORY=pcat, P_BRAND=pbrand),
        "SUPPLIER": dict(S_SUPPKEY=skey, S_REGION=sreg, S_NATION=snat),
        "CUSTOMER": dict(C_CUSTKEY=ckey, C_REGION=creg, C_NATION=cnat),
    }
