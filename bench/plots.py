#!/usr/bin/env python3
"""Render the gpu_sql_DEV result CSVs into PNG plots embedded by REPORT.md.

Reads each results/<bench>_<reqid>/results.csv, writes results/plots/*.png.
Single matplotlib (no seaborn) so the deps stay tight.
"""

from __future__ import annotations

import csv
import glob
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE   = os.path.dirname(os.path.abspath(__file__))
REPO   = os.path.abspath(os.path.join(HERE, os.pardir))
RES    = os.path.join(REPO, "results")
OUTDIR = os.path.join(RES, "plots")
os.makedirs(OUTDIR, exist_ok=True)


# Helper -----------------------------------------------------------------
def latest(glob_pat: str) -> str | None:
    cs = sorted(glob.glob(os.path.join(RES, glob_pat, "results.csv")))
    return cs[-1] if cs else None


def read_csv(path: str) -> list[dict]:
    with open(path) as fh:
        return list(csv.DictReader(fh))


def save(fig, name: str):
    out = os.path.join(OUTDIR, name)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")
    plt.close(fig)


# ------------------------------------------------------------------
# Plot 1: atomic primitives ops/sec (microbench)
# ------------------------------------------------------------------
def plot_atomic_primitives():
    src = latest("microbench_*")
    if not src:
        print("WARN: no microbench CSV"); return
    rows = read_csv(src)
    # Keep the first occurrence of each test (default config).
    first = {}
    for r in rows:
        if r["test"] not in first:
            first[r["test"]] = float(r["ops_per_sec"])
    # Order from highest to lowest.
    ordered = sorted(first.items(), key=lambda x: -x[1])
    names  = [n.replace(" (scaled-down)", "") for n, _ in ordered]
    values = [v for _, v in ordered]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.barh(names, values,
                   color=["#2563eb" if "atomicAdd" in n else
                          "#dc2626" if "CAS spinlock" in n else
                          "#16a34a" for n in names])
    ax.set_xscale("log")
    ax.set_xlabel("ops / sec  (log)")
    ax.set_title("H100 atomic primitive throughput")
    for b, v in zip(bars, values):
        ax.text(v * 1.05, b.get_y() + b.get_height() / 2,
                f"{v:.2e}", va="center", fontsize=9)
    save(fig, "atomic_primitives.png")


# ------------------------------------------------------------------
# Plot 2: STM v1 vs v2 vs warp_combined  contention curve
# ------------------------------------------------------------------
def plot_stm_contention():
    v1_src = latest("txn_stm_*[!2]") or latest("txn_stm_842*")
    v2_src = latest("txn_stm_v2_*")
    if not v1_src or not v2_src:
        print("WARN: missing stm csv"); return
    v1_rows = read_csv(v1_src)
    v2_rows = read_csv(v2_src)

    # v1: cols rows,commits_per_sec; treat as variant="v1_baseline"
    v1 = sorted(((int(r["rows"]), float(r["commits_per_sec"])) for r in v1_rows),
                key=lambda x: x[0])

    by_var = defaultdict(list)
    for r in v2_rows:
        by_var[r["variant"]].append((int(r["rows"]), float(r["commits_per_sec"])))
    for k in by_var:
        by_var[k].sort()

    fig, ax = plt.subplots(figsize=(9, 5))
    if v1:
        xs, ys = zip(*v1)
        ax.plot(xs, ys, "o--", color="#9ca3af", label="v1 baseline (with retry-hist atomic)")
    style = {"baseline": ("#2563eb", "-"),
             "warp_combined": ("#dc2626", "-"),
             "batched": ("#16a34a", "--")}
    for v, pts in by_var.items():
        if not pts: continue
        xs, ys = zip(*pts)
        c, ls = style.get(v, ("#000000", "-"))
        ax.plot(xs, ys, marker="o", color=c, linestyle=ls,
                label=f"v2 {v}")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("rows (= contention; fewer rows -> more threads-per-row)")
    ax.set_ylabel("commits / sec  (log)")
    ax.set_title("STM commit throughput vs contention (1x H100)\n"
                 "v2 removes the per-commit retry-hist atomicAdd; warp_combined "
                 "rescues the high-contention regime")
    ax.grid(True, which="both", linestyle=":", alpha=0.4)
    ax.legend(loc="lower right", fontsize=9)

    # 30 K threads ref line
    ax.axvline(933888 / 100, color="#9ca3af", linestyle=":", alpha=0.5)
    ax.text(933888 / 100, ax.get_ylim()[1] * 0.5,
            "  ~100 threads/row\n  (cliff onset)",
            color="#9ca3af", fontsize=8, va="top")
    save(fig, "stm_contention.png")


# ------------------------------------------------------------------
# Plot 3: STM speedup heatmap (v2 baseline vs warp_combined)
# ------------------------------------------------------------------
def plot_stm_speedup():
    v2_src = latest("txn_stm_v2_*")
    if not v2_src:
        print("WARN: missing txn_stm_v2"); return
    rows = read_csv(v2_src)
    by_var = defaultdict(dict)
    for r in rows:
        by_var[r["variant"]][int(r["rows"])] = float(r["commits_per_sec"])
    if "baseline" not in by_var or "warp_combined" not in by_var:
        return

    common = sorted(set(by_var["baseline"]) & set(by_var["warp_combined"]))
    base = np.array([by_var["baseline"][k] for k in common])
    wc   = np.array([by_var["warp_combined"][k] for k in common])
    bat  = np.array([by_var.get("batched", {}).get(k, np.nan) for k in common])

    fig, ax = plt.subplots(figsize=(9, 4.5))
    width = 0.27
    xs = np.arange(len(common))
    ax.bar(xs - width, wc / base, width, color="#dc2626", label="warp_combined / baseline")
    ax.bar(xs,        np.ones_like(base), width, color="#2563eb", label="baseline (= 1.0)")
    ax.bar(xs + width, bat / base, width, color="#16a34a", label="batched / baseline")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{k}" for k in common])
    ax.set_xlabel("rows (= contention dimension)")
    ax.set_ylabel("speedup vs v2 baseline (x)")
    ax.set_yscale("log")
    ax.axhline(1, color="black", linewidth=0.5)
    ax.set_title("STM variant speedup vs v2 baseline\n"
                 "warp_combined wins everywhere it matters (rows <= 4096); "
                 "batched is a tie")
    for i, v in enumerate(wc / base):
        ax.text(i - width, v * 1.1, f"{v:.0f}x", ha="center", fontsize=8)
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", which="both", linestyle=":", alpha=0.3)
    save(fig, "stm_speedup.png")


# ------------------------------------------------------------------
# Plot 4: hash_join GPU vs CPU (build / probe-count / probe-materialise)
# ------------------------------------------------------------------
def plot_hash_join_gpu_vs_cpu():
    gpu_src = latest("hash_join_84[0-9]*[!_]")  # numeric only
    cpu_src = latest("hash_join_cpu_*")
    if not gpu_src or not cpu_src:
        print("WARN: missing hash_join CSV"); return

    gpu_rows = read_csv(gpu_src)
    cpu_rows = read_csv(cpu_src)

    # Pick the "med" config: build=4M probe=16M match=50.
    target_b, target_p = 4194304, 16777216
    def pick(rows, phase, **kw):
        for r in rows:
            if r["phase"].strip('"') != phase: continue
            if int(r["build_rows"]) != target_b: continue
            if int(r["probe_rows"]) != target_p: continue
            if int(r["match_pct"]) != 50: continue
            ok = all(int(r.get(k, -1)) == v for k, v in kw.items())
            if ok: return float(r["gbps"])
        return None

    phases = ["build", "probe_count", "probe_materialise"]
    cpu1   = [pick(cpu_rows, p, threads=1)   for p in phases]
    cpu48  = [pick(cpu_rows, p, threads=48)  for p in phases]
    gpu    = [pick(gpu_rows, p)              for p in phases]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    xs = np.arange(len(phases))
    width = 0.27
    ax.bar(xs - width, cpu1,  width, color="#9ca3af", label="CPU 1-thread")
    ax.bar(xs,         cpu48, width, color="#2563eb", label="CPU 48-thread (OpenMP)")
    ax.bar(xs + width, gpu,   width, color="#dc2626", label="GPU H100 (atomicCAS+atomicAdd)")
    ax.set_xticks(xs)
    ax.set_xticklabels(["build (R inserts)",
                         "probe (count only)",
                         "probe + materialise"])
    ax.set_yscale("log")
    ax.set_ylabel("GB/s (log)")
    ax.set_title("Hash join GB/s -- GPU H100 vs CPU 48-thread\n"
                 "(4M build, 16M probe, 50% match, in-HBM/in-DRAM)")
    for i in range(len(phases)):
        for j, v in enumerate([cpu1[i], cpu48[i], gpu[i]]):
            if v is None: continue
            ax.text(xs[i] + (j - 1) * width, v * 1.15,
                    f"{v:.1f}", ha="center", fontsize=8)
    ax.legend()
    ax.grid(True, axis="y", which="both", linestyle=":", alpha=0.3)
    save(fig, "hash_join_gpu_vs_cpu.png")

    # Speedup table figure
    fig, ax = plt.subplots(figsize=(8, 3))
    cell = []
    for i, p in enumerate(phases):
        cpu_val = cpu48[i] or float("nan")
        gpu_val = gpu[i] or float("nan")
        cell.append([f"{cpu_val:.2f}", f"{gpu_val:.2f}",
                     f"{gpu_val / cpu_val:.1f}x"])
    ax.axis("off")
    tbl = ax.table(cellText=cell,
                   rowLabels=phases,
                   colLabels=["CPU 48-thread GB/s", "GPU H100 GB/s", "GPU speedup"],
                   loc="center", cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(10)
    tbl.scale(1.0, 2.0)
    ax.set_title("Hash join GPU/CPU speedup (med 4M/16M)")
    save(fig, "hash_join_speedup_table.png")


# ------------------------------------------------------------------
# Plot 5: SSB Q1.1 5-tier end-to-end breakdown
# ------------------------------------------------------------------
def plot_ssb_tiers():
    src = latest("ssb_q11_v2_*") or latest("ssb_q11_84*")
    if not src:
        print("WARN: missing ssb csv"); return
    rows = read_csv(src)
    # Pick one row per tier label (use first; for chfs we keep all).
    series = []
    seen_label = set()
    for r in rows:
        if r["query"].strip('"') != "Q1.1": continue
        label = r.get("label", "").strip('"') or r["tier"].strip('"')
        if label in seen_label: continue
        seen_label.add(label)
        series.append({
            "label":    label,
            "load":     float(r["load_ms"]),
            "build":    float(r["build_ms"]),
            "probe":    float(r["probe_ms"]),
            "ok":       int(r["matched"]) == 1121693,
        })
    # Sort so HBM is first, CHFS last.
    order = ["hbm", "dram_omp", "dram", "nvme", "lustre",
             "chfs_concurrent_16x32MiB", "chfs_concurrent_8x64MiB",
             "chfs_gpu_direct", "chfs_host_bounce"]
    series.sort(key=lambda s: order.index(s["label"]) if s["label"] in order else 99)

    fig, ax = plt.subplots(figsize=(10, 5))
    xs = np.arange(len(series))
    load  = np.array([s["load"]  for s in series])
    build = np.array([s["build"] for s in series])
    probe = np.array([s["probe"] for s in series])

    ax.bar(xs, load,  label="load",  color="#9ca3af")
    ax.bar(xs, build, bottom=load,           label="build (DATE filter)", color="#2563eb")
    ax.bar(xs, probe, bottom=load + build,   label="probe Q1.1",          color="#dc2626")

    for i, s in enumerate(series):
        total = s["load"] + s["build"] + s["probe"]
        mark = "" if s["ok"] else "  WRONG"
        ax.text(i, total * 1.02, f"{total:.1f} ms{mark}",
                ha="center", fontsize=8, color="black" if s["ok"] else "red")

    ax.set_xticks(xs)
    ax.set_xticklabels([s["label"] for s in series], rotation=25, ha="right")
    ax.set_yscale("log")
    ax.set_ylabel("ms  (log; stacked load + build + probe)")
    ax.set_title("SSB Q1.1 end-to-end across 5 storage tiers (SF=10, 60M rows)\n"
                 "Compute (build+probe) is ~0.7 ms tier-independent; load dominates everywhere except HBM")
    ax.legend()
    ax.grid(True, axis="y", which="both", linestyle=":", alpha=0.3)
    save(fig, "ssb_tiers.png")


# ------------------------------------------------------------------
# Plot 6: DRAM-tier OpenMP fix headline
# ------------------------------------------------------------------
def plot_dram_omp_fix():
    v1_src = latest("ssb_q11_84[0-9]*[!_]")  # 842141 (v1)
    v2_src = latest("ssb_q11_v2_*")
    if not (v1_src and v2_src):
        return
    def find(src, label):
        for r in read_csv(src):
            if r["query"].strip('"') != "Q1.1": continue
            if r.get("label", "").strip('"') == label: return float(r["load_ms"])
            if r["tier"].strip('"') == label and "label" not in r:
                return float(r["load_ms"])
        # fallback: try by tier
        for r in read_csv(src):
            if r["tier"].strip('"') == label: return float(r["load_ms"])
        return None
    v1_dram = find(v1_src, "dram")
    v2_dram = find(v2_src, "dram_omp")
    if v1_dram is None or v2_dram is None: return
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bars = ax.bar(["DRAM v1\n(single-thread bug)", "DRAM v2\n(OpenMP fixed)"],
                  [v1_dram, v2_dram], color=["#9ca3af", "#2563eb"])
    for b, v in zip(bars, [v1_dram, v2_dram]):
        ax.text(b.get_x() + b.get_width() / 2, v + 5,
                f"{v:.0f} ms", ha="center")
    ax.set_ylabel("DRAM-tier load time (ms)")
    ax.set_title(f"SSB Q1.1 DRAM tier: OpenMP fix\n"
                 f"{v1_dram / v2_dram:.2f}x faster ({v1_dram:.0f} -> {v2_dram:.0f} ms)")
    save(fig, "dram_omp_fix.png")


# ------------------------------------------------------------------
# Plot 7: SSB Q2.1 GPU vs CPU 4-table join speedup
# ------------------------------------------------------------------
def plot_ssb_q21():
    src = latest("ssb_q21_compare_*")
    if not src:
        print("WARN: no ssb_q21 compare csv"); return
    # The CSV mixes two row shapes (CPU has a `threads` column, GPU does
    # not).  csv.DictReader misaligns the GPU rows -- parse the raw line
    # split instead and dispatch by mode.
    data = {}
    with open(src) as fh:
        next(fh)  # header
        for line in fh:
            parts = [p.strip().strip('"') for p in line.strip().split(",")]
            if not parts or parts[0] != "Q2.1": continue
            mode = parts[1]
            if mode == "cpu":
                # query,mode,threads,sf,n_lo,build_ms,probe_ms,probe_gbps,total,end_to_end_ms
                threads = int(float(parts[2]))
                sf = float(parts[3])
                end_to_end = float(parts[9])
                label = ("CPU 1-thread" if threads == 1 else
                         "CPU 48-thread" if threads == 48 else f"CPU {threads}-thread")
            elif mode in ("fast", "naive"):
                # query,mode,sf,n_lo,build_ms,probe_ms,probe_gbps,total,end_to_end_ms
                if mode != "fast": continue
                sf = float(parts[2])
                end_to_end = float(parts[8])
                label = "GPU H100"
            else:
                continue
            data.setdefault(label, {})[sf] = end_to_end

    sfs = sorted({sf for d in data.values() for sf in d})
    fig, ax = plt.subplots(figsize=(9, 4.5))
    xs = np.arange(len(sfs))
    width = 0.27
    colors = {"CPU 1-thread": "#9ca3af",
              "CPU 48-thread": "#2563eb",
              "GPU H100": "#dc2626"}
    offset = {"CPU 1-thread": -1, "CPU 48-thread": 0, "GPU H100": +1}
    for label in ("CPU 1-thread", "CPU 48-thread", "GPU H100"):
        ys = [data.get(label, {}).get(sf, np.nan) for sf in sfs]
        bars = ax.bar(xs + offset[label] * width, ys, width,
                      color=colors[label], label=label)
        for x, y in zip(xs + offset[label] * width, ys):
            if not np.isnan(y):
                ax.text(x, y * 1.15, f"{y:.2f}", ha="center", fontsize=8)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"SF={sf:.0f}\n({int(sf*6e6)/1e6:.0f}M rows)" for sf in sfs])
    ax.set_yscale("log")
    ax.set_ylabel("end-to-end ms (log)")
    ax.set_title("SSB Q2.1 (4-table join + group by + sum) -- in-memory\n"
                 "Annotations = wall ms.  H100 vs CPU 48-thread: 13-17x at SF=1-25.")
    ax.legend()
    ax.grid(True, axis="y", which="both", linestyle=":", alpha=0.3)
    save(fig, "ssb_q21_gpu_vs_cpu.png")

    # Speedup line chart
    fig, ax = plt.subplots(figsize=(8, 4))
    cpu1   = np.array([data["CPU 1-thread"][sf]  for sf in sfs])
    cpu48  = np.array([data["CPU 48-thread"][sf] for sf in sfs])
    gpu    = np.array([data["GPU H100"][sf]      for sf in sfs])
    ax.plot(sfs, cpu1 / gpu,  "o-", color="#9ca3af", label="GPU vs CPU 1-thread")
    ax.plot(sfs, cpu48 / gpu, "s-", color="#dc2626", label="GPU vs CPU 48-thread (the headline)")
    for sf, v in zip(sfs, cpu48 / gpu):
        ax.text(sf, v * 1.05, f"{v:.1f}x", ha="center", fontsize=10, color="#dc2626")
    ax.axhline(10, color="black", linestyle="--", alpha=0.5)
    ax.text(sfs[0], 10.4, "  target = 10x", fontsize=9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("scale factor (LINEORDER rows / 6M)")
    ax.set_ylabel("speedup factor (log)")
    ax.set_title("SSB Q2.1 GPU H100 speedup vs CPU baselines (4-table join)")
    ax.legend()
    ax.grid(True, which="both", linestyle=":", alpha=0.3)
    save(fig, "ssb_q21_speedup.png")


# ------------------------------------------------------------------
# Plot 8: SSB Q2.1-Q4.1 GPU vs DuckDB (industry-standard OLAP)
# ------------------------------------------------------------------
def plot_ssb_vs_duckdb():
    gpu_src  = latest("ssb_multi_*")
    duck_src = latest("duckdb_*")
    if not gpu_src or not duck_src:
        print("WARN: missing ssb_multi or duckdb csv"); return

    # Load all rows from both into one flat list of (query, engine, sf, ms).
    pts = []  # list of dicts
    def load(path):
        out = []
        with open(path) as fh:
            for ln in fh.readlines()[1:]:
                p = [x.strip().strip('"') for x in ln.strip().split(",")]
                if len(p) < 9: continue
                q = p[0]
                if q.lower() not in ("q11", "q21", "q31", "q41"): continue
                engine = p[1]
                sf  = float(p[2])
                ms  = float(p[8])
                out.append({"q": q.lower(), "engine": engine, "sf": sf, "ms": ms})
        return out
    pts = load(gpu_src) + load(duck_src)

    queries = ["q21", "q31", "q41"]                   # the multi-join ones
    sfs = sorted({p["sf"] for p in pts if p["q"] in queries})

    # Grouped bar plot at SF=10 (the headline) -- 4 bars per query
    sf_focus = 10.0
    series = ["duckdb_1t", "duckdb_48t", "gpu"]
    colors = {"duckdb_1t": "#9ca3af",
              "duckdb_48t": "#2563eb",
              "gpu": "#dc2626"}
    pretty = {"duckdb_1t": "DuckDB 1-thread",
              "duckdb_48t": "DuckDB 48-thread",
              "gpu": "GPU H100"}
    fig, ax = plt.subplots(figsize=(10, 4.5))
    xs = np.arange(len(queries))
    width = 0.27
    for j, eng in enumerate(series):
        ys = []
        for q in queries:
            v = next((p["ms"] for p in pts
                       if p["q"] == q and p["sf"] == sf_focus and p["engine"] == eng), None)
            ys.append(v if v else 0)
        bars = ax.bar(xs + (j - 1) * width, ys, width,
                      label=pretty[eng], color=colors[eng])
        for x, y in zip(xs + (j - 1) * width, ys):
            if y > 0:
                ax.text(x, y * 1.1, f"{y:.1f}", ha="center", fontsize=8)
    ax.set_xticks(xs)
    ax.set_xticklabels([q.upper().replace("Q", "Q") + " (4-tbl join)"
                         if q == "q21" else
                        q.upper() + " (3-dim join)" if q == "q31" else
                        q.upper() + " (4-dim join)"
                        for q in queries])
    ax.set_yscale("log")
    ax.set_ylabel(f"end-to-end ms at SF={int(sf_focus)} (log)")
    ax.set_title(f"SSB Q2.1/3.1/4.1 -- GPU H100 vs DuckDB (SF={int(sf_focus)}, 60M rows)\n"
                 "DuckDB is the standard in-memory OLAP engine; same SQL, same data")
    ax.legend()
    ax.grid(True, axis="y", which="both", linestyle=":", alpha=0.3)
    save(fig, "ssb_vs_duckdb.png")

    # Speedup line per query across SF
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for q in queries:
        ratios = []
        sfs_q  = []
        for sf in sfs:
            gpu_ms  = next((p["ms"] for p in pts if p["q"] == q and p["sf"] == sf and p["engine"] == "gpu"), None)
            duck_ms = next((p["ms"] for p in pts if p["q"] == q and p["sf"] == sf and p["engine"] == "duckdb_48t"), None)
            if gpu_ms and duck_ms:
                ratios.append(duck_ms / gpu_ms)
                sfs_q.append(sf)
        if ratios:
            line, = ax.plot(sfs_q, ratios, marker="o", label=f"{q.upper()} -- 4-table join" if q == "q21" else
                                                              f"{q.upper()} -- 3-dim join" if q == "q31" else
                                                              f"{q.upper()} -- 4-dim join")
            for sf, v in zip(sfs_q, ratios):
                ax.text(sf, v * 1.05, f"{v:.0f}x", ha="center",
                        fontsize=10, color=line.get_color())
    ax.axhline(10, color="black", linestyle="--", alpha=0.5)
    ax.text(sfs[0], 10.5, "  10x target", fontsize=9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("scale factor (LINEORDER rows / 6M)")
    ax.set_ylabel("speedup factor (GPU H100 / DuckDB 48-thread, log)")
    ax.set_title("SSB GPU H100 speedup over DuckDB 48-thread (industry-standard OLAP)")
    ax.legend()
    ax.grid(True, which="both", linestyle=":", alpha=0.3)
    save(fig, "ssb_vs_duckdb_speedup.png")


# ------------------------------------------------------------------
def main():
    plot_atomic_primitives()
    plot_stm_contention()
    plot_stm_speedup()
    plot_hash_join_gpu_vs_cpu()
    plot_ssb_tiers()
    plot_dram_omp_fix()
    plot_ssb_q21()
    plot_ssb_vs_duckdb()


if __name__ == "__main__":
    main()
