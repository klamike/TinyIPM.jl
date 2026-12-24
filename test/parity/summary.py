# Summary of sweep.jl CSVs: per (group, solver) status counts, iteration mean / p90 / max, and
# the comparison with MadNLP (status differs; worse = MadNLP OK/ACCEPT and TinyIPM not; better =
# the reverse; equal iterations with equal status).
#     python3 summary.py <dir-with-csvs> [--by-family]
import csv, sys, glob, os, collections, math
d = sys.argv[1]; byfam = "--by-family" in sys.argv
good = {"OK", "ACCEPT"}
rows = []
for f in sorted(glob.glob(os.path.join(d, "*.csv"))):
    g = os.path.basename(f)[:-4]
    for r in csv.DictReader(open(f)):
        r["group"] = g if not byfam else r["family"]
        rows.append(r)
mad = {(r["group"], r["family"], r["inst"]): r for r in rows if r["solver"] == "MadNLP"}
agg = collections.defaultdict(list)
for r in rows: agg[(r["group"], r["solver"])].append(r)
def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, math.ceil(q * len(v)) - 1)]
print("| set | solver | n | status counts | iter mean | p90 | max | status ≠ MadNLP | worse | better | iter = MadNLP | max dx | max dyz |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for (g, s), rs in sorted(agg.items(), key=lambda kv: (kv[0][0], kv[0][1] != "MadNLP", kv[0][1])):
    it = [int(r["iter"]) for r in rs]
    st = collections.Counter(r["status"] for r in rs)
    diff = worse = better = same_it = 0; dx = dyz = 0.0
    for r in rs:
        m = mad[(g, r["family"], r["inst"])]
        diff += r["status"] != m["status"]
        worse += (m["status"] in good) and (r["status"] not in good)
        better += (m["status"] not in good) and (r["status"] in good)
        same_it += r["iter"] == m["iter"] and r["status"] == m["status"]
        v = float(r["dx"])
        if not math.isnan(v): dx = max(dx, v)
        v = float(r.get("dyz", "nan"))
        if not math.isnan(v): dyz = max(dyz, v)
    sc = ", ".join(f"{k} {v}" for k, v in st.most_common())
    dash = s == "MadNLP"
    print(f"| {g} | {s} | {len(rs)} | {sc} | {sum(it)/len(it):.1f} | {pct(it, .9)} | {max(it)} | "
          + ("– | – | – | – | – | – |" if dash else f"{diff} | {worse} | {better} | {same_it} | {dx:.1e} | {dyz:.1e} |"))
