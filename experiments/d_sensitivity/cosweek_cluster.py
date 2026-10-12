import csv, os, statistics as st
from collections import defaultdict
D = os.path.expanduser("~/Projects/pasteur/phase-predict/output/flu-fr/valid/short/data/serial/")
def load(red, cos):
    L, keys = defaultdict(dict), defaultdict(set)
    for d in range(2, 16):
        tag = "_cos_week-true" if cos else ""
        f = f"{D}flu-fr_valid_short_data_serial_age-all{tag}_d-{d}_dt-1_n_samp-10000_reduce_delay-{red}_region-all.csv"
        if not os.path.exists(f): continue
        acc = defaultdict(list)
        for r in csv.DictReader(open(f)):
            if int(r["horizon"]) <= 4:
                acc[int(r["year"])].append(float(r["wis"])); keys[(int(r["year"]), d)].add((r["week"], r["horizon"]))
        for y, v in acc.items(): L[y][d] = 1e4 * st.mean(v)
    return L, keys
for red in ["PCAReducer", "DMapsReducer"]:
    B, kb = load(red, False); C, kc = load(red, True)
    same_keys = all(kb[k] == kc[k] for k in kc if k in kb)
    ident = sum(1 for y in C for d in C[y] if y in B and d in B[y] and abs(B[y][d] - C[y][d]) < 1e-9)
    print(f"\n== {red}: seasons {sorted(C)}; same origins/horizons as baseline: {same_keys}; identical cells: {ident}")
    print("season | base: max step%, TV, range/mean, best d | cos: max step%, TV, range/mean, best d | mean L base→cos")
    for y in sorted(C):
        out = []
        for L in (B[y], C[y]):
            ds = sorted(L); v = [L[d] for d in ds]; m = st.mean(v)
            steps = [abs(v[i+1]-v[i])/m for i in range(len(v)-1)]
            out.append((100*max(steps), sum(steps), (max(v)-min(v))/m, ds[v.index(min(v))], m))
        b, c = out
        print(f"{y} | {b[0]:4.0f} {b[1]:4.2f} {b[2]:4.2f} d={b[3]:2d} | {c[0]:4.0f} {c[1]:4.2f} {c[2]:4.2f} d={c[3]:2d} | {b[4]:5.1f}→{c[4]:5.1f}")
    allb = st.mean(st.mean(B[y].values()) for y in C); allc = st.mean(st.mean(C[y].values()) for y in C)
    print(f"overall mean L: {allb:.1f} → {allc:.1f}")
