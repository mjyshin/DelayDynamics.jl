import csv, glob, os, statistics as st
from collections import defaultdict

D = os.path.expanduser("~/Projects/pasteur/phase-predict/output/flu-fr/valid/short/data/serial/")
for red in ["PCAReducer", "DMapReducer", "UMAPReducer"]:
    L = defaultdict(dict)  # L[year][d]
    for d in range(2, 16):
        pat = (f"{D}flu-fr_valid_short_data_serial_age-all_bw-*_d-{d}_delay_week-false_dt-1_extend-true_"
               f"include_week-true_ker-Matern52Kernel_n_traj-10000_prop_mode-JointMode_red_delay-{red}_"
               f"red_phase-nothing_region-all_transf-transf_log.csv")
        fs = glob.glob(pat)
        if not fs:
            continue
        acc = defaultdict(list)
        for r in csv.DictReader(open(fs[0])):
            if r["aggregator"] == "Mixture":
                acc[int(r["year"])].append(float(r["wis"]))
        for y, v in acc.items():
            L[y][d] = st.mean(v)
    print(f"\n== {red}: L x1e4 by season (d = 2..15); biggest adjacent step |ΔL|/mean")
    for y in sorted(L):
        ds = sorted(L[y])
        vals = [L[y][d] for d in ds]
        m = st.mean(vals)
        steps = [(abs(vals[i + 1] - vals[i]) / m, ds[i]) for i in range(len(vals) - 1)]
        big = max(steps)
        tv = sum(s for s, _ in steps)
        print(f"{y}: " + " ".join(f"{1e4*v:5.1f}" for v in vals)
              + f" | max step {100*big[0]:4.0f}% at {big[1]}->{big[1]+1}, TV {tv:4.2f},"
              + f" best d {ds[vals.index(min(vals))]}, (max-min)/mean {(max(vals)-min(vals))/m:4.2f}")
