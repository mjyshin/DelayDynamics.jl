import csv, sys
from collections import defaultdict

def load(path, arm):
    # S[d][season][k][h] = wis
    S = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for r in csv.DictReader(open(path)):
        if r["arm"] != arm:
            continue
        h = int(r["h"])
        if h > 4:
            continue
        S[int(r["d"])][r["season"]][int(r["k"])][h] = float(r["wis"])
    return S

def season_risk(S, d, s, hs):
    vals = [sum(v[h] for h in hs) / len(hs) for v in S[d][s].values() if all(h in v for h in hs)]
    return sum(vals) / len(vals)

CRIT = {"h1": [1], "h4": [4], "h1-4": [1, 2, 3, 4]}

def run(path, arm):
    S = load(path, arm)
    ds = sorted(S)
    seasons = sorted(S[ds[0]])
    print(f"\n== {arm} ({path.split('/')[-1]}), d = {ds}, seasons {seasons[0]}..{seasons[-1]}")
    for weights in ["equal", "linear"]:
        print(f"-- past-season weights: {weights}")
        out = {c: {"o1": [], "o4": [], "o14": [], "d": []} for c in CRIT}
        out.update({f"fixed d={d}": {"o1": [], "o4": [], "o14": [], "d": []} for d in ds})
        out["oracle h1-4"] = {"o1": [], "o4": [], "o14": [], "d": []}
        for i, s in enumerate(seasons):
            if i == 0 or s == "2024-2025":
                continue  # no past to select from; 2024-25 scored separately
            past = seasons[:i]
            w = [1.0] * len(past) if weights == "equal" else [float(j + 1) for j in range(len(past))]
            def pick(hs):
                score = {d: sum(wj * season_risk(S, d, p, hs) for wj, p in zip(w, past)) / sum(w) for d in ds}
                return min(score, key=score.get)
            choices = {c: pick(hs) for c, hs in CRIT.items()}
            choices.update({f"fixed d={d}": d for d in ds})
            choices["oracle h1-4"] = min(ds, key=lambda d: season_risk(S, d, s, CRIT["h1-4"]))
            for c, d in choices.items():
                out[c]["o1"].append(season_risk(S, d, s, [1]))
                out[c]["o4"].append(season_risk(S, d, s, [4]))
                out[c]["o14"].append(season_risk(S, d, s, CRIT["h1-4"]))
                out[c]["d"].append(d)
        print(f"{'selection':<14} {'WIS h=1':>8} {'WIS h=4':>8} {'L h1-4':>8}  chosen d by season")
        for c, o in out.items():
            m = lambda x: 1e4 * sum(x) / len(x)
            print(f"{c:<14} {m(o['o1']):8.2f} {m(o['o4']):8.2f} {m(o['o14']):8.2f}  {o['d']}")

run(sys.argv[1], "M0")
run(sys.argv[2], "GP_pkg")
