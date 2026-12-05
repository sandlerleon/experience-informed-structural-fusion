"""Development-set tuning of four controller settings (D0, lam_min, eps, dmode) on heat seeds 0-2 only.
Score: mean relative regret to the hindsight oracle over scenarios, kappa in {100, 300, 1000, 3000} and seeds.
python experiments/tune_dev.py  -> results/tune_dev.json"""
import sys, os, json, itertools, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import Pool
import numpy as np
from eisf import data as D
from experiments.e2_streams import job

KS = [100, 300, 1000, 3000]
GRID = list(itertools.product([0.03, 0.06, 0.12], [1 / 5000, 1 / 2000, 1 / 1000], [0.005, 0.01, 0.02], [0, 1]))


def one(args):
    sc, sd = args
    specs = [("oracle", "oracle", {})] + [("ei|%g|%g|%g|%d" % g, "ei", {"D0": g[0], "lam_min": g[1], "eps": g[2], "dmode": g[3]}) for g in GRID]
    return job(("heat", sc, sd, {}, specs, KS))


if __name__ == "__main__":
    t0 = time.time()
    jobs = [(sc, sd) for sd in (0, 1, 2) for sc in D.SCENARIOS]
    runs = []
    with Pool(7) as pool:
        for r in pool.imap_unordered(one, jobs):
            runs.extend(r); print(r[0]["scenario"], r[0]["seed"], "%.0fs" % (time.time() - t0), flush=True)
    orc = {(r["scenario"], r["seed"], r["kappa"]): r["s"]["J"] for r in runs if r["label"] == "oracle"}
    score = {}
    for r in runs:
        if r["label"] == "oracle":
            continue
        o = orc[(r["scenario"], r["seed"], r["kappa"])]
        score.setdefault(r["label"], []).append((r["s"]["J"] - o) / o)
    ranked = sorted((float(np.mean(v)), l) for l, v in score.items())
    for s, l in ranked[:10]:
        print("%.4f" % s, l)
    json.dump({"ranked": ranked, "grid": GRID}, open(os.path.join(D.ROOT, "results", "tune_dev.json"), "w"), indent=1)
