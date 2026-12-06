"""v2 development (before freeze-2): heat streams, seeds 0-2, v1 mechanisms only.  Grid over the five new settings (hazard prior a/b, tolerance multiplier, spot rate, evidence jump q) of
EI-SFP v2; selection by mean relative regret to the hindsight selector at kappa in {300, 1000, 3000} (as in v1).
python experiments/v2_tune_dev.py -> results/v2_tune_dev.json"""
import sys, os, json, time, itertools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import Pool
import numpy as np
from eisf import data as D, pipeline as PL, experience as X, experience2 as X2

KAPPAS = [300, 1000, 3000]
GRID = [dict(hz_a=a, hz_b=b, tol_k=tk, eps=e, q_jump=q) for (a, b) in ((0.02, 50), (0.05, 250)) for tk in (1.0, 2.0)
        for e in (0.005, 0.01, 0.02) for q in (0.5, 0.8, 0.95)]


def job(args):
    sc, sd = args
    mem = PL.ensemble("heat"); cal = PL.calibration("heat", mem)
    ctx = PL.context2("heat", sc, sd, mem, cal, 50_000 + sd * 13 + sorted(D.SCENARIOS).index(sc))
    out = []
    for k in KAPPAS:
        a, e, c = X.run(ctx, "oracle", k, seed=sd); o = X.summarize(a, e, c, k, ctx.st)["J"]
        for lab in ("ei", "conf"):
            a, e, c = X.run(ctx, lab, k, seed=sd)
            out.append({"sc": sc, "sd": sd, "k": k, "lab": lab, "J": X.summarize(a, e, c, k, ctx.st)["J"], "oracle": o})
        for i, g in enumerate(GRID):
            a, e, c = X2.run2(ctx, "ei2", k, seed=sd, **g)
            out.append({"sc": sc, "sd": sd, "k": k, "lab": "g%d" % i, "J": X.summarize(a, e, c, k, ctx.st)["J"], "oracle": o})
    return out


if __name__ == "__main__":
    jobs = [(sc, sd) for sd in (0, 1, 2) for sc in D.SCENARIOS]
    t0 = time.time(); res = []
    with Pool(7) as pool:
        for r in pool.imap_unordered(job, jobs):
            res.extend(r); print(r[0]["sc"], r[0]["sd"], "%.0fs" % (time.time() - t0), flush=True)
    labs = sorted({r["lab"] for r in res})
    summ = {}
    for l in labs:
        rr = [r for r in res if r["lab"] == l]
        summ[l] = {"regret": float(np.mean([(r["J"] - r["oracle"]) / r["oracle"] for r in rr])),
                   **{sc: float(np.mean([r["J"] for r in rr if r["sc"] == sc and r["k"] == 1000])) for sc in D.SCENARIOS}}
    best = min([l for l in labs if l.startswith("g")], key=lambda l: summ[l]["regret"])
    json.dump({"grid": GRID, "runs": res, "summary": summ, "best": best, "best_settings": GRID[int(best[1:])]},
              open(os.path.join(D.ROOT, "results", "v2_tune_dev.json"), "w"), indent=1)
    for l in sorted(summ, key=lambda l: summ[l]["regret"]):
        print(l, GRID[int(l[1:])] if l.startswith("g") else "", {k: round(v, 3) for k, v in summ[l].items()})
