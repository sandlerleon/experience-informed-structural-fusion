"""Sensitivity of the v1 confirmatory results to the simulator-fault approximation (descriptive, revision).
The v1 streams (seeds 100-109) are re-run with the simulator re-initialized from the faulty sensors by direct numerical
data assimilation instead of the surrogate-based approximation; v1 policies and settings unchanged.
python experiments/v2_dsim_v1.py KIND -> results/v2_dsim_v1_KIND.json"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import Pool
import numpy as np
from eisf import data as D, pipeline as PL, experience as X
from experiments.e2_streams import SPECS, SEEDS

KAPPAS = [300, 1000, 3000]


def job(args):
    kind, sc, sd = args
    mem = PL.ensemble(kind); cal = PL.calibration(kind, mem)
    fs = 50_000 + sd * 13 + sorted(D.SCENARIOS).index(sc)
    ctx = PL.context2(kind, sc, sd, mem, cal, fs, mech="v1")
    f = ctx.fault > 0
    a_ = ctx.st["y_sim_obs_surrogate"][f] - ctx.st["y_sim"][f]; b_ = ctx.st["y_sim_obs"][f] - ctx.st["y_sim"][f]
    agree = {"n": int(f.sum()), "mae_approx": float(np.abs(a_).mean()), "mae_direct": float(np.abs(b_).mean()),
             "mae_diff": float(np.abs(a_ - b_).mean()), "corr": float(np.corrcoef(a_.ravel(), b_.ravel())[0, 1])}
    out = []
    for label, pol, kw in SPECS:
        if pol in ("self", "passive") or (pol.startswith("ei_") and label not in ("ei_no_perception", "ei_feature_only")):
            continue
        for k in KAPPAS:
            a, e, c = X.run(ctx, pol, k, seed=sd, **kw)
            out.append({"scenario": sc, "seed": sd, "label": label, "kappa": k, "s": X.summarize(a, e, c, k, ctx.st)})
    return out, (sc, sd, agree)


if __name__ == "__main__":
    kind = sys.argv[1]
    mem = PL.ensemble(kind)
    jobs = [(kind, sc, sd) for sd in SEEDS["confirm"] for sc in D.SCENARIOS]
    for kd, sc, sd in jobs:
        D.stream_params(kind, sc, sd)
    t0 = time.time(); runs, agree = [], []
    with Pool(7) as pool:
        for r, a in pool.imap_unordered(job, jobs):
            runs.extend(r); agree.append(a); print(a, "%.0fs" % (time.time() - t0), flush=True)
    json.dump({"meta": {"kind": kind}, "runs": runs, "agreement": agree}, open(os.path.join(D.ROOT, "results", "v2_dsim_v1_%s.json" % kind), "w"))
    print("done")
