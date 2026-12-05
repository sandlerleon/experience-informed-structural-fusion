"""E2-E5: decision streams.  Every policy, every error price kappa, every (scenario, seed) job.

python experiments/e2_streams.py KIND SET OUT [overrides as key=value ...]
  SET = dev (seeds 0-2) | confirm (seeds 100-109)
Writes results/OUT.json: {"meta": ..., "runs": [{scenario, seed, label, kappa, summary}, ...]}.
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import Pool
import numpy as np
from eisf import data as D, pipeline as PL, experience as X

KAPPAS = [10, 30, 100, 300, 1000, 3000, 10000]
SPECS = ([("always_act", "always_act", {}), ("always_verify", "always_verify", {}), ("always_escalate", "always_escalate", {}),
          ("oracle", "oracle", {}), ("conf", "conf", {})]
         + [("conf_dd_s%g" % s, "conf_dd", {"spot": s}) for s in (0.01, 0.03, 0.1)]
         + [("periodic_%d" % k, "periodic", {"period": k}) for k in (10, 20, 50, 100)]
         + [("ei", "ei", {}), ("ei_no_decay", "ei_no_decay", {}), ("ei_fixed_lam", "ei_fixed_lam", {"fixed_lam": 1 / 400}),
            ("ei_no_corr", "ei_no_corr", {}), ("ei_no_verify", "ei_no_verify", {}), ("ei_no_escalate", "ei_no_escalate", {}),
            ("ei_no_spot", "ei_no_spot", {}), ("ei_no_reliability", "ei_no_reliability", {}),
            ("ei_feature_only", "ei_feature_only", {}), ("ei_no_perception", "ei_no_perception", {}),
            ("self", "self", {}), ("passive", "passive", {})])
SEEDS = {"dev": [0, 1, 2], "confirm": list(range(100, 110))}


def job(args):
    kind, sc, sd, over, specs, kappas = args
    mem = PL.ensemble(kind)
    cal = PL.calibration(kind, mem)
    st = D.stream(kind, sc, sd)
    ctx = PL.context(kind, st, mem, cal, fault_seed=50_000 + sd * 13 + sorted(D.SCENARIOS).index(sc))
    out = []
    for label, pol, kw in specs:
        for k in kappas:
            a, e, c = X.run(ctx, pol, k, seed=sd, **{**over, **kw})
            out.append({"scenario": sc, "seed": sd, "label": label, "kappa": k, "s": X.summarize(a, e, c, k, ctx.st)})
    return out


def parse(argv):
    over = {}
    for a in argv:
        k, v = a.split("=")
        over[k] = float(eval(v))
    return over


if __name__ == "__main__":
    kind, sset, outname = sys.argv[1], sys.argv[2], sys.argv[3]
    over = parse(sys.argv[4:])
    scen = list(D.SCENARIOS)
    jobs = [(kind, sc, sd, over, SPECS, KAPPAS) for sd in SEEDS[sset] for sc in scen]
    t0 = time.time()
    runs = []
    with Pool(7) as pool:
        for r in pool.imap_unordered(job, jobs):
            runs.extend(r)
            print(r[0]["scenario"], r[0]["seed"], "%.0fs" % (time.time() - t0), flush=True)
    meta = {"kind": kind, "set": sset, "overrides": over, "defaults": X.DEFAULTS, "kappas": KAPPAS}
    json.dump({"meta": meta, "runs": runs}, open(os.path.join(D.ROOT, "results", outname + ".json"), "w"))
    print("done %.0fs" % (time.time() - t0))
