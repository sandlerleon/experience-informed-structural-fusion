"""EI-SFP v2 confirmation (PREREGISTRATION_v2.md): every v1 and v2 policy, every error price, every (scenario, seed).

python experiments/v2_streams.py KIND SET OUT
  KIND = heat | burgers | rd ;  SET = confirm2 (seeds 200-209, v2 mechanisms) | dev (seeds 0-2, v1 mechanisms)
Writes results/OUT.json and per-stream traces (kappa = 1000) to results/v2_traces/."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import Pool
import numpy as np
from eisf import data as D, pipeline as PL, experience as X, experience2 as X2

KAPPAS = [10, 30, 100, 300, 1000, 3000, 10000]
K_SUB = [300, 1000, 3000]
SPECS_V1 = ([("always_act", "always_act", {}), ("always_verify", "always_verify", {}), ("always_escalate", "always_escalate", {}),
             ("oracle", "oracle", {}), ("conf", "conf", {}), ("ei", "ei", {})]
            + [("conf_dd_s%g" % s, "conf_dd", {"spot": s}) for s in (0.01, 0.03, 0.1)]
            + [("periodic_%d" % k, "periodic", {"period": k}) for k in (10, 20, 50, 100)])
SPECS_V2 = ([("ei2", "ei2", {}), ("ei2_noattr", "ei2", {"attr": 0}), ("ei2_rate", "ei2", {"hazard": "rate"}),
             ("ei2_fixed", "ei2", {"hazard": "fixed"}), ("ei2_nojump", "ei2", {"q_jump": 0.0}),
             ("ei2_nohazard", "ei2", {"hazard": "none", "q_jump": 0.0}), ("ei2_nofloor", "ei2", {"floor": 0}),
             ("ei2_noperc", "ei2", {"noperc": 1}), ("ei2_cmb", "ei2", {"channel": "CMB"}),
             ("conf_paid", "conf_paid", {}), ("knn_recency", "knn_recency", {})]
            + [("gp_lt%d_sf%s" % (lt, sf), "gp_local", {"gp_lt": lt, "gp_sf": {"D": None, "D3": 0.02}[sf]}) for lt in (400, 2000) for sf in ("D", "D3")]
            + [("bocpd_s%g" % s, "bocpd", {"spot": s}) for s in (0.01, 0.03, 0.1)]
            + [("adwin_s%g" % s, "adwin", {"spot": s}) for s in (0.01, 0.03, 0.1)]
            + [("periodic2_%d" % k, "periodic2", {"period": k}) for k in (5, 10, 20, 50, 100, 200)])
SPECS_RET = [("ret_%s_c%d" % (r, c), "ei2", {"ret": r, "cap": c}) for r in ("fifo", "random", "diversity", "utility") for c in (50, 100, 200)]
SEEDS = {"dev": [0, 1, 2], "confirm2": list(range(200, 210))}
MECH = {"dev": "v1", "confirm2": "v2"}
TRACE_DIR = os.path.join(D.ROOT, "results", "v2_traces")


def fault_seed(kind, sc, sd):
    return 50_000 + sd * 13 + sorted(D.SCENARIOS).index(sc) + (0 if kind == "heat" else 0)


def job(args):
    kind, sc, sd, sset = args
    mem = PL.ensemble(kind)
    cal = PL.calibration(kind, mem)
    ctx = PL.context2(kind, sc, sd, mem, cal, fault_seed(kind, sc, sd), mech=MECH[sset])
    out = []
    for label, pol, kw in SPECS_V1:
        for k in KAPPAS:
            a, e, c = X.run(ctx, pol, k, seed=sd, **kw)
            out.append({"scenario": sc, "seed": sd, "label": label, "kappa": k, "s": X.summarize(a, e, c, k, ctx.st)})
    for label, pol, kw in SPECS_V2:
        for k in KAPPAS:
            a, e, c = X2.run2(ctx, pol, k, seed=sd, **kw)
            out.append({"scenario": sc, "seed": sd, "label": label, "kappa": k, "s": X.summarize(a, e, c, k, ctx.st)})
    if kind == "heat":
        for label, pol, kw in SPECS_RET:
            for k in K_SUB:
                a, e, c = X2.run2(ctx, pol, k, seed=sd, **kw)
                out.append({"scenario": sc, "seed": sd, "label": label, "kappa": k, "s": X.summarize(a, e, c, k, ctx.st)})
    # traces for the reliability / expected-error calibration analysis (kappa = 1000)
    os.makedirs(TRACE_DIR, exist_ok=True)
    a, e, c, tr = X2.run2(ctx, "ei2", 1000, seed=sd, trace=1)
    X.run(ctx, "ei", 1000, seed=sd, trace=True); tr1 = X.LAST_TRACE
    np.savez_compressed(os.path.join(TRACE_DIR, "%s_%s_%s_%d.npz" % (kind, sset, sc, sd)),
                        **{"ei2_" + k: v for k, v in tr.items()}, **{"ei_" + k: v for k, v in tr1.items()},
                        act2=a, unf=ctx.st["unf"], fault=ctx.fault)
    return out


if __name__ == "__main__":
    kind, sset, outname = sys.argv[1], sys.argv[2], sys.argv[3]
    jobs = [(kind, sc, sd, sset) for sd in SEEDS[sset] for sc in D.SCENARIOS]
    t0 = time.time(); runs = []
    with Pool(7) as pool:
        for r in pool.imap_unordered(job, jobs):
            runs.extend(r); print(r[0]["scenario"], r[0]["seed"], "%.0fs" % (time.time() - t0), flush=True)
    meta = {"kind": kind, "set": sset, "defaults_v1": X.DEFAULTS, "defaults_v2": X2.DEFAULTS2, "kappas": KAPPAS}
    json.dump({"meta": meta, "runs": runs}, open(os.path.join(D.ROOT, "results", outname + ".json"), "w"))
    print("done %.0fs" % (time.time() - t0))
