"""Third phase (PREREGISTRATION_v3.md): EI-SFP v2 (unchanged code, unit-rescaled settings) and all baselines on the Tennessee
Eastman process soft-sensor task (eisf/tep.py).

python experiments/v3_tep_streams.py SET OUT [DELAY]
  SET = dev     (development: normal validation run + training fault runs 1-21, sensor-fault seeds 0-2)
      | confirm (confirmatory, after freeze-3: test runs d00_te (no process fault) and d01_te-d21_te, seeds 0-9)
  DELAY = learning delay of measurement results in decisions (default 0 = the pre-registered, idealized immediate
          availability; 10 = the analyzer delay of the slower target, post hoc correction)
Writes results/OUT.json."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import Pool
import numpy as np
from eisf import data as D, tep, experience2 as X2

KAPPAS = [5, 10, 20]
SPECS = ([("ei2", "ei2", {}), ("ei2_nohazard", "ei2", {"hazard": "none", "q_jump": 0.0}), ("ei2_noattr", "ei2", {"attr": 0}),
          ("ei2_fixed", "ei2", {"hazard": "fixed"}), ("ei2_noperc", "ei2", {"noperc": 1}),
          ("conf_paid", "conf_paid", {}), ("knn_recency", "knn_recency", {}), ("gp_local", "gp_local", {})]
         + [("bocpd_s%g" % s, "bocpd", {"spot": s}) for s in (0.01, 0.03, 0.1)]
         + [("adwin_s%g" % s, "adwin", {"spot": s}) for s in (0.01, 0.03, 0.1)]
         + [("periodic2_%d" % k, "periodic2", {"period": k}) for k in (5, 10, 20, 50, 100, 200)]
         + [("monitor_%s_s%g" % (a, s), "monitor", {"alarm_key": a, "spot": s}) for a in ("pca", "iforest") for s in (0.01, 0.03, 0.1)])
SEEDS = {"dev": [0, 1, 2], "confirm": list(range(10))}
STREAMS = {"dev": [("dev", f) for f in tep.FAULTS], "confirm": [("test", 0)] + [("test", f) for f in tep.FAULTS]}
_PLANT = None


def plant():
    global _PLANT
    if _PLANT is None:
        _PLANT = tep.Plant()
    return _PLANT


def fixed(ctx, k):
    st, pl = ctx.st, plant()
    out = {}
    for name, err, c in (("always_act", np.abs(ctx.ghat - st["y_true"]).mean(1), pl.c_act),
                         ("always_verify", np.abs(st["y_sim_obs"] - st["y_true"]).mean(1), 1.0),
                         ("always_escalate", np.zeros(ctx.T), 21.0)):
        a = np.full(ctx.T, {"always_act": 0, "always_verify": 1, "always_escalate": 2}[name])
        out[name] = tep.summarize(a, err, np.full(ctx.T, c), k, st)
    return out


DELAY = int(sys.argv[3]) if len(sys.argv) > 3 else 0


def job(args):
    kind, fault, sd, sset = args[:4]
    delay = args[4] if len(args) > 4 else 0
    pl = plant()
    ctx = tep.context(pl, kind, fault, 70_000 + 100 * fault + sd)
    out = []
    for k in KAPPAS:
        for name, s in fixed(ctx, k).items():
            out.append({"fault": fault, "seed": sd, "label": name, "kappa": k, "s": s})
        for label, pol, kw in SPECS:
            over = dict(pl.over); over.update(kw)
            if delay:
                over["learn_delay"] = delay
            a, e, c = X2.run2(ctx, pol, k, seed=sd, **over)
            out.append({"fault": fault, "seed": sd, "label": label, "kappa": k, "s": tep.summarize(a, e, c, k, ctx.st)})
    return out


if __name__ == "__main__":
    sset, outname = sys.argv[1], sys.argv[2]
    plant()                                                    # fit (and cache) the models in the main process
    jobs = [(kind, f, sd, sset, DELAY) for sd in SEEDS[sset] for kind, f in STREAMS[sset]]
    t0 = time.time(); runs = []
    with Pool(7) as pool:
        for r in pool.imap_unordered(job, jobs):
            runs.extend(r); print(r[0]["fault"], r[0]["seed"], "%.0fs" % (time.time() - t0), flush=True)
    pl = plant()
    meta = {"set": sset, "kappas": KAPPAS, "over": pl.over, "c_act": pl.c_act, "val_mae": pl.val_mae, "lam_v": pl.lam_v,
            "targets": "XMEAS38 (lag 10), XMEAS31 (lag 5)", "learn_delay": DELAY, "defaults_v2": X2.DEFAULTS2}
    json.dump({"meta": meta, "runs": runs}, open(os.path.join(D.ROOT, "results", outname + ".json"), "w"))
    print("done %.0fs" % (time.time() - t0))
