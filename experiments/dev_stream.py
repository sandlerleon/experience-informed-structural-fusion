"""Development runs (dev seeds 0-2 only): tune nothing on confirmatory seeds."""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eisf import data as D, pipeline as PL, experience as X

kind = sys.argv[1] if len(sys.argv) > 1 else "heat"
seeds = [0, 1, 2]
KAPPAS = [30, 100, 300, 1000, 3000]
POL = ["always_act", "always_verify", "always_escalate", "conf", "conf_dd", "periodic", "ei", "ei_no_decay", "ei_fixed_lam", "ei_no_reliability", "self", "passive", "oracle"]
t0 = time.time()
mem = PL.ensemble(kind)
cal = PL.calibration(kind, mem)
print("cal", cal["coef"], cal["tol"], cal["sigma"], "train %.0fs" % (time.time() - t0), flush=True)
res = {}
for sc in ["stationary", "abrupt", "gradual", "volatile"]:
    for sd in seeds:
        st = D.stream(kind, sc, sd)
        ctx = PL.context(kind, st, mem, cal)
        for pol in POL:
            for k in KAPPAS:
                kw = {"period": 20} if pol == "periodic" else {}
                if pol == "ei_fixed_lam": kw["fixed_lam"] = 1 / 400
                a, e, c = X.run(ctx, pol, k, seed=sd, **kw)
                s = X.summarize(a, e, c, k, st)
                res.setdefault((sc, pol, k), []).append(s)
    print(sc, "done %.0fs" % (time.time() - t0), flush=True)
for sc in ["stationary", "abrupt", "gradual", "volatile"]:
    print("\n==", sc)
    print("%-18s" % "policy" + "".join("   J@%-6d" % k for k in KAPPAS) + "  err@1000 esc@1000 FC_act@1000")
    for pol in POL:
        row = [np.mean([s["J"] for s in res[(sc, pol, k)]]) for k in KAPPAS]
        s1 = res[(sc, pol, 1000)]
        fc = [s.get("q_FC", {}).get("p_act", np.nan) for s in s1]
        print("%-18s" % pol + "".join("%10.3f" % v for v in row) + "  %.4f  %.3f  %.2f" % (np.mean([s["err"] for s in s1]), np.mean([s["p_esc"] for s in s1]), np.nanmean(fc)))
