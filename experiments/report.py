"""Compact report of a stream-results file.  python experiments/report.py results/X.json"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eisf import analysis as A

meta, tab = A.load(sys.argv[1])
KS = [100, 300, 1000, 3000]
LAB = ["oracle", "always_act", "always_verify", "always_escalate", "conf", "conf_dd*", "periodic*", "ei", "ei_no_decay", "ei_fixed_lam",
       "ei_no_corr", "ei_no_verify", "ei_no_escalate", "ei_no_spot", "ei_no_reliability", "ei_feature_only", "ei_no_perception", "self", "passive"]
scens = sorted({k[0] for k in tab})
for sc in scens:
    print("\n==", sc, "  (J = compute cost + kappa x error, mean over seeds)")
    print("%-18s" % "" + "".join("%11s" % ("k=%d" % k) for k in KS) + "   esc@1000 exp@1000 err@1000")
    for l in LAB:
        vals = []
        for k in KS:
            ll = A.family_best(tab, sc, k, A.BASELINE_FAMILIES[l[:-1]]) if l.endswith("*") else l
            vals.append(A.vec(tab, sc, ll, k).mean())
        ll = A.family_best(tab, sc, 1000, A.BASELINE_FAMILIES[l[:-1]]) if l.endswith("*") else l
        e = A.vec(tab, sc, ll, 1000, "p_esc").mean(); x = A.vec(tab, sc, ll, 1000, "p_exp").mean(); er = A.vec(tab, sc, ll, 1000, "err").mean()
        print("%-18s" % l + "".join("%11.3f" % v for v in vals) + "   %.3f   %.3f   %.4f" % (e, x, er))
H = A.hypothesis_table(tab)
for h, v in H.items():
    print(h, "supported" if v["supported"] else "NOT supported", "share %.2f" % v.get("share", np.mean([r["ok"] for r in v["rows"]])))
    for r in v["rows"]:
        if not r["ok"]:
            print("   fail", {k: (tuple(round(x, 3) for x in vv) if isinstance(vv, tuple) else vv) for k, vv in r.items() if k != "ok"})
