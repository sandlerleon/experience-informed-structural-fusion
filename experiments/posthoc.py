"""POST HOC (after the confirmatory runs; exploratory, not pre-registered).
Variant: surprise measured against the simulator answer (attributes surprise to changes of the world, not to surrogate
extrapolation error).  python experiments/posthoc.py KIND -> results/posthoc_KIND.json"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import Pool
from eisf import data as D
from experiments.e2_streams import job, KAPPAS, SEEDS

SPECS = [("ei_sref", "ei", {"sref": 1}), ("ei_fixed_lam_sref", "ei_fixed_lam", {"sref": 1, "fixed_lam": 1 / 400}),
         ("ei_sref_cesc5", "ei", {"sref": 1, "c_esc": 5.0}), ("ei_cesc5", "ei", {"c_esc": 5.0}), ("conf_cesc5", "conf", {"c_esc": 5.0}),
         ("esc_cesc5", "always_escalate", {"c_esc": 5.0}), ("oracle_cesc5", "oracle", {"c_esc": 5.0}),
         ("ei_cesc100", "ei", {"c_esc": 100.0}), ("conf_cesc100", "conf", {"c_esc": 100.0}), ("esc_cesc100", "always_escalate", {"c_esc": 100.0}),
         ("oracle_cesc100", "oracle", {"c_esc": 100.0}), ("ei_sref_cesc100", "ei", {"sref": 1, "c_esc": 100.0})]

if __name__ == "__main__":
    kind = sys.argv[1]
    jobs = [(kind, sc, sd, {}, SPECS, KAPPAS) for sd in SEEDS["confirm"] for sc in D.SCENARIOS]
    t0 = time.time(); runs = []
    with Pool(7) as pool:
        for r in pool.imap_unordered(job, jobs):
            runs.extend(r); print(r[0]["scenario"], r[0]["seed"], "%.0fs" % (time.time() - t0), flush=True)
    json.dump({"meta": {"kind": kind, "posthoc": True}, "runs": runs}, open(os.path.join(D.ROOT, "results", "posthoc_%s.json" % kind), "w"))
    print("done")
