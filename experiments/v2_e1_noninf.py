"""H1 revisited as a formal non-inferiority test (PREREGISTRATION_v2.md, H17): structural fusion (SFP, H = 64) versus the
parameter-matched generic network (MLP-wide, H = 96) at 16 sensors, five NEW training seeds (10-14).  Margin: SFP's test
MAE may exceed the matched MLP's by at most 5%.  Non-inferiority holds if the one-sided 95% upper confidence bound of the
mean paired log-ratio log(MAE_SFP / MAE_MLP) is below log(1.05).  python experiments/v2_e1_noninf.py"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import Pool
import numpy as np
from scipy import stats
from experiments.e1_fusion import job
from eisf import data as D

SEEDS = [10, 11, 12, 13, 14]
MARGIN = 1.05

if __name__ == "__main__":
    for kind in ("heat",):
        D.training_inputs(kind, 16)
        jobs = [(kind, a, H, 16, s) for (a, H) in (("SFP", 64), ("MLP", 96)) for s in SEEDS]
        with Pool(7) as pool:
            res = pool.map(job, jobs)
        sfp = {r["seed"]: r["mae_clean"] for r in res if r["arch"] == "SFP"}
        mlp = {r["seed"]: r["mae_clean"] for r in res if r["arch"] == "MLP-wide"}
        lr = np.array([np.log(sfp[s] / mlp[s]) for s in SEEDS])
        ub = lr.mean() + stats.t.ppf(0.95, len(lr) - 1) * lr.std(ddof=1) / np.sqrt(len(lr))
        out = {"runs": res, "log_ratio_mean": float(lr.mean()), "ratio_mean": float(np.exp(lr.mean())),
               "ratio_upper95": float(np.exp(ub)), "margin": MARGIN, "noninferior": bool(np.exp(ub) < MARGIN)}
        json.dump(out, open(os.path.join(D.ROOT, "results", "v2_e1_noninf_%s.json" % kind), "w"), indent=1)
        print(kind, {k: v for k, v in out.items() if k != "runs"})
