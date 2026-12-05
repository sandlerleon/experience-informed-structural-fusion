"""E1 (H1): one-pass structural fusion versus generic, attention and iterative (sequential-fold) inference.
python experiments/e1_fusion.py heat [seeds]  -> results/e1_<kind>.json"""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import Pool
import numpy as np
from eisf import data as D, models as Mo

ARCHS = [("RIDGE", 0), ("MLP", 64), ("MLP", 96), ("SFP", 64), ("ATT", 64), ("SEQ", 64)]
NS = [4, 8, 16, 32]


def nparams(m):
    return int(sum(p.data.size for p in m.params)) if hasattr(m, "params") else int(m.w.size)


def job(args):
    kind, arch, H, n_s, seed = args
    d = D.training_inputs(kind, n_s)
    r = np.random.default_rng(1000 + seed)
    S, G, Y = d["train_S"], d["train_G"], d["train_Y"]
    Mk = (r.random(S.shape) > r.uniform(0, 0.3, (len(S), 1))).astype(float)   # missing-sensor augmentation copy
    Sa, Ma, Ga, Ya = np.r_[S, S], np.r_[np.ones_like(S), Mk], np.r_[G, G], np.r_[Y, Y]
    n_g = G.shape[1]
    pos = D.sensors(kind, n_s) if kind == "heat" else np.c_[D.sensors(kind, n_s), np.zeros(n_s)]
    kw = {"pos": pos} if arch in ("ATT", "SEQ") else {}
    m = Mo.ARCH[arch](n_s, n_g, 8, H=H, seed=seed, **kw) if arch != "RIDGE" else Mo.RIDGE(n_s, n_g, 8)
    t = time.time()
    m.fit(Sa, Ma, Ga, Ya, d["val_S"], np.ones_like(d["val_S"]), d["val_G"], d["val_Y"], epochs=120 if arch in ("ATT", "SEQ") else 150, seed=seed)
    ttrain = time.time() - t
    St, Gt, Yt = d["test_S"], d["test_G"], d["test_Y"]
    one = np.ones_like(St)
    out = {"arch": arch if arch != "MLP" or H == 64 else "MLP-wide", "H": H, "n_s": n_s, "seed": seed, "params": nparams(m),
           "flops": int(m.flops()), "depth": int(m.depth()), "train_s": ttrain}
    out["mae_clean"] = float(np.abs(m.predict(St, one, Gt) - Yt).mean())
    sd = St.std()
    for eta in (0.01, 0.05, 0.10):
        rr = np.random.default_rng(7)
        out["mae_noise_%g" % eta] = float(np.abs(m.predict(St + rr.normal(0, eta * sd, St.shape), one, Gt) - Yt).mean())
    for q in (0.1, 0.3):
        rr = np.random.default_rng(8)
        Mq = (rr.random(St.shape) > q).astype(float)
        out["mae_missing_%g" % q] = float(np.abs(m.predict(St * Mq, Mq, Gt) - Yt).mean())
    out["mae_shift"] = float(np.abs(m.predict(d["shift_S"], np.ones_like(d["shift_S"]), d["shift_G"]) - d["shift_Y"]).mean())
    t = time.time()
    for _ in range(5):
        m.predict(St, one, Gt)
    out["us_per_pred"] = (time.time() - t) / 5 / len(St) * 1e6
    return out


if __name__ == "__main__":
    kind = sys.argv[1]
    seeds = [int(s) for s in sys.argv[2:]] or [0, 1, 2]
    for n_s in NS:
        D.training_inputs(kind, n_s)
    jobs = [(kind, a, H, n_s, s) for n_s in NS for (a, H) in ARCHS for s in seeds]
    jobs.sort(key=lambda j: -(j[3] * (5 if j[1] in ("ATT", "SEQ") else 1)))
    res = []
    with Pool(7) as pool:
        for r in pool.imap_unordered(job, jobs):
            res.append(r); print(r["arch"], r["n_s"], r["seed"], "%.4f" % r["mae_clean"], "%.0fs" % r["train_s"], flush=True)
    json.dump(res, open(os.path.join(D.ROOT, "results", "e1_%s.json" % kind), "w"), indent=1)
