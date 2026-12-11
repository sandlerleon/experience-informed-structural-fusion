"""Paired-history experiment on the Tennessee Eastman process (H20, PREREGISTRATION_v3.md).

Two EI-SFP v2 machines with identical models, code and settings live through different 480-decision histories:
  machine A  the normal test run d00_te, decisions 0-479 (no process fault; 6% sensor faults)
  machine B  a test run with a strong process fault, decisions 0-479 (fault from decision 155; 6% sensor faults);
             B faults = those whose mean |target| after onset exceeded 2 standard deviations on the DEVELOPMENT runs:
             1, 5, 6, 7, 8, 12, 13, 18
Both are frozen and shown the SAME 300 probes: decisions 480-779 of d00_te without sensor faults, at kappa = 10.
Conditions: A, B, swap_full (complete learned states exchanged), delete (experience removed), and a fresh machine.
Seeds 0-4 per B fault (40 pairs).  python experiments/v3_tep_causality.py [DELAY] -> results/v3_tep_causality[_delayDELAY].json
(DELAY: learning delay of measurement results; 0 = pre-registered immediate availability)"""
import sys, os, json, time, copy
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import Pool
import numpy as np
from eisf import data as D, tep, experience2 as X2

KAPPA = 10
N_HIST, N_PROBE = 480, 300
B_FAULTS = [1, 5, 6, 7, 8, 12, 13, 18]
SEEDS = list(range(5))
DELAY = int(sys.argv[1]) if len(sys.argv) > 1 else 0
_PL = None


def plant():
    global _PL
    if _PL is None:
        _PL = tep.Plant()
    return _PL


def live(ctx, seed):
    c = X2.Controller(ctx, "ei2", seed, **dict(plant().over, learn_delay=DELAY))
    for t in range(N_HIST):
        c.step(t, KAPPA)
    return c


def intervene(c, how, other=None):
    c2 = copy.copy(c); c2.__dict__ = copy.deepcopy({k: v for k, v in c.__dict__.items() if k != "ctx"}); c2.ctx = None
    if how == "swap_full":
        c2.__dict__.update(copy.deepcopy({k: v for k, v in other.__dict__.items() if k != "ctx"}))
    elif how == "delete":
        c2.mem_phys.n_exp = 0; c2.mem_int.n_exp = 0
        P = c2.P; c2.lam = P["hz_a"] / P["hz_b"]; c2.Lam = 0.0; c2.Lam_hist = [0.0]; c2.hz_ev = c2.hz_ex = 0.0; c2.D = P["D0"]
    return c2


def probe(c, pctx):
    c.ctx = pctx; c.frozen = True
    acts, R = [], []
    for i in range(N_PROBE):
        c.t = N_HIST; c.kappa = KAPPA
        E, d_int, d_phys, s_phys, Rr, F, es = c.assess(pctx.z[i], pctx.u[i])
        acts.append(int(np.argmin(KAPPA * E + c.c))); R.append(Rr)
    acts = np.array(acts)
    return {"p_act": float((acts == 0).mean()), "p_ver": float((acts == 1).mean()), "p_esc": float((acts == 2).mean()), "R": float(np.mean(R))}


def job(args):
    fb, sd = args
    pl = plant()
    ctxA = tep.context(pl, "test", 0, 91_000 + sd)
    ctxB = tep.context(pl, "test", fb, 92_000 + 100 * fb + sd)
    pctx = tep.context(pl, "test", 0, 0, p_fault=0.0)
    sl = slice(N_HIST, N_HIST + N_PROBE)
    pctx.z, pctx.u, pctx.ghat = pctx.z[sl], pctx.u[sl], pctx.ghat[sl]
    A = live(ctxA, sd); B = live(ctxB, sd)
    fresh = X2.Controller(ctxA, "ei2", sd, **dict(pl.over, learn_delay=DELAY))
    res = {"fresh": probe(intervene(fresh, "none"), pctx), "A": probe(intervene(A, "none"), pctx), "B": probe(intervene(B, "none"), pctx),
           "A_swap_full": probe(intervene(A, "swap_full", B), pctx), "B_swap_full": probe(intervene(B, "swap_full", A), pctx),
           "A_delete": probe(intervene(A, "delete"), pctx), "B_delete": probe(intervene(B, "delete"), pctx),
           "n_exp": {"A": int(A.mem_phys.n_exp), "B": int(B.mem_phys.n_exp)}, "lam": {"A": A.lam, "B": B.lam}}
    return fb, sd, res


if __name__ == "__main__":
    plant(); t0 = time.time(); out = {}
    with Pool(7) as pool:
        for fb, sd, r in pool.imap_unordered(job, [(f, s) for f in B_FAULTS for s in SEEDS]):
            out["%d_%d" % (fb, sd)] = r
            print(fb, sd, "%.0fs" % (time.time() - t0), {k: round(v["p_esc"], 3) for k, v in r.items() if isinstance(v, dict) and "p_esc" in v}, flush=True)
    json.dump(out, open(os.path.join(D.ROOT, "results", "v3_tep_causality%s.json" % ("_delay%d" % DELAY if DELAY else "")), "w"), indent=1)
    print("done")
