"""Paired-history experiment (H15, PREREGISTRATION_v2.md): does verified experience causally change decisions?

Two EI-SFP v2 machines with identical surrogate weights, code and settings live through different histories:
  machine A  1,000 episodes of a STATIONARY heat stream (recent verification, nominal physics)
  machine B  1,000 episodes of a VOLATILE heat stream (frequent hidden changes)
Both are then frozen and shown the SAME 300 probe observations (episodes 1000-1299 of the stationary stream, no sensor
faults), at kappa = 1000.  Interventions (applied to copies of the frozen machines):
  swap_full   A receives B's complete learned state (memories, hazard, change size) and vice versa
  swap_mem    only the episodic memories are exchanged (hazard and change size kept)
  delete      all experience records and learned estimates removed (back to the deployment state)
  shuffle     the verification times of the experience records are randomized within [0, t]
  reverse     the verification times are reversed (tau -> t - tau)
Outcomes per machine and condition: share of escalations, mean reliability R, mean expected act error, and the decision
loss J on the probes under two worlds: the nominal world (where A's experience is right) and B's final hidden regime
(where B's is right).  Seeds 300-309.  python experiments/v2_memory_causality.py -> results/v2_memory_causality.json"""
import sys, os, json, time, copy
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import Pool
import numpy as np
from eisf import data as D, pipeline as PL, experience2 as X2

KAPPA = 1000
N_HIST, N_PROBE = 1000, 300
SEEDS = list(range(300, 310))


def live(ctx, seed):
    c = X2.Controller(ctx, "ei2", seed)
    for t in range(N_HIST):
        c.step(t, KAPPA)
    return c


def lam_at(c, tau):
    h = np.asarray(c.Lam_hist)
    return h[np.clip(np.round(tau).astype(int), 0, len(h) - 1)]


def intervene(c, how, other=None, rng=None):
    c = copy.copy(c); c.__dict__ = copy.deepcopy({k: v for k, v in c.__dict__.items() if k != "ctx"}); c.ctx = None
    mp = c.mem_phys; lo, hi = mp.n0, mp.n()
    if how == "swap_full":
        keep_ctx = None
        c.__dict__.update(copy.deepcopy({k: v for k, v in other.__dict__.items() if k not in ("ctx",)}))
    elif how == "swap_mem":
        c.mem_phys = copy.deepcopy(other.mem_phys); c.mem_int = copy.deepcopy(other.mem_int)
        c.Lam, c.Lam_hist = other.Lam, copy.deepcopy(other.Lam_hist)
    elif how == "delete":
        c.mem_phys.n_exp = 0; c.mem_int.n_exp = 0
        P = c.P; c.lam = P["hz_a"] / P["hz_b"]; c.Lam = 0.0; c.Lam_hist = [0.0]; c.hz_ev = c.hz_ex = 0.0; c.D = P["D0"]
    elif how == "shuffle":
        tau = rng.uniform(0, N_HIST, hi - lo)
        mp.tau[lo:hi] = tau; mp.Lam[lo:hi] = lam_at(c, tau)
    elif how == "reverse":
        tau = N_HIST - mp.tau[lo:hi]
        mp.tau[lo:hi] = tau; mp.Lam[lo:hi] = lam_at(c, tau)
    return c


def probe(c, pctx, Ytrue_worlds):
    c.ctx = pctx; c.frozen = True
    acts, R, Eact, preds_err = [], [], [], {w: [] for w in Ytrue_worlds}
    costs = []
    for i in range(N_PROBE):
        z, g, u, ys = pctx.z[i], pctx.ghat[i], pctx.u[i], pctx.st["y_sim_obs"][i]
        c.t = N_HIST; c.kappa = KAPPA
        E, d_int, d_phys, s_phys, Rr, F, es = c.assess(z, u)
        J = KAPPA * E + c.c
        a = int(np.argmin(J))
        acts.append(a); R.append(Rr); Eact.append(E[0]); costs.append(c.c[a])
        for w, Y in Ytrue_worlds.items():
            pred = [g + d_int + d_phys, ys + d_phys, Y[i]][a]
            preds_err[w].append(float(np.abs(pred - Y[i]).mean()))
    acts = np.array(acts)
    out = {"p_act": float((acts == 0).mean()), "p_ver": float((acts == 1).mean()), "p_esc": float((acts == 2).mean()),
           "R": float(np.mean(R)), "E_act": float(np.mean(Eact))}
    for w in Ytrue_worlds:
        out["J_" + w] = float(np.mean(np.array(costs) + KAPPA * np.array(preds_err[w])))
    return out


def job(sd):
    kind = "heat"
    mem = PL.ensemble(kind); cal = PL.calibration(kind, mem)
    ctxA = PL.context2(kind, "stationary", sd, mem, cal, 70_000 + sd, mech="v2")
    ctxB = PL.context2(kind, "volatile", sd, mem, cal, 80_000 + sd, mech="v2")
    pctx = PL.context2(kind, "stationary", sd, mem, cal, 90_000 + sd, mech="v2", p_fault=0.0)
    # probes: episodes N_HIST.. of the stationary stream, re-indexed from 0
    sl = slice(N_HIST, N_HIST + N_PROBE)
    pctx.z, pctx.ghat, pctx.u = pctx.z[sl], pctx.ghat[sl], pctx.u[sl]
    pctx.st = {k: (v[sl] if hasattr(v, "__len__") and len(v) == 2000 else v) for k, v in pctx.st.items()}
    pctx.pch = {k: v[sl] for k, v in pctx.pch.items()}; pctx.fault = pctx.fault[sl]; pctx.clean = tuple(x[sl] for x in pctx.clean)
    # truth of the probes in B's final hidden regime
    stB = D.stream(kind, "volatile", sd, mech="v2")
    pP = D.stream_params(kind, "stationary", sd, mech="v2")
    q = {k: np.asarray(v)[sl].copy() for k, v in pP.items()}
    for k in D.NOMINAL_V2[kind]:
        q[k] = np.full(N_PROBE, float(stB["h_" + k][N_HIST - 1]))
    YB = D.solve(kind, q, workers=1) + np.random.default_rng(sd).normal(0, D.SIGMA_MEAS, (N_PROBE, 8))
    worlds = {"nominal": pctx.st["y_true"], "B_world": YB}
    A = live(ctxA, sd); B = live(ctxB, sd)
    fresh = X2.Controller(ctxA, "ei2", sd)
    rng = np.random.default_rng(sd)
    res = {"fresh": probe(intervene(fresh, "none"), pctx, worlds)}
    for name, m, other in (("A", A, B), ("B", B, A)):
        res[name] = probe(intervene(m, "none"), pctx, worlds)
        for how in ("swap_full", "swap_mem", "delete", "shuffle", "reverse"):
            res["%s_%s" % (name, how)] = probe(intervene(m, how, other, rng), pctx, worlds)
    res["B_world_changed"] = {k: float(stB["h_" + k][N_HIST - 1]) for k in D.NOMINAL_V2[kind]}
    res["n_exp"] = {"A": int(A.mem_phys.n_exp), "B": int(B.mem_phys.n_exp)}
    return sd, res


if __name__ == "__main__":
    t0 = time.time(); out = {}
    for sd in SEEDS:                                   # streams are generated in the main process (nested pools)
        D.stream("heat", "stationary", sd, mech="v2"); D.stream("heat", "volatile", sd, mech="v2")
        D.stream_params("heat", "stationary", sd, mech="v2")
    print("streams %.0fs" % (time.time() - t0), flush=True)
    with Pool(7) as pool:
        for sd, r in pool.imap_unordered(job, SEEDS):
            out[sd] = r; print(sd, "%.0fs" % (time.time() - t0), {k: round(v["p_esc"], 3) for k, v in r.items() if isinstance(v, dict) and "p_esc" in v}, flush=True)
    json.dump(out, open(os.path.join(D.ROOT, "results", "v2_memory_causality.json"), "w"), indent=1)
    print("done")
