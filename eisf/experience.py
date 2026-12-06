# -*- coding: utf-8 -*-
"""Experience memory, experience reliability and the act / verify / escalate controller, with baselines and ablations.

Actions in each decision episode t (costs in units of one simulator run):
  act       fast surrogate g(x) + experience correction d_g(z)                  cost C_ACT (measured flop ratio)
  verify    simulator with nominal physics y_sim(x) + experience correction d_s   cost 1
  escalate  ground truth (measurement / inspection of the real system)          cost C_ESC (assumed, swept)
Only escalation reveals the actual physics; it is the only source of verified experience.

Experience-informed controller (EI):
  memory     M = {(z_j, r_g,j, r_s,j, tau_j)}: fused representation, residuals of surrogate and simulator against the
             verified outcome, time of verification
  kernel     k_j = exp(-|z - z_j|^2 / 2 s^2);  age weight a_j = exp(-lam (t - tau_j))
  familiarity    F = max_j k_j            reliability    R = max_j k_j a_j       (Familiarity != Reliability)
  correction     d = sum_j k_j a_j r_j / (sum_j k_j a_j + w0)
  change rate    lam = lam_min + (lam_max - lam_min) * EWMA(surprise at escalation)
  expected error of acting     e_act = e_sur(u) + (1 - R) D + s_r
  expected error of verifying  e_ver = (1 - R) D + s_r          (the simulator is blind to changes of the system)
  expected error of escalating e_esc = sigma_meas
  choose argmin_a  kappa * e_a + c_a;  with probability eps escalate anyway (spot check)
"""
import numpy as np

SIGMA_MEAS = 0.003

# D0, lam_min, eps and dmode were chosen on development streams only (experiments/tune_dev.py, results/tune_dev.json);
# everything else was fixed when the method was written.  Frozen at git tag freeze-1.
DEFAULTS = dict(lam_min=1 / 5000, lam_max=1 / 30, gamma=0.25, gamma_D=0.3, D0=0.06, w0=0.5, eps=0.005, cap=800,
                bw=1.0, c_esc=20.0, fail_tol=0.05, c_exp=0.05, alpha=0.01, Df0=0.02, dmode=0)

EI_FAMILY = ("ei", "ei_no_decay", "ei_fixed_lam", "ei_no_corr", "ei_no_verify", "ei_no_escalate", "ei_no_spot",
             "ei_no_reliability", "ei_feature_only", "ei_no_perception", "self", "passive")


class Context:
    """Everything a policy may know before deciding: surrogate outputs, ensemble spread, fused representation and the
    perception p-values for the OBSERVED (possibly faulty) sensor readings, plus the same quantities after a clean
    re-acquisition (revealed only if the policy explores)."""

    def __init__(self, st, ghat, u, z, zv, rv, e_sur_coef, tol, c_act, sigma, clean=None, pF=None, pC=None, fault=None):
        self.st, self.ghat, self.u, self.z = st, ghat, u, z
        T = len(ghat)
        self.clean = clean if clean is not None else (ghat, u, z)
        self.pF = pF if pF is not None else np.ones(T)
        self.pC = pC if pC is not None else np.ones(T)
        self.fault = fault if fault is not None else np.zeros(T, int)
        self.zv, self.rv = zv, rv                  # initial memory (validation set, verified at deployment, t = 0)
        self.e_sur_coef, self.tol, self.c_act, self.sigma = e_sur_coef, tol, c_act, sigma
        self.T = len(ghat)


LAST_TRACE = None


class Memory:
    """Episodic memory with a fixed initial part (deployment-time experience) and a FIFO ring of verified records."""

    def __init__(self, zv, rv, cap):
        n0, H = zv.shape; m = rv.shape[1]
        self.n0, self.cap = n0, cap
        self.Z = np.zeros((n0 + cap, H)); self.Rg = np.zeros((n0 + cap, m)); self.Rs = np.zeros((n0 + cap, m))
        self.tau = np.zeros(n0 + cap); self.ins = np.full(n0 + cap, -1.0)
        self.Z[:n0], self.Rg[:n0] = zv, rv; self.ins[:n0] = 0.0
        self.count = 0                                   # number of experience records ever inserted
        self.n_exp = 0

    def add(self, z, rg, rs, t):
        i = self.n0 + (self.count % self.cap)
        self.Z[i], self.Rg[i], self.Rs[i], self.tau[i], self.ins[i] = z, rg, rs, t, self.count + 1
        self.count += 1; self.n_exp = min(self.n_exp + 1, self.cap)

    def active(self):
        n = self.n0 + self.n_exp
        return self.Z[:n], self.Rg[:n], self.Rs[:n], self.tau[:n]

    def recent(self, w):
        if self.n_exp == 0:
            return None
        idx = self.n0 + np.argsort(-self.ins[self.n0:self.n0 + self.n_exp])[:w]
        return self.Z[idx], self.Rg[idx], self.Rs[idx]

    def reset(self):
        self.count = 0; self.n_exp = 0; self.ins[self.n0:] = -1.0


def e_sur(ctx, u):
    a, b = ctx.e_sur_coef
    return a + b * u


def run(ctx, policy, kappa, seed=0, **over):
    """Run one policy on one stream at error price kappa.  Returns per-episode final action (0 act, 1 verify,
    2 escalate; +10 if the observation was re-acquired first), absolute error and cost."""
    P = dict(DEFAULTS); P.update(over)
    st = ctx.st
    T = ctx.T
    ytrue, ysim_clean = st["y_true"], st["y_sim"]
    ysim = st.get("y_sim_obs", ysim_clean)               # simulator fed with the observed (possibly faulty) sensors
    rng = np.random.default_rng(seed)
    act = np.zeros(T, int); err = np.zeros(T); cost = np.zeros(T)
    c = np.array([ctx.c_act, 1.0, P["c_esc"]])
    s2 = 2 * (ctx.sigma * P["bw"]) ** 2

    # ---------------- fixed policies
    if policy in ("always_act", "always_verify", "always_escalate"):
        a = {"always_act": 0, "always_verify": 1, "always_escalate": 2}[policy]
        pred = [ctx.ghat, ysim, ytrue][a]
        return np.full(T, a), np.abs(pred - ytrue).mean(1), np.full(T, c[a])
    if policy == "oracle":                       # hindsight lower bound: knows every error, may re-acquire at cost
        E = np.stack([np.abs(ctx.ghat - ytrue).mean(1), np.abs(ysim - ytrue).mean(1), np.zeros(T),
                      np.abs(ctx.clean[0] - ytrue).mean(1), np.abs(ysim_clean - ytrue).mean(1)], 1)
        cc = np.r_[c, ctx.c_act + P["c_exp"], 1.0 + P["c_exp"]]
        a = np.argmin(kappa * E + cc[None], 1)
        return np.where(a == 3, 10, np.where(a == 4, 11, a)), E[np.arange(T), a], cc[a]

    # ---------------- memory-based policies
    use_mem = policy not in ("conf",)
    mem = Memory(np.asarray(ctx.zv, float), np.asarray(ctx.rv, float), int(P["cap"]))
    lam = P["lam_min"]; ew = 0.0; D = P["D0"]
    fixed_lam = P.get("fixed_lam")
    window = P.get("window", 50)
    # drift-detector baseline state (Page-Hinkley on spot-check surprise magnitudes)
    ph_m, ph_M, ph_n, ph_mean, burst = 0.0, 0.0, 0, 0.0, 0
    period = P.get("period")
    nf, nx, Df = 1.0, 2.0, P["Df0"]                    # beta counts for 'an alarm reveals a fault', expected fault error
    trace = {k: np.full(T, np.nan) for k in ("R", "F", "lam", "D", "E_act", "err_act")} if P.get("trace") else None
    for t in range(T):
        z, g, u = ctx.z[t], ctx.ghat[t], ctx.u[t]
        ys_t = ysim[t]
        extra = 0.0; explored = False
        if policy in EI_FAMILY and policy != "ei_no_perception":
            pch = ctx.pF[t] if policy == "ei_feature_only" else ctx.pC[t]
            if pch < P["alpha"] and kappa * (nf / nx) * Df > P["c_exp"]:      # value of re-acquiring the observation
                explored = True; extra = P["c_exp"]
                found = ctx.fault[t] > 0
                if found:
                    gc = ctx.clean[0][t]
                    Df = 0.7 * Df + 0.3 * float(np.abs(g - gc).mean())
                    z, g, u = ctx.clean[2][t], gc, ctx.clean[1][t]
                    ys_t = ysim_clean[t]
                nf += float(found); nx += 1.0
        es = e_sur(ctx, u)
        if use_mem and policy in EI_FAMILY:
            Zarr, Rg_a, Rs_a, tau_a = mem.active()
            dist = ((Zarr - z) ** 2).sum(1)
            k = np.exp(-dist / s2)
            lam_t = 0.0 if policy in ("ei_no_decay", "passive") else (fixed_lam if policy == "ei_fixed_lam" else lam)
            w = k * np.exp(-lam_t * (t - tau_a))
            R = float(w.max())
            sw = w.sum() + P["w0"]
            if policy == "ei_no_corr":
                dg = ds = 0.0; sr = 0.0
            else:
                dg = (w @ Rg_a) / sw
                ds = (w @ Rs_a) / sw
                sr = float(np.sqrt((w[:, None] * (Rs_a - ds) ** 2).sum(0) / sw).mean())
            drift = 0.0 if policy == "ei_no_reliability" else (1 - R) * D + sr
            E = np.array([es + drift, drift, SIGMA_MEAS])
            if trace is not None:
                trace["R"][t] = R; trace["F"][t] = float(k.max()); trace["lam"][t] = lam_t; trace["D"][t] = D
                trace["E_act"][t] = E[0]; trace["err_act"][t] = float(np.abs(g + dg - ytrue[t]).mean())
            J = kappa * E + c
            if policy == "ei_no_verify":
                J[1] = np.inf
            if policy == "ei_no_escalate":
                J[2] = np.inf
            a = int(np.argmin(J))
            eps = 0.0 if policy in ("ei_no_spot", "ei_no_escalate", "passive") else P["eps"]
            if a != 2 and rng.random() < eps and policy != "ei_no_escalate":
                a = 2
        else:                                            # conf, conf_dd, periodic: confidence gate, no reliability term
            if policy == "conf":
                dg = ds = 0.0
            else:                                        # sliding-window correction from recent escalations (no decay)
                rec = mem.recent(window)
                if rec is not None:
                    Zr, Rgr, Rsr = rec
                    k = np.exp(-((Zr - z) ** 2).sum(1) / s2)
                    sw = k.sum() + P["w0"]
                    dg = (k @ Rgr) / sw
                    ds = (k @ Rsr) / sw
                else:
                    dg = ds = 0.0
            E = np.array([es, 0.0, SIGMA_MEAS])
            if trace is not None:
                trace["E_act"][t] = E[0]; trace["err_act"][t] = float(np.abs(g + dg - ytrue[t]).mean())
            J = kappa * E + c
            J[2] = np.inf                                # never chosen by the gate itself
            a = int(np.argmin(J))
            if policy == "conf_dd":
                if burst > 0:
                    a = 2; burst -= 1
                elif rng.random() < P.get("spot", 0.03):
                    a = 2
            if policy == "periodic" and t % period == 0:
                a = 2
        # ---------------- outcome
        if a == 0:
            pred = g + dg
        elif a == 1:
            pred = ys_t + ds
        else:
            pred = ytrue[t]
        act[t] = a + (10 if explored else 0); err[t] = np.abs(pred - ytrue[t]).mean(); cost[t] = c[a] + extra
        # ---------------- learning from experience
        if a == 2 and use_mem:
            surprise_mag = float(np.abs(ytrue[t] - (g + dg)).mean())
            if P.get("sref", 0) == 1:                   # POST HOC (not frozen): attribute surprise to the world only,
                surprise_mag = float(np.abs(ytrue[t] - (ys_t + ds)).mean())   # i.e. measure it against the simulator
            if policy == "conf_dd":
                ph_n += 1; ph_mean += (surprise_mag - ph_mean) / ph_n
                ph_m += surprise_mag - ph_mean - 0.005; ph_M = min(ph_M, ph_m)
                if ph_m - ph_M > P.get("ph_h", 0.05):        # alarm: forget the past, re-learn from a burst of checks
                    mem.reset()
                    burst = 10; ph_m = ph_M = 0.0; ph_n = 0; ph_mean = 0.0
            if policy != "passive":
                mem.add(z, ytrue[t] - g, ytrue[t] - ys_t, float(t))
                s = float(surprise_mag > ctx.tol)
                ew = (1 - P["gamma"]) * ew + P["gamma"] * s
                lam = P["lam_min"] + (P["lam_max"] - P["lam_min"]) * ew
                if P.get("dmode", 0) == 1:                 # expected change size learned from every verification
                    D = max((1 - P["gamma_D"]) * D + P["gamma_D"] * surprise_mag, 0.25 * ctx.tol)
                elif s:                                    # ... or from surprises only
                    D = (1 - P["gamma_D"]) * D + P["gamma_D"] * surprise_mag
        elif policy == "self" and a != 2:                # self-reinforcement: own prediction stored as if verified
            mem.add(z, pred - g, pred - ys_t, float(t))
    global LAST_TRACE
    LAST_TRACE = trace
    return act, err, cost


def summarize(act, err, cost, kappa, st, fail_tol=0.05):
    unf = st["unf"].astype(bool)
    keys = [k for k in st if k.startswith("h_")]
    from .data import NOMINAL_V2
    nominal = {k: v for d in NOMINAL_V2.values() for k, v in d.items()}      # all hidden parameters of all systems
    changed = np.zeros(len(err), bool)
    for key in keys:                                                        # every hidden parameter present in the stream
        k = key[2:]
        if k == "xd" or k not in nominal:
            continue
        changed |= np.abs(st[key] - nominal[k]) > 1e-9
    exp_ = act >= 10
    act = act % 10
    out = {"err": float(err.mean()), "cost": float(cost.mean()), "J": float((cost + kappa * err).mean()),
           "fail": float((err > fail_tol).mean()), "p_act": float((act == 0).mean()), "p_ver": float((act == 1).mean()),
           "p_esc": float((act == 2).mean()), "p_exp": float(exp_.mean())}
    if "fault" in st:
        f = st["fault"] > 0
        if f.any():
            out["fault"] = {"n": int(f.sum()), "err": float(err[f].mean()), "p_exp": float(exp_[f].mean()),
                            "p_exp_clean": float(exp_[~f].mean())}
    for name, m in (("FS", ~unf & ~changed), ("FC", ~unf & changed), ("US", unf & ~changed), ("UC", unf & changed)):
        if m.any():
            out["q_" + name] = {"n": int(m.sum()), "err": float(err[m].mean()), "fail": float((err[m] > fail_tol).mean()),
                                "p_act": float((act[m] == 0).mean()), "p_esc": float((act[m] == 2).mean()),
                                "err_act": float(err[m & (act == 0)].mean()) if (m & (act == 0)).any() else None}
    cps = st["cps"]
    if len(cps):
        dl, pe = [], []
        for cp in cps:
            nxt = np.where(act[cp:] == 2)[0]
            dl.append(int(nxt[0]) if len(nxt) else len(act) - cp)
            pe.append(float(err[cp:cp + 100].mean()))
        out["detect_delay_median"] = float(np.median(dl)); out["post_change_err"] = float(np.mean(pe))
    return out
