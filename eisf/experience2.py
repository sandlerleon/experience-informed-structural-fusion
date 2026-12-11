# -*- coding: utf-8 -*-
"""EI-SFP v2: source-attributed surprise, hazard-integrated reliability, split memories, retention policies and the
stronger baselines of the second (prospective) phase.  The v1 controller (experience.py) is unchanged.

What v2 changes (see PREREGISTRATION_v2.md):
  1. Two episodic memories.  The INTERNAL memory stores surrogate-versus-simulator residuals r_int = y_sim - g (available
     after every simulator run, verify or attributed check); it describes the machine's own competence and does not age.
     The PHYSICS memory stores simulator-versus-world residuals r_phys = y_obs - y_sim (available only after a measurement,
     which in v2 is always accompanied by a simulator run: an 'attributed check', cost c_esc + 1); it describes the world
     and ages with the estimated hazard of change.
  2. Source-attributed surprise.  After an attributed check:
        E_surrogate = |g + d_int - y_sim|                  machine limitation  -> internal memory (improves the surrogate)
        E_physics   = |y_obs - (y_sim + d_phys)|            possible change of the world (compared with a calibrated
                                                            tolerance tol0 + 2 s_phys that allows for noise and ordinary
                                                            residual dispersion)
        E_sensor    = context-channel p-value              an inconsistent observation is not counted as a world change
     Only physics surprises with a consistent observation drive the hazard and the expected change size.
  3. Hazard-integrated reliability.  Under a Poisson model of changes with hazard lambda(s), the probability that no change
     has occurred since a memory was verified at tau_j is exp(-int_tau^t lambda ds).  Reliability is the proxy
        R_t = max_j k(z_t, z_j) exp(-(Lambda_t - Lambda_{tau_j})),   Lambda_t = sum_{s<t} lambda_hat_s,
     and lambda_hat is a statistical hazard estimate: events over exposure with a Gamma prior and exponential forgetting,
        lambda_hat = (a + sum rho^(n-i) s_i) / (b + sum rho^(n-i) Delta_i),
     where s_i is a physics surprise at check i and Delta_i the age of the most reliable supporting memory.  R is a proxy,
     not a probability of correctness; its relation to the realized error is checked empirically.
  4. Dispersion floor.  The memory dispersion is shrunk toward a prior variance (measurement noise) instead of to zero.
"""
import numpy as np

SIGMA_MEAS = 0.003
_r = np.random.default_rng(0)
TOL0 = 1.5 * float(np.quantile(np.abs(_r.normal(0, SIGMA_MEAS, (200_000, 8))).mean(1), 0.95))   # noise-only residual

# hz_a, hz_b, tol_k, eps and q_jump were chosen on the development streams (experiments/v2_tune_dev.py); frozen at freeze-2.
DEFAULTS2 = dict(lam_min=1 / 5000, lam_max=1 / 30, D0=0.06, w0=0.5, eps=0.02, cap=800, cap_int=800, bw=1.0, c_esc=20.0,
                 c_sim=1.0, c_exp=0.05, alpha=0.01, Df0=0.02, gamma_D=0.3, hz_a=0.05, hz_b=250.0, hz_rho=0.97,
                 tol_k=1.0, floor=1, attr=1, hazard="stat", fixed_lam=1 / 400, channel="C", ret="fifo",
                 gamma=0.25, window=50, spot=0.03, period=50, burst=10, knn=10, tau_rec=400.0, gp_n=50, gp_lt=400.0,
                 bocpd_h=1 / 200, adwin_delta=0.05, q_jump=0.8, gp_sf=None)

V2_POLICIES = ("ei2", "conf_paid", "knn_recency", "gp_local", "bocpd", "adwin", "periodic2", "monitor")
# v3 (industrial phase): measurement noise and noise-only tolerance may be set per context (sig_meas, tol0 in **over);
# the defaults reproduce v2 exactly.  'monitor' = an industrial process monitor (PCA T2/SPE, isolation forest) whose
# debounced alarms trigger bursts of checks, with a sliding window of recent verified residuals (no ageing model).


class Store:
    """Fixed deployment part (n0 rows) + a capped experience part with a retention strategy."""

    def __init__(self, Z0, R0, cap, ret="fifo", rng=None):
        n0, H = Z0.shape; m = R0.shape[1]
        self.n0, self.cap, self.ret = n0, int(cap), ret
        N = n0 + self.cap
        self.Z = np.zeros((N, H)); self.R = np.zeros((N, m)); self.tau = np.zeros(N); self.Lam = np.zeros(N)
        self.ins = np.full(N, -1.0); self.nov = np.zeros(N); self.use = np.zeros(N); self.val = np.ones(N)
        self.Z[:n0], self.R[:n0] = Z0, R0; self.ins[:n0] = 0.0
        self.n_exp = 0; self.count = 0
        self.rng = rng if rng is not None else np.random.default_rng(0)

    def n(self):
        return self.n0 + self.n_exp

    def _evict_index(self):
        lo, hi = self.n0, self.n0 + self.n_exp
        if self.ret == "fifo":
            return lo + int(np.argmin(self.ins[lo:hi]))
        if self.ret == "random":
            return lo + int(self.rng.integers(self.n_exp))
        if self.ret == "diversity":                          # drop the most redundant record (closest to another)
            Z = self.Z[lo:hi]
            sq = (Z * Z).sum(1)
            d = sq[:, None] + sq[None] - 2 * Z @ Z.T; np.fill_diagonal(d, np.inf)
            nn = d.min(1)
            return lo + int(np.argmin(nn + 1e-12 * self.ins[lo:hi]))
        if self.ret == "utility":                            # Q = (novelty + usefulness + verification quality) / 3
            u = self.use[lo:hi]; u = u / (u.max() + 1e-12)
            Q = (self.nov[lo:hi] + u + self.val[lo:hi]) / 3
            return lo + int(np.argmin(Q + 1e-9 * self.ins[lo:hi]))
        raise ValueError(self.ret)

    def add(self, z, r, t, Lam, nov=0.0, val=1.0):
        if self.n_exp < self.cap:
            i = self.n0 + self.n_exp; self.n_exp += 1
        else:
            i = self._evict_index()
        self.count += 1
        self.Z[i], self.R[i], self.tau[i], self.Lam[i], self.ins[i] = z, r, t, Lam, self.count
        self.nov[i], self.use[i], self.val[i] = nov, 0.0, val

    def clear_experience(self, keep_after=None):
        if keep_after is None:
            self.n_exp = 0; return
        lo, hi = self.n0, self.n0 + self.n_exp
        keep = np.where(self.tau[lo:hi] >= keep_after)[0] + lo
        k = len(keep)
        for arr in (self.Z, self.R, self.tau, self.Lam, self.ins, self.nov, self.use, self.val):
            arr[lo:lo + k] = arr[keep]
        self.n_exp = k


class BOCPD:
    """Bayesian online change-point detection (Adams & MacKay 2007) on log physics-residual magnitudes; Gaussian
    observations with unknown mean (Normal prior) and known variance, constant hazard; run length truncated at 300."""

    def __init__(self, h, mu0=np.log(0.003), k0=1.0, var=0.5 ** 2, rmax=300):
        self.h, self.mu0, self.k0, self.var, self.rmax = h, mu0, k0, var, rmax
        self.reset()

    def reset(self):
        self.p = np.array([1.0]); self.mu = np.array([self.mu0]); self.k = np.array([self.k0]); self.n = 0

    def update(self, x):
        pv = self.var * (1 + 1 / self.k)
        pred = np.exp(-(x - self.mu) ** 2 / (2 * pv)) / np.sqrt(2 * np.pi * pv)
        grow = self.p * pred * (1 - self.h)
        cp = (self.p * pred * self.h).sum()
        p = np.r_[cp, grow]; p = p / p.sum()
        mu = np.r_[self.mu0, (self.k * self.mu + x) / (self.k + 1)]; k = np.r_[self.k0, self.k + 1]
        self.p, self.mu, self.k = p[:self.rmax], mu[:self.rmax], k[:self.rmax]
        self.n += 1
        r = int(np.argmax(self.p))                          # MAP run length
        return r if (r + 5 < self.n and r <= 10) else None  # alarm: the MAP run started well after the last reset


class ADWIN:
    """ADWIN-style adaptive window (Bifet & Gavalda 2007) on physics-residual magnitudes: cut the window where the means
    of the two parts differ by more than the variance-based ADWIN bound eps = sqrt(2 s^2 ln(2/d)/m) + 2 ln(2/d)/(3m),
    d = delta / n, m = harmonic mean of the part sizes."""

    def __init__(self, delta):
        self.delta = delta; self.x = []; self.t = []

    def update(self, x, t):
        self.x.append(x); self.t.append(t)
        w = np.array(self.x); n = len(w)
        if n < 10:
            return None
        var = float(w.var()) + 1e-12
        cs = np.cumsum(w)
        ld = np.log(2 * n / self.delta)
        for cut in range(5, n - 4):
            n0, n1 = cut, n - cut
            m0, m1 = cs[cut - 1] / n0, (cs[-1] - cs[cut - 1]) / n1
            mh = 1 / (1 / n0 + 1 / n1)
            eps = np.sqrt(2 * var * ld / mh) + 2 * ld / (3 * mh)
            if abs(m0 - m1) > eps:
                t_cut = self.t[cut]
                self.x, self.t = self.x[cut:], self.t[cut:]
                return t_cut
        return None


class Controller:
    """One EI-SFP v2 machine (or a v2 baseline).  State is explicit so that it can be copied, frozen and intervened on."""

    def __init__(self, ctx, policy="ei2", seed=0, **over):
        P = dict(DEFAULTS2); P.update(over)
        self.P, self.policy, self.ctx = P, policy, ctx
        self.sig = float(P.get("sig_meas") or SIGMA_MEAS)
        self.tol0 = float(P.get("tol0") or TOL0)
        self.run_al, self.last_alarm_check = 0, -10 ** 9
        self.pending = []           # learn_delay > 0: measurement results waiting until they would be available
        self.rng = np.random.default_rng(seed)
        zv = np.asarray(ctx.zv, float); rv = np.asarray(ctx.rv, float)
        self.mem_int = Store(zv, rv, P["cap_int"], "fifo")                      # deployment: validation residuals vs simulator
        self.mem_phys = Store(zv, np.zeros_like(rv), P["cap"], P["ret"], np.random.default_rng(seed + 7))   # nominal world at t=0
        self.s2 = 2 * (ctx.sigma * P["bw"]) ** 2
        self.lam = P["hz_a"] / P["hz_b"]; self.Lam = 0.0
        self.hz_ev, self.hz_ex = 0.0, 0.0                                        # discounted events / exposure
        self.ew = 0.0                                                            # EWMA of surprises (hazard='rate')
        self.D = P["D0"]; self.nf, self.nx, self.Df = 1.0, 2.0, P["Df0"]
        self.t = 0; self.burst = 0
        self.bocpd = BOCPD(P["bocpd_h"], mu0=np.log(self.sig)) if policy == "bocpd" else None
        self.alarmed = False; self.bocpd_t = []
        self.adwin = ADWIN(P["adwin_delta"]) if policy == "adwin" else None
        self.frozen = False
        self.Lam_hist = [0.0]
        self.c = np.array([P["c_act"] if P.get("c_act") else ctx.c_act, 1.0, P["c_esc"] + P["c_sim"]])            # an attributed check also runs the simulator
        self.last = {}

    # ------------------------------------------------------------------ helpers
    def _kernel(self, store, z):
        Z = store.Z[:store.n()]
        return np.exp(-((Z - z) ** 2).sum(1) / self.s2)

    def _shrink(self, w, R, prior_var):
        sw = w.sum() + self.P["w0"]
        d = (w @ R) / sw
        if self.P["floor"]:
            var = ((w[:, None] * (R - d) ** 2).sum(0) + self.P["w0"] * prior_var) / sw
        else:
            var = (w[:, None] * (R - d) ** 2).sum(0) / sw
        return d, float(np.sqrt(var).mean())

    def _perceive(self, t, z, g, u, ys):
        """Shared perception step: re-acquire the observation when the structural channel flags it and re-acquisition is
        worth its price.  Returns possibly cleaned (z, g, u, ys), extra cost, explored flag, channel p-value."""
        ctx, P = self.ctx, self.P
        pch = ctx.pch[P["channel"]][t]
        explored, extra = False, 0.0
        if P.get("noperc", 0) == 0 and pch < P["alpha"] and self.kappa * (self.nf / self.nx) * self.Df > P["c_exp"]:
            explored, extra = True, P["c_exp"]
            found = ctx.fault[t] > 0
            if found:
                gc = ctx.clean[0][t]
                if not self.frozen:
                    self.Df = 0.7 * self.Df + 0.3 * float(np.abs(g - gc).mean())
                z, g, u, ys = ctx.clean[2][t], gc, ctx.clean[1][t], ctx.st["y_sim"][t]
                pch = 1.0
            if not self.frozen:
                self.nf += float(found); self.nx += 1.0
        return z, g, u, ys, extra, explored, pch

    def assess(self, z, u):
        """Expected errors of the three actions and the corrections, for the current state (no side effects except
        usage bookkeeping)."""
        P, ctx = self.P, self.ctx
        es = ctx.e_sur_coef[0] + ctx.e_sur_coef[1] * u
        # internal memory: surrogate competence (no ageing)
        ki = self._kernel(self.mem_int, z)
        Ri = self.mem_int.R[:self.mem_int.n()]
        swi = ki.sum() + P["w0"]
        d_int = (ki @ Ri) / swi
        e_int = float((P["w0"] * es + (ki * np.abs(Ri - d_int).mean(1)).sum()) / swi)
        # physics memory: the world (ages with the hazard)
        st = self.mem_phys; n = st.n()
        kp = self._kernel(st, z)
        Rp = st.R[:n]
        pol = self.policy
        if pol == "gp_local":
            d_phys, s_phys, R = self._gp(z, kp)
            delta = s_phys
        else:
            if pol == "knn_recency":
                idx = np.argpartition(-kp, min(P["knn"], n - 1))[:P["knn"]]
                w = np.zeros(n); w[idx] = kp[idx] * np.exp(-(self.t - st.tau[idx]) / P["tau_rec"])
            elif pol in ("ei2",):
                surv = np.exp(-(self.Lam - st.Lam[:n])) if P["hazard"] != "none" else np.ones(n)
                w = kp * surv
            else:                                         # change detectors / gates: no ageing (their memory is reset)
                w = kp.copy()
                if pol in ("conf_paid", "periodic2", "monitor") or self.alarmed:
                    w[:st.n0] = 0.0                       # windowed / post-alarm: deployment records are part of the past
            d_phys, s_phys = self._shrink(w, Rp, self.sig ** 2)
            R = float(w.max()) if pol == "ei2" else 1.0
            self._w = w
            delta = (1 - R) * self.D + s_phys if pol == "ei2" and not P.get("noreli", 0) else s_phys
        E = np.array([e_int + delta, delta, self.sig])
        return E, d_int, d_phys, s_phys, R, float(kp.max()), es

    def _gp(self, z, kp):
        """Local spatio-temporal GP on physics residuals: k = sf^2 k_z(z, z') exp(-|t - t'| / lt) + sn^2."""
        P, st = self.P, self.mem_phys
        n = st.n(); m = min(P["gp_n"], n)
        idx = np.argpartition(-kp, m - 1)[:m]
        Z, T, Y = st.Z[idx], st.tau[idx], st.R[idx]
        sf2, sn2 = (P["gp_sf"] or P["D0"]) ** 2, self.sig ** 2
        Kz = np.exp(-((Z[:, None] - Z[None]) ** 2).sum(-1) / self.s2)
        K = sf2 * Kz * np.exp(-np.abs(T[:, None] - T[None]) / P["gp_lt"]) + sn2 * np.eye(m)
        ks = sf2 * kp[idx] * np.exp(-np.abs(self.t - T) / P["gp_lt"])
        L = np.linalg.cholesky(K + 1e-10 * np.eye(m))
        a = np.linalg.solve(L, ks)
        mean = a @ np.linalg.solve(L, Y)
        var = max(sf2 - a @ a, 0.0) + sn2
        return mean, float(np.sqrt(var) * np.sqrt(2 / np.pi)), 1.0

    # ------------------------------------------------------------------ one decision episode
    def step(self, t, kappa, learn=True):
        ctx, P, pol = self.ctx, self.P, self.policy
        self.t, self.kappa = t, kappa
        if self.pending and learn and not self.frozen:   # delayed measurement results that have become available by now
            due = [x for x in self.pending if x[0] <= t]
            self.pending = [x for x in self.pending if x[0] > t]
            for _, args in due:
                t0 = args[0]
                self._learn(*args, skip_int=True, lam_stamp=self.Lam_hist[min(int(t0), len(self.Lam_hist) - 1)])
        z, g, u, ys = ctx.z[t], ctx.ghat[t], ctx.u[t], ctx.st["y_sim_obs"][t]
        z, g, u, ys, extra, explored, pch = self._perceive(t, z, g, u, ys)
        E, d_int, d_phys, s_phys, R, F, es = self.assess(z, u)
        J = kappa * E + self.c
        # conf_paid: confidence gate (ensemble spread + dispersion of the most recent paid labels, no reliability term)
        # that may buy ground truth, with the same spot-check rate as ei2
        if pol in ("bocpd", "adwin", "periodic2", "monitor"):     # gate between act and verify; checks come from the detector
            J[2] = np.inf
        a = int(np.argmin(J))
        if pol == "ei2" or pol in ("knn_recency", "gp_local", "conf_paid"):
            if a != 2 and self.rng.random() < P["eps"] and P.get("nospot", 0) == 0:
                a = 2
        elif pol in ("bocpd", "adwin"):
            if self.burst > 0:
                a = 2; self.burst -= 1
            elif self.rng.random() < P["spot"]:
                a = 2
        elif pol == "periodic2" and t % int(P["period"]) == 0:
            a = 2
        elif pol == "monitor":                          # debounced process-monitor alarm -> burst of checks
            self.run_al = self.run_al + 1 if ctx.alarm[P.get("alarm_key", "pca")][t] else 0
            if self.burst > 0:
                a = 2; self.burst -= 1
            elif self.run_al >= P.get("debounce", 3) and t - self.last_alarm_check >= P.get("hold", 50):
                a = 2; self.burst = P["burst"] - 1; self.last_alarm_check = t; self.alarmed = True
            elif self.rng.random() < P["spot"]:
                a = 2
        ytrue = ctx.st["y_true"][t]
        if a == 0:
            pred = g + d_int + d_phys
        elif a == 1:
            pred = ys + d_phys
        else:
            pred = ytrue
        self.last = {"R": R, "F": F, "E_act": E[0], "err_act": float(np.abs(g + d_int + d_phys - ytrue).mean()),
                     "lam": self.lam, "D": self.D, "a": a}
        if learn and not self.frozen:
            dl = int(P.get("learn_delay", 0))
            if dl > 0 and a == 2:                         # the higher-fidelity model's answer is available now, the measurement later
                self._learn(t, 1, z, g, ys, ytrue, d_int, d_phys, s_phys, F, pch, explored)
                self.pending.append((t + dl, (t, a, z, g, ys, ytrue, d_int, d_phys, s_phys, F, pch, explored)))
            else:
                self._learn(t, a, z, g, ys, ytrue, d_int, d_phys, s_phys, F, pch, explored)
            self.Lam += self.lam
            self.Lam_hist.append(self.Lam)
        return a + (10 if explored else 0), float(np.abs(pred - ytrue).mean()), float(self.c[a] + extra)

    def _learn(self, t, a, z, g, ys, yobs, d_int, d_phys, s_phys, F, pch, explored, skip_int=False, lam_stamp=None):
        P, pol = self.P, self.policy
        lam0 = self.Lam
        if pol == "ei2" and P["ret"] == "utility" and hasattr(self, "_w"):
            n = self.mem_phys.n(); w = self._w
            self.mem_phys.use[:n] += w / (w.sum() + 1e-12)
        if a >= 1 and not skip_int:                       # simulator was run: internal record
            self.mem_int.add(z, ys - g, float(t), self.Lam)
        if a != 2:
            return
        consistent = (pch >= P["alpha"]) or explored
        if P["attr"]:
            e_phys = float(np.abs(yobs - (ys + d_phys)).mean())
            surprise = (e_phys > self.tol0 + P["tol_k"] * s_phys) and consistent
        else:                                             # v1-style: surprise against the surrogate answer
            e_phys = float(np.abs(yobs - (g + d_int + d_phys)).mean())
            surprise = e_phys > self.ctx.tol
        # hazard estimate (events / exposure of the most reliable supporting memory)
        st = self.mem_phys; n = st.n()
        if pol == "ei2":
            w = getattr(self, "_w", None)
            j = int(np.argmax(w)) if w is not None and len(w) == n else n - 1
            delta_age = max(float(t - st.tau[j]), 1.0)
            if P["hazard"] == "stat":
                self.hz_ev = P["hz_rho"] * self.hz_ev + float(surprise)
                self.hz_ex = P["hz_rho"] * self.hz_ex + delta_age
                self.lam = float(np.clip((P["hz_a"] + self.hz_ev) / (P["hz_b"] + self.hz_ex), P["lam_min"], P["lam_max"]))
            elif P["hazard"] == "rate":
                self.ew = (1 - P["gamma"]) * self.ew + P["gamma"] * float(surprise)
                self.lam = P["lam_min"] + (P["lam_max"] - P["lam_min"]) * self.ew
            elif P["hazard"] == "fixed":
                self.lam = P["fixed_lam"]
            else:
                self.lam = 0.0
            if surprise:
                self.D = (1 - P["gamma_D"]) * self.D + P["gamma_D"] * e_phys
                # evidence jump: a consistent physics surprise is direct evidence that a change occurred after every
                # earlier verification; the cumulative hazard receives an atom -log(1 - q) at the time of the evidence
                if P["hazard"] != "none" and P["q_jump"] > 0:
                    self.Lam += -np.log(1 - P["q_jump"])
        # change detectors
        mag = np.log(max(float(np.abs(yobs - ys).mean()), 1e-6))
        if pol == "bocpd":
            self.bocpd_t.append(float(t))
            r = self.bocpd.update(mag)
            if r is not None:                             # keep only the records of the new segment
                t_cut = self.bocpd_t[-(r + 1)] if r + 1 <= len(self.bocpd_t) else float(t)
                self.mem_phys.clear_experience(keep_after=t_cut); self.alarmed = True; self.burst = P["burst"]
                x_keep = []
                self.bocpd.reset(); self.bocpd_t = []
        if pol == "adwin":
            tc = self.adwin.update(mag, float(t))
            if tc is not None:
                self.mem_phys.clear_experience(keep_after=tc); self.alarmed = True; self.burst = P["burst"]
        nov = 1.0 - F
        # immediate results are stamped with the current cumulative hazard (after this check's own evidence atom, as in v2);
        # delayed results with the hazard at their sampling time plus their own atom, so their age counts from sampling
        lam_rec = self.Lam if lam_stamp is None else lam_stamp + (self.Lam - lam0)
        self.mem_phys.add(z, yobs - ys, float(t), lam_rec, nov=nov, val=1.0 if consistent else 0.5)
        if pol in ("periodic2", "conf_paid", "monitor"):
            # sliding window of recent records (no ageing model)
            if self.mem_phys.n_exp > P["window"]:
                self.mem_phys.clear_experience(keep_after=float(np.sort(self.mem_phys.tau[self.mem_phys.n0:self.mem_phys.n()])[-P["window"]]))

    # ------------------------------------------------------------------ interventions (memory-causality experiment)
    def snapshot(self):
        import copy
        return copy.deepcopy({k: v for k, v in self.__dict__.items() if k not in ("ctx", "rng")})

    def load(self, snap):
        import copy
        for k, v in copy.deepcopy(snap).items():
            setattr(self, k, v)


def run2(ctx, policy, kappa, seed=0, **over):
    c = Controller(ctx, policy, seed, **over)
    T = ctx.T
    act = np.zeros(T, int); err = np.zeros(T); cost = np.zeros(T)
    tr = over.get("trace", 0)
    trace = {k: np.zeros(T) for k in ("R", "F", "E_act", "err_act", "lam", "D")} if tr else None
    for t in range(T):
        act[t], err[t], cost[t] = c.step(t, kappa)
        if tr:
            for k in trace:
                trace[k][t] = c.last[k]
    if tr:
        return act, err, cost, trace
    return act, err, cost
