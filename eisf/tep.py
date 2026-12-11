# -*- coding: utf-8 -*-
"""Third phase (industrial benchmark): the Tennessee Eastman process (TEP), Braatz data set (Chiang, Russell & Braatz 2000).

Task: an industrial soft sensor.  At every 3-minute sample the plant needs two compositions measured by on-line analyzers:
component E in the product (XMEAS 38) and component C in the purge (XMEAS 31).  The target of decision t is the analyzer
result that refers to time t: XMEAS38 at row t + 10 and XMEAS31 at row t + 5 (lags chosen on the normal training run, where
these two were the analyzer variables best predicted by the fast variables; G and H in the product were not predictable
in normal operation).  Three sources:
  surrogate  ("act")      fast learned soft sensor: an ensemble of 5 structural-fusion networks on the 33 fast variables
                           (XMEAS 1-22 and XMV 1-11) at time t, trained on normal operation only;
  verifier   ("verify")   a higher-fidelity nominal model, trained on normal operation only: ridge regression on the fast
                           variables at t, t-1, ..., t-5 (a dynamic soft sensor; the stand-in for a first-principles model,
                           which this data set does not provide).  Like a simulator with nominal physics it does not know
                           about a fault;
  measurement ("escalate") the analyzer / laboratory result y_t (ground truth up to analyzer noise).
Process faults IDV(1)-IDV(21) are the hidden changes.  Sensor faults (swap / stuck / offset of one fast variable, 6% of the
decisions, perception.inject) corrupt the observed inputs of both models; re-acquiring the observation returns the clean
values.  Inputs and targets are standardized with the statistics of the normal training run (d00.dat).

Data (not redistributed with the repository; see data/tep/README.md): d00.dat (normal, 500 samples, stored transposed),
dXX.dat (training runs with fault XX, 480 samples, faulty throughout), dXX_te.dat (test runs, 960 samples, fault from
sample 160).  Development streams (before freeze-3): the last 100 normal training samples followed by a training fault run
(fault from step 100).  Confirmatory streams (after freeze-3): the 22 test runs.
"""
import os

import numpy as np

from . import data as D
from . import models as Mo
from . import perception as Pc
from .experience import Context

TEP_DIR = os.environ.get("TEP_DIR", os.path.join(D.ROOT, "data", "tep"))
FAST = list(range(0, 22)) + list(range(41, 52))          # XMEAS 1-22, XMV 1-11
TARGET = [37, 30]                                        # XMEAS 38 (component E in the product), XMEAS 31 (C in the purge)
LAGS = [10, 5]                                           # analyzer result for the sample drawn at t (0.5 h and 0.25 h later)
LAG = max(LAGS)
NLAG = 5                                                 # verifier: fast variables at t, ..., t-5
N_TRAIN = 400                                            # d00.dat rows 0-399 train, 400-499 validation/deployment
ONSET_TEST = 160
FAULTS = list(range(1, 22))
CACHE = os.path.join(D.ROOT, "results", "tep_cache")


def load(name):
    a = np.loadtxt(os.path.join(TEP_DIR, name))
    return a.T if a.shape[0] == 52 else a


def _frames(A):
    """Inputs X_t (fast variables), lagged inputs and targets y_t for t = NLAG .. len-LAG-1."""
    T = len(A)
    t = np.arange(NLAG, T - LAG)
    X = A[t][:, FAST]
    XL = np.concatenate([A[t - k][:, FAST] for k in range(NLAG + 1)], 1)
    Y = np.c_[[A[t + l, k] for k, l in zip(TARGET, LAGS)]].T
    return X, XL, Y, t


class Plant:
    """Normal-operation statistics, models and perception, fitted on d00.dat only (no fault data)."""

    def __init__(self, M=5, H=32, epochs=300):
        A = load("d00.dat")
        X, XL, Y, t = _frames(A)
        tr, va = t < N_TRAIN, t >= N_TRAIN
        self.mx, self.sx = X[tr].mean(0), X[tr].std(0) + 1e-9
        self.mxl, self.sxl = XL[tr].mean(0), XL[tr].std(0) + 1e-9
        self.my, self.sy = Y[tr].mean(0), Y[tr].std(0) + 1e-9
        S, SL, Yn = self.sx_(X), self.sxl_(XL), self.sy_(Y)
        G = np.zeros((len(S), 1))
        os.makedirs(CACHE, exist_ok=True)
        self.members = []
        for m in range(M):
            f = os.path.join(CACHE, "sfp_m%d.npz" % m)
            net = Mo.SFP(S.shape[1], 1, 2, H=H, seed=200 + m)
            if os.path.exists(f):
                z = np.load(f)
                for i, p in enumerate(net.params):
                    p.data = z["p%d" % i]
                net.ym, net.ys = z["ym"], z["ys"]
            else:
                net.fit(S[tr], np.ones_like(S[tr]), G[tr], Yn[tr], S[va], np.ones_like(S[va]), G[va], Yn[va], epochs=epochs, seed=200 + m)
                np.savez(f, ym=net.ym, ys=net.ys, **{"p%d" % i: p.data for i, p in enumerate(net.params)})
            self.members.append(net)
        A_ = np.c_[SL[tr], np.ones(tr.sum())]
        best = None
        for lam_v in (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0):           # ridge penalty chosen on the validation run
            W = np.linalg.solve(A_.T @ A_ + lam_v * np.eye(A_.shape[1]), A_.T @ Yn[tr])
            mae = float(np.abs(np.c_[SL[va], np.ones(va.sum())] @ W - Yn[va]).mean())
            if best is None or mae < best[0]:
                best = (mae, lam_v, W)
        self.lam_v, self.Wv = best[1], best[2]
        # perception channels (feature rarity, contextual consistency, composition) on the fast variables
        # (p-values are calibrated on the whole normal run: the 95-sample validation part alone cannot give p < 0.01)
        self.ch = Pc.Channels2(S[tr], G[tr], S, G)
        # industrial process monitors on the fast variables: PCA (Hotelling T2 and SPE, 99% limits from the validation run)
        Z = S[tr]
        U, sv, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
        k = int(np.searchsorted(np.cumsum(sv ** 2) / (sv ** 2).sum(), 0.90) + 1)
        self.pc_mean, self.P_, self.lam_pc = Z.mean(0), Vt[:k], (sv[:k] ** 2) / (len(Z) - 1)
        t2v, spev = self.pca_stats(S[va])
        self.t2_lim, self.spe_lim = float(np.quantile(t2v, 0.99)), float(np.quantile(spev, 0.99))
        from sklearn.ensemble import IsolationForest
        self.iforest = IsolationForest(n_estimators=200, random_state=0).fit(Z)
        self.if_lim = float(np.quantile(-self.iforest.score_samples(S[va]), 0.99))
        # deployment calibration (validation run): surrogate error model, kernel width, initial memories
        g, u, z = self.predict(S[va])
        yv = self.verify(SL[va])
        e = np.abs(g - Yn[va]).mean(1)
        coef = np.maximum(np.linalg.lstsq(np.c_[np.ones_like(u), u], e, rcond=None)[0], 0)
        dd = np.sqrt(((z[:, None] - z[None]) ** 2).sum(-1))
        self.cal = {"coef": coef, "tol": 1.5 * float(np.quantile(e, 0.95)), "sigma": float(np.median(dd[np.triu_indices(len(z), 1)])),
                    "zv": z, "rv": yv - g}
        # analyzer noise (standardized units): from successive differences of the distinct analyzer updates of the normal run
        upd = Yn[np.r_[True, np.any(np.diff(Yn, axis=0) != 0, 1)]]
        self.sig_meas = float(np.median(np.abs(np.diff(upd, axis=0))) / np.sqrt(2) / 0.6745)       # robust s.d.
        r = np.random.default_rng(0)
        self.tol0 = 1.5 * float(np.quantile(np.abs(r.normal(0, self.sig_meas, (200_000, 2))).mean(1), 0.95))
        self.c_act = 0.01                                    # fast soft sensor, relative to one run of the nominal model
        # v2 settings frozen at freeze-2 are used unchanged; the three absolute (unit-bearing) ones are rescaled by the
        # ratio of measurement noise (TEP / v2 benchmarks), and the noise-only tolerance is recomputed for two outputs
        k = self.sig_meas / 0.003
        self.over = {"sig_meas": self.sig_meas, "tol0": self.tol0, "D0": 0.06 * k, "Df0": 0.02 * k}
        self.val_mae = {"surrogate": float(e.mean()), "verifier": float(np.abs(yv - Yn[va]).mean())}

    # scaling helpers
    def sx_(self, X):
        return (X - self.mx) / self.sx

    def sxl_(self, XL):
        return (XL - self.mxl) / self.sxl

    def sy_(self, Y):
        return (Y - self.my) / self.sy

    def predict(self, S):
        G = np.zeros((len(S), 1)); M = np.ones_like(S)
        P = np.stack([m.predict(S, M, G) for m in self.members])
        return P.mean(0), P.std(0).mean(1), self.members[0].embed(S, M, G)

    def verify(self, SL):
        return np.c_[SL, np.ones(len(SL))] @ self.Wv

    def pca_stats(self, S):
        Z = S - self.pc_mean
        T = Z @ self.P_.T
        t2 = (T ** 2 / self.lam_pc).sum(1)
        spe = ((Z - T @ self.P_) ** 2).sum(1)
        return t2, spe

    def alarms(self, S):
        t2, spe = self.pca_stats(S)
        return {"pca": (t2 > self.t2_lim) | (spe > self.spe_lim), "iforest": -self.iforest.score_samples(S) > self.if_lim}


def stream_array(kind, fault):
    """Raw stream (rows x 52) and fault onset (row index in the decision stream)."""
    if kind == "test":
        A = load("d%02d_te.dat" % fault)
        return A, (ONSET_TEST - NLAG if fault > 0 else None)
    if kind == "dev":
        A0 = load("d00.dat")[N_TRAIN - NLAG:]                     # validation part of the normal run (with lag history)
        A1 = load("d%02d.dat" % fault)
        return np.r_[A0, A1], len(A0) - NLAG
    raise ValueError(kind)


def context(plant, kind, fault, fault_seed, p_fault=Pc.P_FAULT):
    """EI-SFP decision context of one TEP stream; sensor faults are injected into the fast variables at time t (and the
    same corrupted row enters the verifier's lagged input at lag 0)."""
    A, onset = stream_array(kind, fault)
    X, XL, Y, t = _frames(A)
    S, SL, Yn = plant.sx_(X), plant.sxl_(XL), plant.sy_(Y)
    gc, uc, zc = plant.predict(S)
    ysc = plant.verify(SL)
    if p_fault > 0:
        So, fl = Pc.inject(S, np.random.default_rng(fault_seed), p_fault, None)
        g, u, z = plant.predict(So)
        SLo = SL.copy(); SLo[:, :S.shape[1]] = So * plant.sx / plant.sxl[:S.shape[1]] + (plant.mx - plant.mxl[:S.shape[1]]) / plant.sxl[:S.shape[1]]
        yso = plant.verify(SLo)
    else:
        So, fl, (g, u, z), yso = S, np.zeros(len(S), int), (gc, uc, zc), ysc
    T = len(S)
    changed = np.zeros(T, bool)
    if onset is not None:
        changed[onset:] = True
    st = {"y_true": Yn, "y_sim": ysc, "y_sim_obs": yso, "fault": fl, "unf": np.zeros(T, bool), "changed": changed,
          "process_fault": int(fault), "onset": onset}
    G = np.zeros((T, 1))
    ctx = Context(st, g, u, z, plant.cal["zv"], plant.cal["rv"], plant.cal["coef"], plant.cal["tol"], plant.c_act, plant.cal["sigma"],
                  clean=(gc, uc, zc), fault=fl)
    ctx.pch = plant.ch.pvalues_all(So, G)
    ctx.alarm = plant.alarms(So)
    return ctx


def summarize(act, err, cost, kappa, st):
    ch = st["changed"].astype(bool)
    exp_ = act >= 10; a = act % 10
    out = {"err": float(err.mean()), "cost": float(cost.mean()), "J": float((cost + kappa * err).mean()),
           "p_act": float((a == 0).mean()), "p_ver": float((a == 1).mean()), "p_esc": float((a == 2).mean()), "p_exp": float(exp_.mean())}
    for name, m in (("pre", ~ch), ("post", ch)):
        if m.any():
            out[name] = {"n": int(m.sum()), "err": float(err[m].mean()), "J": float((cost[m] + kappa * err[m]).mean()),
                         "p_esc": float((a[m] == 2).mean()), "p_ver": float((a[m] == 1).mean())}
    if ch.any():
        on = int(np.argmax(ch))
        esc = np.where(a[on:] == 2)[0]
        out["first_check_delay"] = int(esc[0]) if len(esc) else None
    return out
