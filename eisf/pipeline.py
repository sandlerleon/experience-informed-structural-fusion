# -*- coding: utf-8 -*-
"""Surrogate ensembles (cached) and the decision context of a stream."""
import os

import numpy as np

from . import data as D
from . import models as Mo
from .experience import Context
from . import perception as Pc

ENS_DIR = os.path.join(D.ROOT, "results", "ensembles")


def _make(kind, arch, seed, H=64):
    n_s = D.N_SENS[kind]; n_g = {"heat": 9, "burgers": 3, "rd": 2}[kind]
    kw = {"pos": (D.sensors(kind) if kind == "heat" else np.c_[D.sensors(kind), np.zeros(n_s)])} if arch in ("ATT", "SEQ") else {}
    return Mo.ARCH[arch](n_s, n_g, 8, H=H, seed=seed, **kw)


def ensemble(kind, arch="SFP", M=5, epochs=150, H=64):
    os.makedirs(ENS_DIR, exist_ok=True)
    d = D.training_set(kind)
    S, G, Y = d["train_S"], d["train_G"], d["train_Y"]
    Sv, Gv, Yv = d["val_S"], d["val_G"], d["val_Y"]
    members = []
    for m in range(M):
        f = os.path.join(ENS_DIR, "%s_%s_H%d_m%d.npz" % (kind, arch, H, m))
        net = _make(kind, arch, 100 + m, H)
        if os.path.exists(f):
            z = np.load(f)
            for i, p in enumerate(net.params):
                p.data = z["p%d" % i]
            net.ym, net.ys = z["ym"], z["ys"]
        else:
            net.fit(S, np.ones_like(S), G, Y, Sv, np.ones_like(Sv), Gv, Yv, epochs=epochs, seed=100 + m)
            np.savez(f, ym=net.ym, ys=net.ys, **{"p%d" % i: p.data for i, p in enumerate(net.params)})
        members.append(net)
    return members


def predict(members, S, G):
    M = np.ones_like(S)
    P = np.stack([m.predict(S, M, G) for m in members])
    return P.mean(0), P.std(0).mean(1), members[0].embed(S, M, G)


def calibration(kind, members):
    """Deployment-time calibration on the validation set: surrogate error model e_sur(u) = a + b u, surprise tolerance,
    kernel width, initial memory."""
    d = D.training_set(kind)
    g, u, z = predict(members, d["val_S"], d["val_G"])
    e = np.abs(g - d["val_Y"]).mean(1)
    A = np.c_[np.ones_like(u), u]
    coef = np.linalg.lstsq(A, e, rcond=None)[0]
    coef = np.maximum(coef, 0)
    tol = 1.5 * float(np.quantile(e, 0.95))
    dd = np.sqrt(((z[:200, None] - z[None, :200]) ** 2).sum(-1))
    sigma = float(np.median(dd[np.triu_indices(200, 1)]))
    return {"coef": coef, "tol": tol, "sigma": sigma, "zv": z, "rv": d["val_Y"] - g}


_CH = {}


def channels(kind):
    if kind not in _CH:
        d = D.training_set(kind)
        _CH[kind] = Pc.Channels(d["train_S"], d["train_G"], d["val_S"], d["val_G"])
    return _CH[kind]


def context(kind, st, members, cal, fault_seed=None, p_fault=Pc.P_FAULT):
    """Decision context of a stream.  Sensor faults are injected with a seed derived from the stream (fault_seed);
    p_fault = 0 gives fault-free observations."""
    st = dict(st)
    gc, uc, zc = predict(members, st["S"], st["G"])
    if p_fault > 0:
        d = D.training_set(kind)
        So, fl = Pc.inject(st["S"], np.random.default_rng(fault_seed), p_fault, d["train_S"])
        g, u, z = predict(members, So, st["G"])
    else:
        So, fl, (g, u, z) = st["S"], np.zeros(len(st["S"]), int), (gc, uc, zc)
    st["fault"] = fl
    # The simulator is initialized from the same sensor field, so a faulty reading corrupts it as well.  Its effect on
    # the simulator is approximated by its effect on the surrogate (which matches the simulator to ~1e-2).
    st["y_sim_obs"] = st["y_sim"] + (g - gc)
    ch = channels(kind)
    pF, pC = ch.pvalues(So, st["G"])
    c_act = sum(m.flops() for m in members) / D.cost_units(kind)
    return Context(st, g, u, z, cal["zv"], cal["rv"], cal["coef"], cal["tol"], c_act, cal["sigma"],
                   clean=(gc, uc, zc), pF=pF, pC=pC, fault=fl)


# ---------------------------------------------------------------- v2
_CH2 = {}


def channels2(kind):
    if kind not in _CH2:
        d = D.training_set(kind)
        _CH2[kind] = Pc.Channels2(d["train_S"], d["train_G"], d["val_S"], d["val_G"], xy=D.sensors(kind) if kind == "heat" else None)
    return _CH2[kind]


def direct_sim_obs(kind, scenario, seed, st, So, fl, mech="v1", fault_seed=0):
    """Simulator answers for the observed (possibly faulty) sensors by direct numerical data assimilation (v2), cached.
    y_sim_obs = y_sim + [sim(assimilated faulty field) - sim(clean field)] for faulty rows, both re-run in one batch so
    that time-step choices cancel."""
    tag = "%s_dsim_%s_%d_%s_%d.npy" % (kind, scenario, seed, mech, fault_seed)
    f = os.path.join(D.CACHE, tag)
    if os.path.exists(f):
        return np.load(f)
    rows = np.where(fl > 0)[0]
    out = st["y_sim"].copy()
    if len(rows):
        p = D.stream_params(kind, scenario, seed, mech=mech)
        ya = D.assimilated_sim(kind, p, st["S"], So, rows)
        yc = D.assimilated_sim(kind, p, st["S"], st["S"], rows)       # zero increment: same batch, clean field
        out[rows] = st["y_sim"][rows] + (ya - yc)
    np.save(f, out)
    return out


def context2(kind, scenario, seed, members, cal, fault_seed, mech="v1", p_fault=Pc.P_FAULT, dsim=True):
    """v2 decision context: as context(), plus all perception channels and (dsim=True) the directly assimilated
    simulator answers for faulty observations instead of the surrogate-based approximation."""
    st = D.stream(kind, scenario, seed, mech=mech)
    ctx = context(kind, st, members, cal, fault_seed=fault_seed, p_fault=p_fault)
    d = D.training_set(kind)
    So, fl = Pc.inject(st["S"], np.random.default_rng(fault_seed), p_fault, d["train_S"])
    assert (fl == ctx.fault).all()
    ctx.st["y_sim_obs_surrogate"] = ctx.st["y_sim_obs"]
    if dsim:
        ctx.st["y_sim_obs"] = direct_sim_obs(kind, scenario, seed, st, So, fl, mech, fault_seed)
    ctx.pch = channels2(kind).pvalues_all(So, st["G"])
    return ctx
