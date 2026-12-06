# -*- coding: utf-8 -*-
"""Datasets and decision streams (cached in results/cache).

Training data: nominal physics, nominal input ranges (the 'experience' the surrogate is trained on).
Streams:       a sequence of T decision episodes.  Each episode has observed inputs (from the nominal input ranges, or
               with probability P_UNF from shifted, unfamiliar ranges), the simulator answer (nominal physics) and the
               true answer (actual hidden physics + measurement noise).  The hidden physics follows a scenario:
               stationary, abrupt (Poisson change points), gradual (smooth drift) or volatile (frequent change points).
"""
import os
from multiprocessing import Pool

import numpy as np

from . import physics as P

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "results", "cache")
SIGMA_MEAS = 0.003
P_UNF = 0.12
NOMINAL = {"heat": {"beta": 0.0, "delta": 0.0, "xd": 0.45, "off": 0.0}, "burgers": {"m": 1.0, "c": 0.0}, "rd": {"mr": 1.0, "kl": 0.0}}
# v2 adds one new hidden mechanism per v1 system (never seen in development): a displaced heat source (dcx) and a linear
# damping of the Burgers flow (k).  The reaction-diffusion system (rd) is new in v2 altogether.
NOMINAL_V2 = {"heat": {**NOMINAL["heat"], "dcx": 0.0}, "burgers": {**NOMINAL["burgers"], "k": 0.0}, "rd": dict(NOMINAL["rd"])}
N_SENS = {"heat": 16, "burgers": 16, "rd": 16}


def sensors(kind, n_s=None):
    n_s = n_s or N_SENS[kind]
    if kind == "heat":
        return P.sensor_grid(n_s)
    return (np.arange(n_s) + 0.5) / n_s


SOLVERS = {"heat": P.heat_solve, "burgers": P.burgers_solve, "rd": P.rd_solve}
FINE = {"heat": P.HEAT_FINE, "burgers": P.BURG_FINE, "rd": P.RD_FINE}


def _solve_chunk(args):
    kind, p, n = args
    return SOLVERS[kind](p, n)[0]


def solve(kind, p, n=None, workers=6, chunk=250):
    n = n or FINE[kind]
    B = len(next(iter(p.values())))
    parts = [{k: v[s:s + chunk] for k, v in p.items()} for s in range(0, B, chunk)]
    if workers > 1 and len(parts) > 1:
        with Pool(workers) as pool:
            out = pool.map(_solve_chunk, [(kind, q, n) for q in parts])
    else:
        out = [_solve_chunk((kind, q, n)) for q in parts]
    return np.concatenate(out, 0)


def draw(kind, B, rng, regime="nominal", hidden=None):
    return {"heat": P.heat_draw, "burgers": P.burgers_draw, "rd": P.rd_draw}[kind](B, rng, regime, hidden)


def inputs(kind, p, n_s=None):
    s = sensors(kind, n_s)
    return {"heat": P.heat_inputs, "burgers": P.burgers_inputs, "rd": P.rd_inputs}[kind](p, s)


def cost_units(kind):
    """Floating-point operations of one simulator run (cell updates x ~14 flops), for the cost model."""
    if kind == "heat":
        n = P.HEAT_FINE; h = 1 / (n + 1); dt = 0.9 * h * h / (4 * 1.4)
        return int(np.ceil(P.T_H / dt)) * n * n * 14
    if kind == "rd":
        n = P.RD_FINE; h = 1 / n; dt = 0.4 * h * h / (2 * 0.01)
        return int(np.ceil(P.RD_T_H / dt)) * n * 12
    n = P.BURG_FINE; h = 1 / n; dt = 0.4 * h * h / (2 * 0.03)
    return int(np.ceil(P.B_T_H / dt)) * n * 20


def training_set(kind, n_train=3000, n_val=500, n_test=1000, n_shift=500, seed=11, n_s=None):
    tag = "%s_train_%d_%d_%d_%d_%d_%s" % (kind, n_train, n_val, n_test, n_shift, seed, n_s or N_SENS[kind])
    f = os.path.join(CACHE, tag + ".npz")
    if os.path.exists(f):
        return dict(np.load(f))
    os.makedirs(CACHE, exist_ok=True)
    rng = np.random.default_rng(seed)
    out = {}
    for name, B, reg in (("train", n_train, "nominal"), ("val", n_val, "nominal"), ("test", n_test, "nominal"), ("shift", n_shift, "shifted")):
        p = draw(kind, B, rng, reg)
        S, G = inputs(kind, p, n_s)
        out[name + "_S"], out[name + "_G"], out[name + "_Y"] = S, G, solve(kind, p)
    np.savez_compressed(f, **out)
    return out


def _hidden_draw(kind, rng, mech="v1"):
    if mech == "v2":
        return _hidden_draw_v2(kind, rng)
    if kind == "heat":
        while True:
            h = {"beta": rng.uniform(1, 6) if rng.random() < 0.5 else 0.0, "off": rng.uniform(-0.4, 0.4) if rng.random() < 0.5 else 0.0,
                 "delta": rng.uniform(0.5, 0.9) if rng.random() < 0.4 else 0.0, "xd": rng.uniform(0.3, 0.6)}
            if h["beta"] or h["off"] or h["delta"]:
                return h
    while True:
        h = {"m": float(np.exp(rng.uniform(np.log(0.3), np.log(3)))) if rng.random() < 0.6 else 1.0, "c": rng.uniform(-0.5, 0.5) if rng.random() < 0.6 else 0.0}
        if h["m"] != 1.0 or h["c"]:
            return h


def _hidden_draw_v2(kind, rng):
    """v2 confirmation streams: the v1 mechanisms plus one new mechanism per system (heat: displaced source; Burgers:
    linear damping); reaction-diffusion: growth-rate multiplier and linear loss."""
    if kind == "heat":
        while True:
            h = {"beta": rng.uniform(1, 6) if rng.random() < 0.4 else 0.0, "off": rng.uniform(-0.4, 0.4) if rng.random() < 0.4 else 0.0,
                 "delta": rng.uniform(0.5, 0.9) if rng.random() < 0.3 else 0.0, "xd": rng.uniform(0.3, 0.6),
                 "dcx": rng.uniform(0.06, 0.15) * rng.choice([-1, 1]) if rng.random() < 0.4 else 0.0}
            if h["beta"] or h["off"] or h["delta"] or h["dcx"]:
                return h
    if kind == "burgers":
        while True:
            h = {"m": float(np.exp(rng.uniform(np.log(0.3), np.log(3)))) if rng.random() < 0.5 else 1.0,
                 "c": rng.uniform(-0.5, 0.5) if rng.random() < 0.5 else 0.0, "k": rng.uniform(0.5, 2.5) if rng.random() < 0.4 else 0.0}
            if h["m"] != 1.0 or h["c"] or h["k"]:
                return h
    while True:
        h = {"mr": float(np.exp(rng.uniform(np.log(0.4), np.log(2.5)))) if rng.random() < 0.6 else 1.0,
             "kl": rng.uniform(0.5, 3.0) if rng.random() < 0.6 else 0.0}
        if h["mr"] != 1.0 or h["kl"]:
            return h


SCENARIOS = {"stationary": None, "abrupt": 1 / 400, "gradual": "gradual", "volatile": 1 / 100}


def hidden_schedule(kind, scenario, T, rng, mech="v1"):
    nom = (NOMINAL_V2 if mech == "v2" else NOMINAL)[kind]
    H = {k: np.full(T, v, float) for k, v in nom.items()}
    cps = []
    rate = SCENARIOS[scenario]
    if scenario == "gradual":
        t = np.arange(T) / T
        if kind == "heat":
            H["beta"] = 5 * np.sin(np.pi * t) ** 2
            H["off"] = 0.35 * np.sin(2 * np.pi * t)
            if mech == "v2":
                H["dcx"] = 0.12 * np.sin(3 * np.pi * t)
        elif kind == "burgers":
            H["m"] = np.exp(np.log(2.5) * np.sin(np.pi * t) ** 2)
            H["c"] = 0.4 * np.sin(2 * np.pi * t)
            if mech == "v2":
                H["k"] = 2.0 * np.sin(1.5 * np.pi * t) ** 2
        else:
            H["mr"] = np.exp(np.log(2.2) * np.sin(np.pi * t) ** 2)
            H["kl"] = 2.5 * np.sin(2 * np.pi * t) ** 2
    elif rate:
        t = 200
        while True:
            t += int(rng.exponential(1 / rate)) + 1
            if t >= T:
                break
            cps.append(t)
        cur = dict(nom)
        last = 0
        for c in cps + [T]:
            for k in H:
                H[k][last:c] = cur[k]
            cur = dict(nom) if rng.random() < 0.25 else _hidden_draw(kind, rng, mech)
            last = c
    return H, np.array(cps, int)


def stream(kind, scenario, seed, T=2000, n_s=None, mech="v1"):
    tag = "%s_stream_%s_%d_%d_%s" % (kind, scenario, seed, T, n_s or N_SENS[kind]) + ("" if mech == "v1" else "_" + mech)
    f = os.path.join(CACHE, tag + ".npz")
    if os.path.exists(f):
        return dict(np.load(f))
    os.makedirs(CACHE, exist_ok=True)
    rng = np.random.default_rng(10_000 + seed * 7 + sorted(SCENARIOS).index(scenario) * 100_003)
    unf = rng.random(T) < P_UNF
    pn = draw(kind, T, rng, "nominal")
    ps = draw(kind, T, rng, "shifted")
    p = {k: np.where(unf.reshape((-1,) + (1,) * (pn[k].ndim - 1)), ps[k], pn[k]) for k in pn}
    H, cps = hidden_schedule(kind, scenario, T, rng, mech)
    p_true = dict(p); p_true.update(H)
    S, G = inputs(kind, p, n_s)
    y_sim = solve(kind, p)
    y_true = solve(kind, p_true) + rng.normal(0, SIGMA_MEAS, y_sim.shape)
    out = {"S": S, "G": G, "y_sim": y_sim, "y_true": y_true, "unf": unf, "cps": cps}
    np.savez_compressed(os.path.join(CACHE, tag + "_params.npz"), **{k: v for k, v in p.items()})
    for k, v in H.items():
        out["h_" + k] = v
    np.savez_compressed(f, **out)
    return out


def training_inputs(kind, n_s, seed=11, n_train=3000, n_val=500, n_test=1000, n_shift=500):
    """Same physical draws as training_set(kind) (identical rng sequence), observed with n_s sensors; targets reused."""
    base = training_set(kind, n_train, n_val, n_test, n_shift, seed)
    rng = np.random.default_rng(seed)
    out = {}
    for name, B, reg in (("train", n_train, "nominal"), ("val", n_val, "nominal"), ("test", n_test, "nominal"), ("shift", n_shift, "shifted")):
        p = draw(kind, B, rng, reg)
        S, G = inputs(kind, p, n_s)
        out[name + "_S"], out[name + "_G"], out[name + "_Y"] = S, G, base[name + "_Y"]
    assert np.allclose(out["val_G"], base["val_G"]), "draw sequence changed"
    return out


def assimilated_sim(kind, p_nom, S_clean, S_obs, rows, sigma_o=0.01):
    """v2: direct numerical data assimilation.  For the episodes in `rows` the simulator is re-initialized from the
    OBSERVED sensor readings: the nominal initial field receives the optimal-interpolation increment
    K (K + sigma_o^2 I)^-1 (s_obs - s_clean) with a Gaussian correlation kernel, and the simulator is re-run with nominal
    hidden physics.  Returns simulator answers for those rows."""
    if len(rows) == 0:
        return np.zeros((0, 8))
    xy = sensors(kind)
    L = {"heat": P.HEAT_INC_L, "burgers": P.BURG_INC_L, "rd": P.RD_INC_L}[kind]
    if kind == "heat":
        d2 = ((xy[:, None] - xy[None]) ** 2).sum(-1)
    else:
        d = xy[:, None] - xy[None]
        if kind == "burgers":
            d = d - np.round(d)
        d2 = d ** 2
    K = np.exp(-d2 / (2 * L * L))
    W = np.linalg.solve(K + sigma_o ** 2 * np.eye(len(K)), (S_obs[rows] - S_clean[rows]).T).T
    q = {k: np.asarray(v)[rows] for k, v in p_nom.items()}
    q["inc_w"] = W
    if kind == "heat":
        q["inc_x"] = np.repeat(xy[None, :, 0], len(rows), 0); q["inc_y"] = np.repeat(xy[None, :, 1], len(rows), 0)
    else:
        q["inc_x"] = np.repeat(xy[None], len(rows), 0)
    return solve(kind, q, workers=1)


def stream_params(kind, scenario, seed, T=2000, n_s=None, mech="v1"):
    """Observed-input parameters of a stream (needed to re-run the simulator).  Re-derived from the stream's RNG for
    streams cached before v2."""
    tag = "%s_stream_%s_%d_%d_%s" % (kind, scenario, seed, T, n_s or N_SENS[kind]) + ("" if mech == "v1" else "_" + mech)
    f = os.path.join(CACHE, tag + "_params.npz")
    if os.path.exists(f):
        return dict(np.load(f))
    rng = np.random.default_rng(10_000 + seed * 7 + sorted(SCENARIOS).index(scenario) * 100_003)
    unf = rng.random(T) < P_UNF
    pn = draw(kind, T, rng, "nominal")
    ps = draw(kind, T, rng, "shifted")
    p = {k: np.where(unf.reshape((-1,) + (1,) * (pn[k].ndim - 1)), ps[k], pn[k]) for k in pn}
    np.savez_compressed(f, **p)
    return p
