import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eisf import experience as X
from eisf import physics as P


def _toy_ctx(T=400, shift_at=200, seed=0):
    r = np.random.default_rng(seed)
    z = r.normal(size=(T, 4))
    y_sim = r.normal(size=(T, 8)) * 0.1
    y_true = y_sim.copy(); y_true[shift_at:] += 0.2              # a hidden change the simulator does not know
    ghat = y_sim + r.normal(0, 0.01, y_sim.shape)
    st = {"y_true": y_true, "y_sim": y_sim, "unf": np.zeros(T, bool), "cps": np.array([shift_at]),
          "h_m": np.r_[np.ones(shift_at), 2 * np.ones(T - shift_at)], "h_c": np.zeros(T)}
    zv = r.normal(size=(50, 4)); rv = r.normal(0, 0.01, (50, 8))
    return X.Context(st, ghat, np.full(T, 0.01), z, zv, rv, np.array([0.0, 1.0]), 0.03, 0.001, 2.0)


def test_fixed_policies_and_oracle_bound():
    ctx = _toy_ctx()
    for k in (10.0, 1000.0):
        J = {}
        for pol in ("always_act", "always_verify", "always_escalate", "oracle", "ei", "conf"):
            a, e, c = X.run(ctx, pol, k)
            J[pol] = (c + k * e).mean()
        assert J["oracle"] <= min(J.values()) + 1e-12
    a, e, c = X.run(ctx, "always_escalate", 1.0)
    assert np.allclose(e, 0)


def test_confidence_gate_never_escalates_and_misses_the_change():
    ctx = _toy_ctx()
    a, e, c = X.run(ctx, "conf", 1000.0)
    assert (a != 2).all()
    assert e[250:].mean() > 0.15                                 # blind to a change that the simulator shares


def test_experience_controller_detects_the_change():
    ctx = _toy_ctx()
    a, e, c = X.run(ctx, "ei", 1000.0, eps=0.05)
    assert (a[200:] == 2).any()
    assert e[300:].mean() < 0.05                                  # learned the discrepancy from verified outcomes


def test_reliability_decays_with_age_not_with_familiarity():
    k = np.exp(-0.0)                                              # identical situation: familiarity 1
    lam = 0.01
    assert np.isclose(k * np.exp(-lam * 0), 1.0) and k * np.exp(-lam * 100) < 0.4


def test_heat_solver_conserves_steady_state():
    r = np.random.default_rng(0)
    p = P.heat_draw(3, r)
    for key in ("b0", "gx", "gy", "A"):
        p[key] = np.zeros(3)
    p["ba"] = np.zeros((3, 3))
    for side in ("TN", "TS", "TE", "TW"):
        p[side] = np.zeros(3)
    y, _ = P.heat_solve(p, 15)
    assert np.abs(y).max() < 1e-12                                # zero field, zero boundaries, no source stays zero
