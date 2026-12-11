import numpy as np
from eisf import experience2 as X2


class _Ctx:
    def __init__(self, T=300, seed=0):
        r = np.random.default_rng(seed)
        self.T = T
        self.z = r.normal(size=(T, 4)); self.ghat = r.normal(size=(T, 8)) * 0.1; self.u = np.full(T, 0.01)
        y_sim = self.ghat + r.normal(0, 0.005, (T, 8))
        y_true = y_sim.copy(); y_true[150:] += 0.08                      # a hidden change at t = 150
        self.st = {"y_sim": y_sim, "y_sim_obs": y_sim, "y_true": y_true + r.normal(0, 0.003, (T, 8))}
        self.clean = (self.ghat, self.u, self.z); self.fault = np.zeros(T, int)
        self.pch = {"C": np.ones(T), "F": np.ones(T), "CMB": np.ones(T)}
        self.alarm = {"pca": np.r_[np.zeros(150, bool), np.ones(T - 150, bool)]}
        self.zv = r.normal(size=(50, 4)); self.rv = r.normal(0, 0.005, (50, 8))
        self.e_sur_coef = (0.005, 0.0); self.tol = 0.02; self.c_act = 1e-3; self.sigma = 2.0


def test_runs_and_detects_change():
    ctx = _Ctx()
    c = X2.Controller(ctx, "ei2", 0)
    lam0 = c.lam
    for t in range(ctx.T):
        c.step(t, 1000)
    assert c.Lam > 0 and c.lam >= X2.DEFAULTS2["lam_min"]
    assert c.D != X2.DEFAULTS2["D0"] or c.mem_phys.n_exp > 0


def test_retention_capacity():
    ctx = _Ctx()
    for ret in ("fifo", "random", "diversity", "utility"):
        c = X2.Controller(ctx, "ei2", 0, ret=ret, cap=10, eps=0.5)
        for t in range(ctx.T):
            c.step(t, 1000)
        assert c.mem_phys.n_exp <= 10


def test_baselines_run():
    ctx = _Ctx()
    for pol in X2.V2_POLICIES:
        a, e, cost = X2.run2(ctx, pol, 300, seed=1)
        assert len(a) == ctx.T and np.isfinite(e).all()
