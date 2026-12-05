import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eisf.autodiff import V
from eisf import models as Mo


def _numgrad(f, p, eps=1e-6):
    g = np.zeros_like(p.data)
    it = np.nditer(p.data, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = p.data[i]
        p.data[i] = old + eps; a = f()
        p.data[i] = old - eps; b = f()
        p.data[i] = old
        g[i] = (a - b) / (2 * eps)
    return g


def _check(model, S, M, G, Y):
    def loss():
        d = model.forward(S, M, G) - V(Y)
        return (d * d).mean()
    for p in model.params:
        p.grad = None
    loss().backward()
    for p in model.params[:4]:
        num = _numgrad(lambda: float(loss().data), p)
        assert np.allclose(p.grad, num, rtol=1e-4, atol=1e-6), model.name


def test_gradients_all_architectures():
    r = np.random.default_rng(0)
    n_s, n_g = 5, 3
    S = r.normal(size=(7, n_s)); M = (r.random((7, n_s)) > 0.2).astype(float); G = r.normal(size=(7, n_g)); Y = r.normal(size=(7, 2))
    pos = r.random((n_s, 2))
    for cls in (Mo.MLP, Mo.SFP, Mo.ATT, Mo.SEQ):
        m = cls(n_s, n_g, n_out=2, H=4, seed=1, **({"pos": pos} if cls in (Mo.ATT, Mo.SEQ) else {}))
        _check(m, S, M, G, Y)
