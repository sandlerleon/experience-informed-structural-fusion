# -*- coding: utf-8 -*-
"""Learned fast-path models (surrogates).  All map (sensor values S, sensor mask M, globals G) to the 8 probe outputs.

MLP          concatenation -> two tanh layers (generic feed-forward inference)
SFP          structural fusion: one pass with explicit multiplicative (factorized bilinear) cross-input interactions,
             z = tanh(x W + (x U) * (x Q) + b), then a tanh layer; constant depth, no per-cue updates
ATT          attention fusion over sensor tokens (x, y, value, mask) conditioned on the globals; constant depth
SEQ          iterative fold: a recurrent state absorbs one sensor token at a time (depth grows with the number of sensors)
RIDGE        linear least squares on [S*M, M, G]
"""
import numpy as np

from .autodiff import V, Adam, concat, softmax


def _init(rng, a, b, scale=1.0):
    return V(rng.normal(0, scale / np.sqrt(a), (a, b)))


class Base:
    name = "base"

    def fit(self, S, M, G, Y, Sv, Mv, Gv, Yv, epochs=200, batch=128, lr=3e-3, seed=0, patience=30, verbose=False):
        self.ym, self.ys = Y.mean(0), Y.std(0) + 1e-9
        Yn, Yvn = (Y - self.ym) / self.ys, (Yv - self.ym) / self.ys
        opt = Adam(self.params, lr=lr)
        rng = np.random.default_rng(seed)
        best, best_p, wait = np.inf, None, 0
        n = len(S)
        for ep in range(epochs):
            opt.lr = lr * (0.5 * (1 + np.cos(np.pi * ep / epochs)) * 0.95 + 0.05)
            perm = rng.permutation(n)
            for s in range(0, n, batch):
                idx = perm[s:s + batch]
                out = self.forward(S[idx], M[idx], G[idx])
                d = out - V(Yn[idx])
                loss = (d * d).mean()
                loss.backward()
                opt.step()
            vl = float(((self.forward(Sv, Mv, Gv).data - Yvn) ** 2).mean())
            if vl < best - 1e-6:
                best, best_p, wait = vl, [p.data.copy() for p in self.params], 0
            else:
                wait += 1
                if wait > patience:
                    break
            if verbose and ep % 20 == 0:
                print(self.name, ep, round(vl, 5), flush=True)
        for p, b in zip(self.params, best_p):
            p.data = b
        self.val_mse = best
        return self

    def predict(self, S, M, G):
        return self.forward(S, M, G).data * self.ys + self.ym


def _x(S, M, G):
    return np.concatenate([S * M, M, G], 1)


class MLP(Base):
    name = "MLP"

    def __init__(self, n_s, n_g, n_out=8, H=64, seed=0):
        r = np.random.default_rng(seed)
        d = 2 * n_s + n_g
        self.W1, self.b1 = _init(r, d, H), V(np.zeros(H))
        self.W2, self.b2 = _init(r, H, H), V(np.zeros(H))
        self.W3, self.b3 = _init(r, H, n_out, 0.5), V(np.zeros(n_out))
        self.params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]
        self.n_s, self.H, self.d, self.n_out = n_s, H, d, n_out

    def hidden(self, S, M, G):
        x = V(_x(S, M, G))
        h = (x @ self.W1 + self.b1).tanh()
        return (h @ self.W2 + self.b2).tanh()

    def forward(self, S, M, G):
        return self.hidden(S, M, G) @ self.W3 + self.b3

    def embed(self, S, M, G):
        return self.hidden(S, M, G).data

    def flops(self):
        return self.d * self.H + self.H * self.H + self.H * self.n_out

    def depth(self):
        return 3


class SFP(Base):
    """Structural fusion: one pass, explicit multiplicative interactions between all inputs (rank-R factorization)."""
    name = "SFP"

    def __init__(self, n_s, n_g, n_out=8, H=64, R=None, seed=0):
        r = np.random.default_rng(seed)
        d = 2 * n_s + n_g
        R = R or H
        self.W, self.U, self.Q, self.b = _init(r, d, H), _init(r, d, H), _init(r, d, H), V(np.zeros(H))
        self.W2, self.b2 = _init(r, H, H), V(np.zeros(H))
        self.W3, self.b3 = _init(r, H, n_out, 0.5), V(np.zeros(n_out))
        self.params = [self.W, self.U, self.Q, self.b, self.W2, self.b2, self.W3, self.b3]
        self.n_s, self.H, self.d, self.n_out = n_s, H, d, n_out

    def hidden(self, S, M, G):
        x = V(_x(S, M, G))
        z = (x @ self.W + (x @ self.U) * (x @ self.Q) + self.b).tanh()
        return (z @ self.W2 + self.b2).tanh()

    def forward(self, S, M, G):
        return self.hidden(S, M, G) @ self.W3 + self.b3

    def embed(self, S, M, G):
        return self.hidden(S, M, G).data

    def flops(self):
        return 3 * self.d * self.H + self.H + self.H * self.H + self.H * self.n_out

    def depth(self):
        return 3


class ATT(Base):
    """Attention fusion over sensor tokens, conditioned on the globals."""
    name = "ATT"

    def __init__(self, n_s, n_g, n_out=8, H=64, seed=0, pos=None):
        r = np.random.default_rng(seed)
        self.pos = pos
        self.We, self.Wg, self.be = _init(r, 4, H), _init(r, n_g, H), V(np.zeros(H))
        self.q = _init(r, H, 1)
        self.W2, self.b2 = _init(r, 2 * H + n_g, H), V(np.zeros(H))
        self.W3, self.b3 = _init(r, H, n_out, 0.5), V(np.zeros(n_out))
        self.params = [self.We, self.Wg, self.be, self.q, self.W2, self.b2, self.W3, self.b3]
        self.n_s, self.n_g, self.H, self.n_out = n_s, n_g, H, n_out

    def hidden(self, S, M, G):
        B, N = S.shape
        tok = np.concatenate([np.broadcast_to(self.pos[None], (B, N, 2)), (S * M)[..., None], M[..., None]], 2)
        e = (V(tok) @ self.We + (V(G) @ self.Wg).__getitem__((slice(None), None, slice(None))) + self.be).tanh()   # (B, N, H)
        sc = (e @ self.q).__getitem__((slice(None), slice(None), 0)) + V(np.where(M > 0, 0.0, -1e4))           # (B, N)
        w = softmax(sc, 1)
        pooled = (e * w.__getitem__((slice(None), slice(None), None))).sum(1)
        meanp = (e * V((M / np.maximum(M.sum(1, keepdims=True), 1))[..., None])).sum(1)
        return (concat([pooled, meanp, V(G)], 1) @ self.W2 + self.b2).tanh()

    def forward(self, S, M, G):
        return self.hidden(S, M, G) @ self.W3 + self.b3

    def embed(self, S, M, G):
        return self.hidden(S, M, G).data

    def flops(self):
        return self.n_s * (4 * self.H + 2 * self.H) + self.n_g * self.H + (2 * self.H + self.n_g) * self.H + self.H * self.n_out

    def depth(self):
        return 4


class SEQ(Base):
    """Iterative fold: h_k = tanh(h_{k-1} A + token_k B + b), one sensor at a time, then a readout."""
    name = "SEQ"

    def __init__(self, n_s, n_g, n_out=8, H=64, seed=0, pos=None):
        r = np.random.default_rng(seed)
        self.pos = pos
        self.Wg, self.b0 = _init(r, n_g, H), V(np.zeros(H))
        self.A, self.Bm, self.b = _init(r, H, H, 0.9), _init(r, 4, H), V(np.zeros(H))
        self.W2, self.b2 = _init(r, H + n_g, H), V(np.zeros(H))
        self.W3, self.b3 = _init(r, H, n_out, 0.5), V(np.zeros(n_out))
        self.params = [self.Wg, self.b0, self.A, self.Bm, self.b, self.W2, self.b2, self.W3, self.b3]
        self.n_s, self.n_g, self.H, self.n_out = n_s, n_g, H, n_out

    def hidden(self, S, M, G):
        B, N = S.shape
        h = (V(G) @ self.Wg + self.b0).tanh()
        for k in range(N):
            tok = np.concatenate([np.broadcast_to(self.pos[k], (B, 2)), (S[:, k] * M[:, k])[:, None], M[:, k:k + 1]], 1)
            hn = (h @ self.A + V(tok) @ self.Bm + self.b).tanh()
            m = V(M[:, k:k + 1])
            h = hn * m + h * (1 - m)          # a missing sensor leaves the state unchanged
        return (concat([h, V(G)], 1) @ self.W2 + self.b2).tanh()

    def forward(self, S, M, G):
        return self.hidden(S, M, G) @ self.W3 + self.b3

    def embed(self, S, M, G):
        return self.hidden(S, M, G).data

    def flops(self):
        return self.n_g * self.H + self.n_s * (self.H * self.H + 4 * self.H) + (self.H + self.n_g) * self.H + self.H * self.n_out

    def depth(self):
        return self.n_s + 3


class RIDGE:
    name = "RIDGE"

    def __init__(self, n_s, n_g, n_out=8, lam=1e-3, **kw):
        self.lam, self.n_s, self.n_g, self.n_out = lam, n_s, n_g, n_out

    def fit(self, S, M, G, Y, *a, **k):
        X = np.c_[_x(S, M, G), np.ones(len(S))]
        self.w = np.linalg.solve(X.T @ X + self.lam * len(X) * np.eye(X.shape[1]), X.T @ Y)
        return self

    def predict(self, S, M, G):
        return np.c_[_x(S, M, G), np.ones(len(S))] @ self.w

    def flops(self):
        return (2 * self.n_s + self.n_g + 1) * self.n_out

    def depth(self):
        return 1


ARCH = {"MLP": MLP, "SFP": SFP, "ATT": ATT, "SEQ": SEQ, "RIDGE": RIDGE}
