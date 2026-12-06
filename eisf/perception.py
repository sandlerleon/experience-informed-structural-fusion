# -*- coding: utf-8 -*-
"""Structural perception channels, sensor faults and detectability.

The sensor array is treated as a small structured lattice.  Two calibrated channels in the spirit of the multichannel
structural anomaly detection of the MyUncleVision software (feature rarity versus contextual consistency):

  feature channel    s_F = max_i |x_i - mu_i| / sd_i over all inputs (position-independent rarity: is each value, on
                     its own, typical?)
  context channel    s_C = max_i |s_i - shat_i| / r_i, where shat_i predicts sensor i from the other sensors and the
                     globals (ridge regression fitted on the training data: a learned 'spatial memory' of how the field
                     is usually arranged)

Each score is turned into a reference-calibrated p-value against the validation set.  Sensor faults (one per faulty
episode): 'swap' (two readings exchanged; every value stays typical), 'stuck' (one sensor repeats a reading from an
unrelated situation), 'offset' (one sensor reads 0.4 too high).  A fault affects the fast path only: the simulator and
the ground truth use the full plant state.  Re-acquiring the observation ('explore') returns the clean readings.
"""
import numpy as np

P_FAULT = 0.06
FAULTS = ("swap", "stuck", "offset")


def inject(S, rng, p=P_FAULT, S_pool=None):
    """Return corrupted copy of S and fault labels (0 none, 1 swap, 2 stuck, 3 offset)."""
    S = S.copy()
    T, n = S.shape
    lab = np.zeros(T, int)
    pool = S_pool if S_pool is not None else S
    for t in np.where(rng.random(T) < p)[0]:
        k = rng.integers(1, 4)
        lab[t] = k
        if k == 1:
            i, j = np.unravel_index(np.argmax(np.abs(S[t][:, None] - S[t][None, :]) * rng.random((n, n))), (n, n))
            if i == j:
                i, j = 0, n - 1                             # (randomized choice biased toward pairs that differ)
            S[t, i], S[t, j] = S[t, j], S[t, i]
        elif k == 2:
            i = rng.integers(n)
            S[t, i] = pool[rng.integers(len(pool)), i]
        else:
            i = rng.integers(n)
            S[t, i] += 0.4
    return S, lab


class Channels:
    def __init__(self, S, G, Sv, Gv, lam=1e-2):
        X = np.c_[S, G]
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        n = S.shape[1]
        self.W = []
        Z = (X - self.mu) / self.sd
        res_sd = []
        for i in range(n):
            A = np.c_[np.delete(Z, i, 1), np.ones(len(Z))]
            w = np.linalg.solve(A.T @ A + lam * len(A) * np.eye(A.shape[1]), A.T @ Z[:, i])
            self.W.append(w)
            res_sd.append((Z[:, i] - A @ w).std() + 1e-9)
        self.res_sd = np.array(res_sd)
        self.n = n
        self.refF = np.sort(self.feature(Sv, Gv))
        self.refC = np.sort(self.context(Sv, Gv))

    def feature(self, S, G):
        return np.abs((np.c_[S, G] - self.mu) / self.sd).max(1)

    def context(self, S, G):
        Z = (np.c_[S, G] - self.mu) / self.sd
        out = np.empty((len(Z), self.n))
        for i in range(self.n):
            A = np.c_[np.delete(Z, i, 1), np.ones(len(Z))]
            out[:, i] = np.abs(Z[:, i] - A @ self.W[i]) / self.res_sd[i]
        return out.max(1)

    @staticmethod
    def pval(ref, s):
        return (len(ref) - np.searchsorted(ref, s, side="left") + 1) / (len(ref) + 1)

    def pvalues(self, S, G):
        return self.pval(self.refF, self.feature(S, G)), self.pval(self.refC, self.context(S, G))


def auroc(pos, neg):
    """Mann-Whitney AUROC (ties counted 1/2)."""
    x = np.r_[pos, neg]
    # average ranks for ties
    xs = np.sort(x); _, idx, cnt = np.unique(xs, return_index=True, return_counts=True)
    order = np.argsort(x, kind="mergesort"); ranks = np.empty(len(x))
    for i0, c in zip(idx, cnt):
        ranks[order[i0:i0 + c]] = i0 + (c + 1) / 2
    n1 = len(pos)
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * len(neg)))


class Channels2(Channels):
    """v2: two further structural channels (optional; tested by ablation).

    orientation  (2-D fields only) s_O = 1 - cos(grad_obs, grad_ctx): the direction of the planar gradient fitted to the
                 observed sensor field versus that of the field reconstructed by the learned spatial memory (each sensor
                 predicted from the others).  A corrupted reading tilts the observed gradient but not the reconstruction.
    composition  s_P = squared reconstruction error of the standardized sensor vector outside the principal subspace
                 that holds 95% of the training variance (how unlike every remembered global configuration the field is).
    Both are calibrated to p-values on the validation set like the v1 channels.  The combined channel uses the smallest
    of the available p-values with a Bonferroni factor.
    """

    def __init__(self, S, G, Sv, Gv, xy=None, lam=1e-2):
        super().__init__(S, G, Sv, Gv, lam)
        self.xy = xy
        Zs = (S - self.mu[:self.n]) / self.sd[:self.n]
        U, sv, Vt = np.linalg.svd(Zs - Zs.mean(0), full_matrices=False)
        k = int(np.searchsorted(np.cumsum(sv ** 2) / (sv ** 2).sum(), 0.95) + 1)
        self.pc_mean, self.pc = Zs.mean(0), Vt[:k]
        if xy is not None:
            self.A_plane = np.c_[np.ones(len(xy)), xy]
        self.refO = np.sort(self.orientation(Sv, Gv)) if xy is not None else None
        self.refP = np.sort(self.composition(Sv, Gv))

    def recon(self, S, G):
        Z = (np.c_[S, G] - self.mu) / self.sd
        out = np.empty((len(Z), self.n))
        for i in range(self.n):
            A = np.c_[np.delete(Z, i, 1), np.ones(len(Z))]
            out[:, i] = A @ self.W[i]
        return out * self.sd[:self.n] + self.mu[:self.n]

    def orientation(self, S, G):
        c_obs = np.linalg.lstsq(self.A_plane, S.T, rcond=None)[0][1:].T
        c_rec = np.linalg.lstsq(self.A_plane, self.recon(S, G).T, rcond=None)[0][1:].T
        cos = (c_obs * c_rec).sum(1) / (np.linalg.norm(c_obs, axis=1) * np.linalg.norm(c_rec, axis=1) + 1e-9)
        return 1 - cos

    def composition(self, S, G):
        Z = (S - self.mu[:self.n]) / self.sd[:self.n] - self.pc_mean
        return ((Z - (Z @ self.pc.T) @ self.pc) ** 2).sum(1)

    def pvalues_all(self, S, G):
        out = {"F": self.pval(self.refF, self.feature(S, G)), "C": self.pval(self.refC, self.context(S, G)),
               "P": self.pval(self.refP, self.composition(S, G))}
        if self.xy is not None:
            out["O"] = self.pval(self.refO, self.orientation(S, G))
        keys = ["C", "P"] + (["O"] if "O" in out else [])
        out["CMB"] = np.minimum(1.0, len(keys) * np.min([out[k] for k in keys], 0))
        return out
