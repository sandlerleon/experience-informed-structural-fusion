# -*- coding: utf-8 -*-
"""Minimal reverse-mode automatic differentiation on numpy arrays (enough for the small networks of this study).
Checked against finite differences in tests/test_autodiff.py."""
import numpy as np


def _unbroadcast(g, shape):
    while g.ndim > len(shape):
        g = g.sum(0)
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1:
            g = g.sum(i, keepdims=True)
    return g


class V:
    __slots__ = ("data", "grad", "_parents", "_back")

    def __init__(self, data, parents=(), back=None):
        self.data = np.asarray(data, dtype=float)
        self.grad = None
        self._parents = parents
        self._back = back

    # -- graph helpers
    def _acc(self, g):
        self.grad = g if self.grad is None else self.grad + g

    def backward(self, g=None):
        order, seen = [], set()

        def visit(v):
            if id(v) in seen:
                return
            seen.add(id(v))
            for p in v._parents:
                visit(p)
            order.append(v)
        visit(self)
        self.grad = np.ones_like(self.data) if g is None else g
        for v in reversed(order):
            if v._back is not None and v.grad is not None:
                v._back(v.grad)

    @property
    def shape(self):
        return self.data.shape

    # -- arithmetic
    def __add__(self, o):
        o = o if isinstance(o, V) else V(o)
        out = V(self.data + o.data, (self, o))
        out._back = lambda g: (self._acc(_unbroadcast(g, self.shape)), o._acc(_unbroadcast(g, o.shape)))
        return out
    __radd__ = __add__

    def __neg__(self):
        out = V(-self.data, (self,))
        out._back = lambda g: self._acc(-g)
        return out

    def __sub__(self, o):
        return self + (-(o if isinstance(o, V) else V(o)))

    def __rsub__(self, o):
        return V(o) - self

    def __mul__(self, o):
        o = o if isinstance(o, V) else V(o)
        out = V(self.data * o.data, (self, o))
        out._back = lambda g: (self._acc(_unbroadcast(g * o.data, self.shape)), o._acc(_unbroadcast(g * self.data, o.shape)))
        return out
    __rmul__ = __mul__

    def __matmul__(self, o):
        out = V(self.data @ o.data, (self, o))

        def back(g):
            a, b = self.data, o.data
            if b.ndim == 2 and a.ndim >= 2:
                self._acc(g @ b.T)
                o._acc((a.reshape(-1, a.shape[-1]).T @ g.reshape(-1, g.shape[-1])))
            else:
                raise NotImplementedError
        out._back = back
        return out

    def tanh(self):
        t = np.tanh(self.data)
        out = V(t, (self,))
        out._back = lambda g: self._acc(g * (1 - t * t))
        return out

    def exp(self):
        e = np.exp(self.data)
        out = V(e, (self,))
        out._back = lambda g: self._acc(g * e)
        return out

    def sum(self, axis=None, keepdims=False):
        out = V(self.data.sum(axis=axis, keepdims=keepdims), (self,))

        def back(g):
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self._acc(np.broadcast_to(g, self.shape).copy())
        out._back = back
        return out

    def mean(self):
        return self.sum() * (1.0 / self.data.size)

    def __getitem__(self, idx):
        out = V(self.data[idx], (self,))

        def back(g):
            z = np.zeros_like(self.data)
            np.add.at(z, idx, g)
            self._acc(z)
        out._back = back
        return out


def concat(vs, axis=-1):
    out = V(np.concatenate([v.data for v in vs], axis), tuple(vs))
    sizes = np.cumsum([v.shape[axis] for v in vs])[:-1]

    def back(g):
        for v, gg in zip(vs, np.split(g, sizes, axis)):
            v._acc(gg)
    out._back = back
    return out


def softmax(v, axis=-1):
    m = v.data.max(axis, keepdims=True)
    e = np.exp(v.data - m)
    s = e / e.sum(axis, keepdims=True)
    out = V(s, (v,))
    out._back = lambda g: v._acc(s * (g - (g * s).sum(axis, keepdims=True)))
    return out


class Adam:
    def __init__(self, params, lr=3e-3, b1=0.9, b2=0.999, eps=1e-8, wd=0.0):
        self.p, self.lr, self.b1, self.b2, self.eps, self.wd = params, lr, b1, b2, eps, wd
        self.m = [np.zeros_like(q.data) for q in params]
        self.v = [np.zeros_like(q.data) for q in params]
        self.t = 0

    def step(self):
        self.t += 1
        for q, m, v in zip(self.p, self.m, self.v):
            g = q.grad if q.grad is not None else 0.0
            g = g + self.wd * q.data
            m *= self.b1; m += (1 - self.b1) * g
            v *= self.b2; v += (1 - self.b2) * g * g
            mh = m / (1 - self.b1 ** self.t); vh = v / (1 - self.b2 ** self.t)
            q.data -= self.lr * mh / (np.sqrt(vh) + self.eps)
            q.grad = None
