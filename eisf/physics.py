# -*- coding: utf-8 -*-
"""Physical testbeds: batched solvers that generate the reference (fine) and verification (coarse) answers.

Heat2D   dT/dt = div(alpha grad T) + q(x, y) - beta T on the unit square, Dirichlet sides, explicit finite volumes.
         Observed inputs: initial field at sensors, four boundary temperatures, nominal conductivity alpha0, source (A, cx, cy, w).
         Hidden parameters (never in the inputs): volumetric cooling beta, a conductivity defect (vertical strip of
         relative severity delta at position xd) and an offset 'off' between the reported and the actual east-boundary
         temperature (a miscalibrated boundary sensor or controller).  Quantity of interest: temperature at 8 probes after time t_H.
Burgers1D u_t + (u + c) u_x = nu u_xx on a periodic interval, explicit conservative scheme.
         Observed: initial field at sensors, nominal viscosity nu0, amplitude scale.  Hidden: viscosity multiplier m and a
         background advection c.  QoI: u at 8 probes after t_H.
All quantities are dimensionless.  The simulator ("verify") solves the equations with the NOMINAL hidden parameters; the
ground truth ("escalate", e.g. a measurement) is the same solver with the actual hidden parameters plus measurement
noise.  Hence verification removes the surrogate's approximation error but not a change of the physical system.
"""
import numpy as np

# ---------------------------------------------------------------- heat 2D
T_H = 0.05
PROBES = np.array([[0.25, 0.25], [0.5, 0.25], [0.75, 0.25], [0.25, 0.75], [0.5, 0.75], [0.75, 0.75], [0.5, 0.5], [0.85, 0.5]])


def sensor_grid(n_s, seed=7):
    """Fixed sensor coordinates: a jittered lattice (deterministic for a given n_s)."""
    r = np.random.default_rng(seed + n_s)
    k = int(np.ceil(np.sqrt(n_s)))
    g = (np.arange(k) + 0.5) / k
    xy = np.array([(a, b) for a in g for b in g])
    xy = xy[r.permutation(len(xy))[:n_s]]
    return np.clip(xy + r.uniform(-0.25 / k, 0.25 / k, xy.shape), 0.03, 0.97)


def _field_eval(p, X, Y):
    q = {k: (v[:, None, None] if v.ndim == 1 else v) for k, v in p.items()}
    f = q["b0"] + q["gx"] * (X - 0.5) + q["gy"] * (Y - 0.5)
    for k in range(3):
        f = f + p["ba"][:, k, None, None] * np.exp(-((X - p["bx"][:, k, None, None]) ** 2 + (Y - p["by"][:, k, None, None]) ** 2) / (2 * 0.12 ** 2))
    if "inc_w" in p:                    # v2: data-assimilation increment (kernel weights at the sensor positions)
        for i in range(p["inc_w"].shape[1]):
            f = f + p["inc_w"][:, i, None, None] * np.exp(-((X - p["inc_x"][:, i, None, None]) ** 2 + (Y - p["inc_y"][:, i, None, None]) ** 2) / (2 * HEAT_INC_L ** 2))
    return f


def heat_solve(p, n, t_end=T_H, chunk=2000):
    """Batched explicit finite-volume solve on an n x n interior grid.  Returns probe temperatures (B, 8) and the cost
    in cell updates per sample."""
    B = len(p["A"])
    out = np.empty((B, len(PROBES)))
    h = 1.0 / (n + 1)
    xs = np.arange(1, n + 1) * h
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    cost = None
    for s in range(0, B, chunk):
        sl = slice(s, min(B, s + chunk))
        q = {k: v[sl] for k, v in p.items()}
        b = len(q["A"])
        T = _field_eval(q, X[None], Y[None])
        alpha = q["alpha0"][:, None, None] * np.ones((1, n, n))
        strip = (X[None] >= q["xd"][:, None, None]) & (X[None] < q["xd"][:, None, None] + 0.12)
        alpha = alpha * np.where(strip, 1.0 - q["delta"][:, None, None], 1.0)
        cx = q["cx"] + (q["dcx"] if "dcx" in q else 0.0)          # v2 hidden mechanism: displaced source
        src = q["A"][:, None, None] * np.exp(-((X[None] - cx[:, None, None]) ** 2 + (Y[None] - q["cy"][:, None, None]) ** 2) / (2 * q["w"][:, None, None] ** 2))
        beta = q["beta"][:, None, None]
        ap = np.pad(alpha, ((0, 0), (1, 1), (1, 1)), mode="edge")
        ax = 2 * ap[:, 1:, 1:-1] * ap[:, :-1, 1:-1] / (ap[:, 1:, 1:-1] + ap[:, :-1, 1:-1])      # (b, n+1, n) faces in x
        ay = 2 * ap[:, 1:-1, 1:] * ap[:, 1:-1, :-1] / (ap[:, 1:-1, 1:] + ap[:, 1:-1, :-1])      # (b, n, n+1) faces in y
        amax = float(alpha.max())
        dt = 0.9 * h * h / (4 * amax + h * h * float(beta.max()) + 1e-12)
        steps = int(np.ceil(t_end / dt)); dt = t_end / steps
        Tp = np.zeros((b, n + 2, n + 2))
        Tp[:, 0, :] = q["TW"][:, None]; Tp[:, -1, :] = (q["TE"] + q["off"])[:, None]
        Tp[:, :, 0] = q["TS"][:, None]; Tp[:, :, -1] = q["TN"][:, None]
        for _ in range(steps):
            Tp[:, 1:-1, 1:-1] = T
            fx = ax * (Tp[:, 1:, 1:-1] - Tp[:, :-1, 1:-1])
            fy = ay * (Tp[:, 1:-1, 1:] - Tp[:, 1:-1, :-1])
            T = T + dt * ((fx[:, 1:] - fx[:, :-1] + fy[:, :, 1:] - fy[:, :, :-1]) / (h * h) + src - beta * T)
        Tp[:, 1:-1, 1:-1] = T
        out[sl] = _bilinear(Tp, n, PROBES)
        c = steps * n * n
        cost = c if cost is None else max(cost, c)
    return out, cost


def _bilinear(Tp, n, pts):
    """Bilinear interpolation on the padded grid (boundary nodes at 0 and 1)."""
    h = 1.0 / (n + 1)
    res = []
    for (x, y) in pts:
        i = min(int(x / h), n); j = min(int(y / h), n)
        tx = x / h - i; ty = y / h - j
        v = (Tp[:, i, j] * (1 - tx) * (1 - ty) + Tp[:, i + 1, j] * tx * (1 - ty) + Tp[:, i, j + 1] * (1 - tx) * ty + Tp[:, i + 1, j + 1] * tx * ty)
        res.append(v)
    return np.stack(res, 1)


HEAT_FINE, HEAT_COARSE, HEAT_REF = 31, 15, 63
HEAT_INC_L, BURG_INC_L, RD_INC_L = 0.15, 0.06, 0.06       # v2: correlation lengths of the assimilation increments


def heat_draw(B, rng, regime="nominal", hidden=None):
    """Draw B heat episodes.  regime: 'nominal' (training input ranges) or 'shifted' (unfamiliar input ranges).
    hidden: dict of hidden parameters (beta, delta, xd) applied to all samples; default = nominal physics."""
    sh = regime == "shifted"
    p = {"b0": rng.uniform(0.0, 0.6, B), "gx": rng.uniform(-0.4, 0.4, B), "gy": rng.uniform(-0.4, 0.4, B),
         "ba": rng.uniform(-0.3, 0.6, (B, 3)), "bx": rng.uniform(0.2, 0.8, (B, 3)), "by": rng.uniform(0.2, 0.8, (B, 3)),
         "TN": rng.uniform(0, 1, B), "TS": rng.uniform(0, 1, B), "TE": rng.uniform(0, 1, B), "TW": rng.uniform(0, 1, B),
         "alpha0": rng.uniform(0.6, 1.4, B) if not sh else rng.uniform(1.4, 2.2, B),
         "A": rng.uniform(5, 25, B) if not sh else rng.uniform(25, 45, B),
         "cx": rng.uniform(0.3, 0.7, B), "cy": rng.uniform(0.3, 0.7, B),
         "w": rng.uniform(0.06, 0.15, B) if not sh else rng.uniform(0.035, 0.06, B)}
    hid = {"beta": 0.0, "delta": 0.0, "xd": 0.45, "off": 0.0}
    if hidden:
        hid.update(hidden)
    for k, v in hid.items():
        p[k] = np.broadcast_to(np.asarray(v, float), (B,)).copy()
    return p


def heat_inputs(p, sensors):
    """Observed inputs: sensor readings of the initial field (B, n_s) and globals (TN, TS, TE, TW, alpha0, A/25, cx, cy, 10 w)."""
    sv = _sensor_values(p, sensors)
    g = np.stack([p["TN"], p["TS"], p["TE"], p["TW"], p["alpha0"], p["A"] / 25.0, p["cx"], p["cy"], p["w"] * 10], 1)
    return sv, g


def _sensor_values(p, sensors):
    x = sensors[None, :, 0]; y = sensors[None, :, 1]
    f = p["b0"][:, None] + p["gx"][:, None] * (x - 0.5) + p["gy"][:, None] * (y - 0.5)
    for k in range(3):
        f = f + p["ba"][:, k, None] * np.exp(-((x - p["bx"][:, k, None]) ** 2 + (y - p["by"][:, k, None]) ** 2) / (2 * 0.12 ** 2))
    return f


# ---------------------------------------------------------------- Burgers 1D (independent benchmark)
B_T_H = 0.25
B_PROBES = np.linspace(0.0625, 0.9375, 8)
BURG_FINE, BURG_COARSE = 128, 64


def burgers_draw(B, rng, regime="nominal", hidden=None):
    sh = regime == "shifted"
    p = {"a": rng.uniform(0.3, 1.0, (B, 3)) if not sh else rng.uniform(1.0, 1.6, (B, 3)), "ph": rng.uniform(0, 2 * np.pi, (B, 3)),
         "nu0": rng.uniform(0.01, 0.03, B) if not sh else rng.uniform(0.004, 0.01, B), "off": rng.uniform(-0.3, 0.3, B)}
    hid = {"m": 1.0, "c": 0.0}
    if hidden:
        hid.update(hidden)
    for k, v in hid.items():
        p[k] = np.broadcast_to(np.asarray(v, float), (B,)).copy()
    return p


def burgers_u0(p, x):
    u = p["off"][:, None] + 0 * x[None]
    for k in range(3):
        u = u + p["a"][:, k, None] * np.sin(2 * np.pi * (k + 1) * x[None] + p["ph"][:, k, None]) / (k + 1)
    if "inc_w" in p:
        u = u + _inc1d(p, x, BURG_INC_L, periodic=True)
    return u


def _inc1d(p, x, L, periodic):
    d = x[None, None, :] - p["inc_x"][:, :, None]
    if periodic:
        d = d - np.round(d)
    return (p["inc_w"][:, :, None] * np.exp(-d ** 2 / (2 * L * L))).sum(1)


def burgers_solve(p, n, t_end=B_T_H):
    x = np.arange(n) / n; h = 1.0 / n
    u = burgers_u0(p, x)
    nu = (p["nu0"] * p["m"])[:, None]; c = p["c"][:, None]
    kd = p["k"][:, None] if "k" in p else 0.0                    # v2 hidden mechanism: linear damping
    umax = np.abs(u).max() + np.abs(c).max() + 1e-9
    dt = 0.4 * min(h / umax, h * h / (2 * float(nu.max())))
    steps = int(np.ceil(t_end / dt)); dt = t_end / steps
    for _ in range(steps):
        up = np.roll(u, -1, 1); um = np.roll(u, 1, 1)
        # local Lax-Friedrichs flux for 0.5 u^2 + c u
        fl = lambda a, b: 0.5 * (0.5 * a * a + c * a + 0.5 * b * b + c * b) - 0.5 * np.maximum(np.abs(a + c), np.abs(b + c)) * (b - a)
        F = fl(u, up); Fm = fl(um, u)
        u = u - dt / h * (F - Fm) + dt * nu * (up - 2 * u + um) / (h * h) - dt * kd * u
    xp = B_PROBES * n
    i0 = np.floor(xp).astype(int) % n; i1 = (i0 + 1) % n; t = xp - np.floor(xp)
    return u[:, i0] * (1 - t) + u[:, i1] * t, steps * n


def burgers_inputs(p, sensors_x):
    sv = burgers_u0(p, sensors_x)
    g = np.stack([p["nu0"] * 50, p["off"], np.abs(p["a"]).sum(1) / 3], 1)
    return sv, g


# ---------------------------------------------------------------- reaction-diffusion 1D (v2: third, held-out benchmark)
# Fisher-KPP with linear loss: u_t = D u_xx + r u (1 - u) - kl u on [0, 1], no-flux boundaries, explicit scheme.
# Observed: initial field at sensors, nominal diffusivity D0 and growth rate r0.  Hidden: growth-rate multiplier mr and a
# linear loss kl (e.g. an unmodelled harvesting / decay process).  QoI: u at 8 probes after t_H.
RD_T_H = 0.25
RD_PROBES = np.linspace(0.0625, 0.9375, 8)
RD_FINE = 128


def rd_draw(B, rng, regime="nominal", hidden=None):
    sh = regime == "shifted"
    p = {"a": rng.uniform(0.1, 0.8, (B, 3)), "x0": rng.uniform(0.1, 0.9, (B, 3)), "s0": rng.uniform(0.05, 0.12, (B, 3)),
         "b": rng.uniform(0.0, 0.1, B),
         "D0": rng.uniform(0.002, 0.01, B) if not sh else rng.uniform(0.01, 0.02, B),
         "r0": rng.uniform(1.0, 4.0, B) if not sh else rng.uniform(4.0, 7.0, B)}
    hid = {"mr": 1.0, "kl": 0.0}
    if hidden:
        hid.update(hidden)
    for k, v in hid.items():
        p[k] = np.broadcast_to(np.asarray(v, float), (B,)).copy()
    return p


def rd_u0(p, x):
    u = p["b"][:, None] + 0 * x[None]
    for k in range(3):
        u = u + p["a"][:, k, None] * np.exp(-(x[None] - p["x0"][:, k, None]) ** 2 / (2 * p["s0"][:, k, None] ** 2))
    if "inc_w" in p:
        u = u + _inc1d(p, x, RD_INC_L, periodic=False)
    return u


def rd_solve(p, n, t_end=RD_T_H):
    h = 1.0 / n
    x = (np.arange(n) + 0.5) * h
    u = rd_u0(p, x)
    Dd = p["D0"][:, None]; r = (p["r0"] * p["mr"])[:, None]; kl = p["kl"][:, None]
    dt = 0.4 * min(h * h / (2 * float(Dd.max())), 0.1 / (float(r.max()) + float(kl.max()) + 1e-9))
    steps = int(np.ceil(t_end / dt)); dt = t_end / steps
    for _ in range(steps):
        ue = np.concatenate([u[:, :1], u, u[:, -1:]], 1)            # no-flux (mirror) ghost cells
        lap = (ue[:, 2:] - 2 * u + ue[:, :-2]) / (h * h)
        u = u + dt * (Dd * lap + r * u * (1 - u) - kl * u)
    xp = RD_PROBES / h - 0.5
    i0 = np.clip(np.floor(xp).astype(int), 0, n - 2); t = xp - i0
    return u[:, i0] * (1 - t) + u[:, i0 + 1] * t, steps * n


def rd_inputs(p, sensors_x):
    sv = rd_u0({k: v for k, v in p.items() if not k.startswith("inc_")}, sensors_x)
    g = np.stack([p["D0"] * 100, p["r0"] / 4], 1)
    return sv, g
