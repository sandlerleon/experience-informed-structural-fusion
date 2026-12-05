# -*- coding: utf-8 -*-
"""Aggregation of stream runs: per-(scenario, kappa) means, paired seed-level differences with t intervals, and the
hypothesis decisions defined in PREREGISTRATION.md."""
import json
from collections import defaultdict

import numpy as np
from scipy import stats

FIXED = ("always_act", "always_verify", "always_escalate")
BASELINE_FAMILIES = {"conf": ["conf"], "conf_dd": ["conf_dd_s0.01", "conf_dd_s0.03", "conf_dd_s0.1"],
                     "periodic": ["periodic_10", "periodic_20", "periodic_50", "periodic_100"]}


def load(path):
    d = json.load(open(path))
    tab = defaultdict(dict)                    # (scenario, label, kappa) -> {seed: summary}
    for r in d["runs"]:
        tab[(r["scenario"], r["label"], r["kappa"])][r["seed"]] = r["s"]
    return d["meta"], tab


def seeds_of(tab, sc):
    return sorted(tab[(sc, "ei", 1000)].keys())


def vec(tab, sc, label, k, key="J"):
    s = tab[(sc, label, k)]
    return np.array([s[sd][key] for sd in sorted(s)])


def family_best(tab, sc, k, labels):
    """Best member of a baseline family at (scenario, kappa), chosen on the mean over seeds (generous to the baseline)."""
    return min(labels, key=lambda l: vec(tab, sc, l, k).mean())


def best_baseline(tab, sc, k, include_fixed=True):
    cands = [family_best(tab, sc, k, v) for v in BASELINE_FAMILIES.values()]
    if include_fixed:
        cands += list(FIXED)
    return min(cands, key=lambda l: vec(tab, sc, l, k).mean())


def paired(tab, sc, k, a, b, key="J"):
    """Mean of a - b over seeds with a 95% t interval (paired by seed)."""
    x = vec(tab, sc, a, k, key) - vec(tab, sc, b, k, key)
    m = float(x.mean())
    if len(x) < 2 or x.std() == 0:
        return m, m, m
    h = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return m, m - h, m + h


def lower(tab, sc, k, a, b):
    m, lo, hi = paired(tab, sc, k, a, b)
    return hi < 0, (m, lo, hi)


def hypothesis_table(tab, kappas_eval=(300, 1000, 3000), drifting=("abrupt", "gradual", "volatile")):
    H = {}
    # H2: experience reliability beats confidence-only gating and the no-decay ablation under drift
    rows = []
    for sc in drifting:
        for k in kappas_eval:
            ok1, c1 = lower(tab, sc, k, "ei", "conf")
            ok2, c2 = lower(tab, sc, k, "ei", "ei_no_decay")
            rows.append({"scenario": sc, "kappa": k, "vs_conf": c1, "vs_no_decay": c2, "ok": ok1 and ok2})
    H["H2"] = {"rows": rows, "supported": all(r["ok"] for r in rows)}
    # H3: online change-rate estimation beats a fixed rate
    rows = []
    for sc in drifting + ("stationary",):
        for k in kappas_eval:
            ok, c = lower(tab, sc, k, "ei", "ei_fixed_lam")
            rows.append({"scenario": sc, "kappa": k, "vs_fixed": c, "ok": ok})
    H["H3"] = {"rows": rows, "supported": all(r["ok"] for r in rows), "share": float(np.mean([r["ok"] for r in rows]))}
    # H4: selective action beats every fixed policy and the best tuned baseline
    rows = []
    for sc in ("stationary",) + drifting:
        for k in kappas_eval:
            bb = best_baseline(tab, sc, k)
            ok, c = lower(tab, sc, k, "ei", bb)
            rows.append({"scenario": sc, "kappa": k, "best_baseline": bb, "diff": c, "ok": ok})
    H["H4"] = {"rows": rows, "supported": all(r["ok"] for r in rows), "share": float(np.mean([r["ok"] for r in rows]))}
    # H5: verified experience beats self-reinforcement
    rows = []
    for sc in drifting:
        for k in kappas_eval:
            ok, c = lower(tab, sc, k, "ei", "self")
            rows.append({"scenario": sc, "kappa": k, "vs_self": c, "ok": ok})
    H["H5"] = {"rows": rows, "supported": all(r["ok"] for r in rows)}
    # H7: contextual perception + re-acquisition beats feature-only perception and no perception
    rows = []
    for sc in ("stationary",) + drifting:
        for k in kappas_eval:
            ok1, c1 = lower(tab, sc, k, "ei", "ei_feature_only")
            ok2, c2 = lower(tab, sc, k, "ei", "ei_no_perception")
            rows.append({"scenario": sc, "kappa": k, "vs_feature_only": c1, "vs_no_perception": c2, "ok": ok1 and ok2})
    H["H7"] = {"rows": rows, "supported": all(r["ok"] for r in rows), "share": float(np.mean([r["ok"] for r in rows]))}
    return H


def mean_table(tab, labels, scenarios, kappas, key="J"):
    return {(sc, l, k): float(vec(tab, sc, l, k, key).mean()) for sc in scenarios for l in labels for k in kappas}
