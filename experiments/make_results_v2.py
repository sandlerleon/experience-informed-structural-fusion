"""Figures, tables and numbers of the second (v2) phase.
python experiments/make_results_v2.py -> manuscript/fig_v2_*.pdf/png, manuscript/tab_v2_*.tex, results/hypotheses_v2.json"""
import sys, os, json, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from eisf import analysis as A, data as D, pipeline as PL, experience2 as X2, perception as Pc

ROOT = D.ROOT
MS = os.path.join(ROOT, "manuscript")
RES = os.path.join(ROOT, "results")
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7})
SC = ["stationary", "abrupt", "gradual", "volatile"]
DRIFT = ["abrupt", "gradual", "volatile"]
KS = [10, 30, 100, 300, 1000, 3000, 10000]
KE = (300, 1000, 3000)
SYS = [("heat", "Heat"), ("burgers", "Burgers"), ("rd", "Reaction-diffusion")]
NUM = {}

FAMILIES = {"conf_paid": ["conf_paid"], "knn_recency": ["knn_recency"],
            "gp_local": ["gp_lt400_sfD", "gp_lt400_sfD3", "gp_lt2000_sfD", "gp_lt2000_sfD3"],
            "bocpd": ["bocpd_s0.01", "bocpd_s0.03", "bocpd_s0.1"], "adwin": ["adwin_s0.01", "adwin_s0.03", "adwin_s0.1"],
            "periodic2": ["periodic2_%d" % k for k in (5, 10, 20, 50, 100, 200)],
            "periodic": ["periodic_%d" % k for k in (10, 20, 50, 100)], "conf_dd": ["conf_dd_s0.01", "conf_dd_s0.03", "conf_dd_s0.1"],
            "conf": ["conf"]}
FIXED = ["always_act", "always_verify", "always_escalate"]
FAM_NAMES = {"conf_paid": "confidence gate, paid labels", "knn_recency": "recency-weighted kNN memory", "gp_local": "local spatio-temporal GP",
             "bocpd": "Bayesian online change-point", "adwin": "ADWIN", "periodic2": "periodic checks", "periodic": "periodic (v1)",
             "conf_dd": "Page-Hinkley (v1)", "conf": "confidence gate (v1)"}


def save(fig, name):
    fig.savefig(os.path.join(MS, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(MS, name + ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def mean(tab, sc, lab, k, key="J"):
    return float(A.vec(tab, sc, lab, k, key).mean())


def fam_best(tab, sc, k, fam):
    return min(FAMILIES[fam], key=lambda l: mean(tab, sc, l, k))


def best_v2_baseline(tab, sc, k):
    c = [fam_best(tab, sc, k, f) for f in FAMILIES] + FIXED
    return min(c, key=lambda l: mean(tab, sc, l, k))


def beats(tab, sc, k, a, b):
    m, lo, hi = A.paired(tab, sc, k, a, b)
    return hi < 0, (m, lo, hi)


def comparisons(tabs, a, b_fn, scen, systems=None):
    rows = []
    for kind, tab in tabs.items():
        if systems and kind not in systems:
            continue
        for sc in scen:
            for k in KE:
                b = b_fn(tab, sc, k)
                ok, c = beats(tab, sc, k, a, b)
                rows.append({"system": kind, "scenario": sc, "kappa": k, "vs": b, "diff": c, "ok": ok})
    return rows


def share(rows, system=None):
    rr = [r for r in rows if system is None or r["system"] == system]
    return sum(r["ok"] for r in rr), len(rr)


# ------------------------------------------------------------------ hypotheses H8-H11, H13, H15
def hypotheses(tabs):
    H = {}
    H["H8"] = comparisons(tabs, "ei2", lambda t, s, k: "ei2_noattr", SC)
    H["H9_fixed"] = comparisons(tabs, "ei2", lambda t, s, k: "ei2_fixed", SC)
    H["H9_rate"] = comparisons(tabs, "ei2", lambda t, s, k: "ei2_rate", SC)
    H["H10"] = comparisons(tabs, "ei2", lambda t, s, k: "ei", SC)
    H["H11"] = comparisons(tabs, "ei2", best_v2_baseline, SC)
    th = {"heat": tabs["heat"]}
    H["H13_100"] = comparisons(th, "ret_utility_c100", lambda t, s, k: "ret_fifo_c100", DRIFT)
    H["H13_200"] = comparisons(th, "ret_utility_c200", lambda t, s, k: "ret_fifo_c200", DRIFT)
    H["H15"] = comparisons(th, "ei2_cmb", lambda t, s, k: "ei2", SC)
    return H


# ------------------------------------------------------------------ calibration (H12) from traces
def calibration(kind):
    files = sorted(glob.glob(os.path.join(RES, "v2_traces", "%s_confirm2_*.npz" % kind)))
    out = {}
    for pref in ("ei2", "ei"):
        x = np.concatenate([np.load(f)[pref + "_E_act"] for f in files])
        y = np.concatenate([np.load(f)[pref + "_err_act"] for f in files])
        R = np.concatenate([np.load(f)[pref + "_R"] for f in files])
        m = np.isfinite(x) & np.isfinite(y)
        x, y, R = x[m], y[m], R[m]
        q = np.quantile(x, np.linspace(0, 1, 11))
        bx, by = [], []
        for lo, hi in zip(q[:-1], q[1:]):
            mm = (x >= lo) & (x <= hi)
            bx.append(float(x[mm].mean())); by.append(float(y[mm].mean()))
        rho = float(stats.spearmanr(bx, by).correlation)
        slope = float(np.polyfit(bx, by, 1)[0])
        qr = np.quantile(R, np.linspace(0, 1, 6))
        rr = []
        for lo, hi in zip(qr[:-1], qr[1:]):
            mm = (R >= lo) & (R <= hi)
            rr.append((float(R[mm].mean()), float(y[mm].mean()), float((y[mm] > 0.05).mean())))
        out[pref] = {"bx": bx, "by": by, "rho": rho, "slope": slope, "R_quintiles": rr,
                     "spearman_raw": float(stats.spearmanr(x, y).correlation),
                     "ok": bool(rho >= 0.8 and 0.5 <= slope <= 2.0)}
    return out


def fig_calib(cal):
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for ax, (kind, name) in zip(axs, SYS):
        for pref, col, lab in (("ei", "#1f77b4", "EI-SFP v1"), ("ei2", "#d62728", "EI-SFP v2")):
            c = cal[kind][pref]
            ax.plot(c["bx"], c["by"], "o-", color=col, ms=3, lw=1, label="%s ($\\rho$=%.2f, slope %.2f)" % (lab, c["rho"], c["slope"]))
        lim = max(max(cal[kind]["ei2"]["bx"] + cal[kind]["ei2"]["by"]), max(cal[kind]["ei"]["bx"] + cal[kind]["ei"]["by"])) * 1.08
        ax.plot([0, lim], [0, lim], "k:", lw=0.8); ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.set_xlabel("predicted error of acting"); ax.set_title(name)
        ax.legend(frameon=False, fontsize=5.5, loc="upper left")
    axs[0].set_ylabel("realized error of acting")
    fig.tight_layout(); save(fig, "fig_v2_calib")


# ------------------------------------------------------------------ cost curves
def fig_cost(tabs):
    fig, axs = plt.subplots(3, 4, figsize=(7.2, 5.2), sharex=True)
    show = [("always_escalate", "always measure", "#333333", "-."), ("conf", "confidence gate (v1)", "#1f77b4", ":"),
            ("bocpd*", "BOCPD*", "#ff7f0e", "-"), ("gp_local*", "local GP*", "#2ca02c", "-"), ("conf_paid", "paid-label gate", "#17becf", "-"),
            ("ei", "EI-SFP v1", "#9467bd", "--"), ("ei2", "EI-SFP v2", "#d62728", "-")]
    for r, (kind, name) in enumerate(SYS):
        tab = tabs[kind]
        for c, sc in enumerate(SC):
            ax = axs[r, c]
            orc = np.array([mean(tab, sc, "oracle", k) for k in KS])
            for lab, nm, col, ls in show:
                y = [mean(tab, sc, fam_best(tab, sc, k, lab[:-1]) if lab.endswith("*") else lab, k) for k in KS]
                ax.plot(KS, np.array(y) / orc, ls=ls, color=col, lw=1.4 if lab == "ei2" else 0.9, label=nm)
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.5, 30)
            ax.set_title("%s: %s" % (name, sc), fontsize=7)
            if c == 0:
                ax.set_ylabel("cost / hindsight")
            if r == 2:
                ax.set_xlabel(r"error price $\kappa$")
            ax.grid(alpha=0.25, which="both")
    axs[0, 0].legend(fontsize=5.3, loc="upper left", frameon=False)
    fig.tight_layout(); save(fig, "fig_v2_cost")


# ------------------------------------------------------------------ main table: J at kappa = 1000
def tab_main(tabs, k=1000):
    s = ("\\setlength{\\tabcolsep}{3pt}\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}llrrrrl}\n\\toprule\n"
         "System & Scenario & v1 gate & EI v1 & EI v2 & best baseline & v2 $-$ best [95\\% CI] \\\\\n\\midrule\n")
    for kind, name in SYS:
        tab = tabs[kind]
        for i, sc in enumerate(SC):
            bb = best_v2_baseline(tab, sc, k)
            m, lo, hi = A.paired(tab, sc, k, "ei2", bb)
            fam = next((f for f, L in FAMILIES.items() if bb in L), bb)
            s += "%s & %s & %.2f & %.2f & %.2f & %.2f (%s) & %+.2f [%+.2f, %+.2f]%s \\\\\n" % (
                name if i == 0 else "", sc, mean(tab, sc, "conf", k), mean(tab, sc, "ei", k), mean(tab, sc, "ei2", k), mean(tab, sc, bb, k),
                SHORT.get(fam, bb.replace("_", " ")), m, lo, hi, "$^{\\ast}$" if hi < 0 else ("$^{\\dagger}$" if lo > 0 else ""))
            NUM["main_%s_%s" % (kind, sc)] = {"conf": mean(tab, sc, "conf", k), "ei": mean(tab, sc, "ei", k), "ei2": mean(tab, sc, "ei2", k),
                                              "best": bb, "best_J": mean(tab, sc, bb, k), "diff": (m, lo, hi),
                                              "esc_ei2": mean(tab, sc, "ei2", k, "p_esc"), "esc_ei": mean(tab, sc, "ei", k, "p_esc")}
        if kind != "rd":
            s += "\\midrule\n"
    s += "\\botrule\n\\end{tabular*}\n"
    open(os.path.join(MS, "tab_v2_main.tex"), "w").write(s)


SHORT = {"conf_paid": "paid-label gate", "knn_recency": "recency kNN", "gp_local": "local GP", "bocpd": "BOCPD", "adwin": "ADWIN",
         "periodic2": "periodic", "periodic": "periodic (v1)", "conf_dd": "Page-Hinkley", "conf": "gate (v1)",
         "always_escalate": "always measure", "always_verify": "always simulate", "always_act": "always act"}

ABL = [("ei2", "EI-SFP v2 (full)"), ("ei2_noattr", "no attribution of surprise"),
       ("ei2_rate", "surprise-rate ageing (v1)"), ("ei2_fixed", "fixed hazard 1/400"), ("ei2_nojump", "no evidence atom"),
       ("ei2_nohazard", "no ageing ($R=F$)"), ("ei2_nofloor", "no dispersion floor"),
       ("ei2_noperc", "no perception"), ("ei2_cmb", "+ orient./compos. channels"), ("ei", "EI-SFP v1")]


def tab_ablation(tabs, k=1000):
    s = ("\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lrrrr}\n\\toprule\n"
         "Variant & stationary & abrupt & gradual & volatile \\\\\n")
    for kind, sysname in SYS:
        tab = tabs[kind]
        s += "\\midrule\n\\multicolumn{5}{l}{\\emph{%s}} \\\\\n" % sysname
        for lab, name in ABL:
            if lab == "ei2_cmb" and kind != "heat":
                continue
            cells = []
            for sc in SC:
                if lab == "ei2":
                    cells.append("%.2f" % mean(tab, sc, "ei2", k)); continue
                m, lo, hi = A.paired(tab, sc, k, lab, "ei2")
                cells.append("%+.2f%s" % (m, "$^{\\ast}$" if (lo > 0 or hi < 0) else ""))
            s += name + " & " + " & ".join(cells) + " \\\\\n"
    s += "\\botrule\n\\end{tabular*}\n"
    open(os.path.join(MS, "tab_v2_ablation.tex"), "w").write(s)


# ------------------------------------------------------------------ retention
def tab_retention(tab):
    s = ("\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lrrrr}\n\\toprule\nCapacity & FIFO & random & diversity & utility \\\\\n\\midrule\n")
    out = {}
    for c in (50, 100, 200):
        cells = []
        for r in ("fifo", "random", "diversity", "utility"):
            v = np.mean([mean(tab, sc, "ret_%s_c%d" % (r, c), 1000) for sc in DRIFT])
            out[(r, c)] = v; cells.append("%.2f" % v)
        s += "%d & %s \\\\\n" % (c, " & ".join(cells))
    s += "800 (default) & %.2f & & & \\\\\n" % np.mean([mean(tab, sc, "ei2", 1000) for sc in DRIFT])
    s += "\\botrule\n\\end{tabular*}\n"
    open(os.path.join(MS, "tab_v2_retention.tex"), "w").write(s)
    NUM["retention"] = {"%s_%d" % k: v for k, v in out.items()}


# ------------------------------------------------------------------ detectability (all channels)
def detectability(kind):
    d = D.training_set(kind)
    ch = PL.channels2(kind)
    mem = PL.ensemble(kind)
    St, Gt = d["test_S"], d["test_G"]
    Sf, lab = Pc.inject(St, np.random.default_rng(3), p=0.5, S_pool=d["train_S"])
    sc = {"F": ch.feature(Sf, Gt), "C": ch.context(Sf, Gt), "P": ch.composition(Sf, Gt)}
    if ch.xy is not None:
        sc["O"] = ch.orientation(Sf, Gt)
    pv = ch.pvalues_all(Sf, Gt); sc["CMB"] = 1 - pv["CMB"]
    shift = {"F": ch.feature(d["shift_S"], d["shift_G"]), "C": ch.context(d["shift_S"], d["shift_G"]), "P": ch.composition(d["shift_S"], d["shift_G"])}
    if ch.xy is not None:
        shift["O"] = ch.orientation(d["shift_S"], d["shift_G"])
    shift["CMB"] = 1 - ch.pvalues_all(d["shift_S"], d["shift_G"])["CMB"]
    clean = lab == 0
    rows = {}
    for kk, nm in ((1, "swap"), (2, "stuck"), (3, "offset")):
        m = lab == kk
        rows[nm] = {c: Pc.auroc(v[m], v[clean]) for c, v in sc.items()}
    rows["unfamiliar"] = {c: Pc.auroc(shift[c], sc[c][clean]) for c in sc}
    return rows


def tab_detect(rows):
    cols = [("F", "feature"), ("C", "context"), ("O", "orient."), ("P", "compos."), ("CMB", "combined")]
    s = ("\\setlength{\\tabcolsep}{2.5pt}\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}llrrrrr}\n\\toprule\nSystem & Change & "
         + " & ".join(n for _, n in cols) + " \\\\\n\\midrule\n")
    for kind, name in SYS:
        for i, ch in enumerate(("swap", "stuck", "offset", "unfamiliar")):
            r = rows[kind][ch]
            s += "%s & %s & %s \\\\\n" % (name if i == 0 else "", ch, " & ".join("%.2f" % r[c] if c in r else "--" for c, _ in cols))
        if kind != "rd":
            s += "\\midrule\n"
    s += "\\botrule\n\\end{tabular*}\n"
    open(os.path.join(MS, "tab_v2_detect.tex"), "w").write(s)


# ------------------------------------------------------------------ memory causality (H14)
def memory_causality():
    f = os.path.join(RES, "v2_memory_causality.json")
    if not os.path.exists(f):
        return None
    R = json.load(open(f))
    seeds = sorted(R)
    conds = ["fresh", "A", "B", "A_swap_full", "B_swap_full", "A_swap_mem", "B_swap_mem", "A_delete", "B_delete", "A_shuffle", "B_shuffle", "A_reverse", "B_reverse"]
    agg = {c: {k: (float(np.mean([R[s][c][k] for s in seeds])), float(np.std([R[s][c][k] for s in seeds], ddof=1)))
               for k in ("p_esc", "p_act", "R", "E_act", "J_nominal", "J_B_world")} for c in conds}

    def pt(a, b, key="p_esc"):
        x = np.array([R[s][a][key] - R[s][b][key] for s in seeds])
        h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        return float(x.mean()), float(x.mean() - h), float(x.mean() + h)
    a_ = pt("B", "A"); b1 = pt("A_swap_full", "B_swap_full")
    ok_a = a_[1] > 0
    ok_b = b1[1] > 0                                  # after the swap, A (holding B's experience) escalates more than B
    dA = pt("A_delete", "fresh"); dB = pt("B_delete", "fresh")
    ok_c = all(abs(v) <= 0.05 for v in (dA[1], dA[2], dB[1], dB[2]))
    names = {"fresh": "fresh (deployment) machine", "A": "A: stable history", "B": "B: volatile history", "A_swap_full": "A with B's experience",
             "B_swap_full": "B with A's experience", "A_swap_mem": "A with B's memories only", "B_swap_mem": "B with A's memories only",
             "A_delete": "A, experience deleted", "B_delete": "B, experience deleted", "A_shuffle": "A, times randomized",
             "B_shuffle": "B, times randomized", "A_reverse": "A, history reversed", "B_reverse": "B, history reversed"}
    s = ("\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lrrrrr}\n\\toprule\nMachine (identical probes) & escalate & act & mean $R$ & $J$, nominal world & $J$, B's world \\\\\n\\midrule\n")
    for c in conds:
        g = agg[c]
        s += "%s & %.2f & %.2f & %.2f & %.1f & %.1f \\\\\n" % (names[c], g["p_esc"][0], g["p_act"][0], g["R"][0], g["J_nominal"][0], g["J_B_world"][0])
        if c in ("B", "B_swap_mem", "B_delete"):
            s += "\\midrule\n"
    s += "\\botrule\n\\end{tabular*}\n"
    open(os.path.join(MS, "tab_v2_memory.tex"), "w").write(s)
    out = {"agg": agg, "B_minus_A": a_, "swapA_minus_swapB": b1, "delA_minus_fresh": dA, "delB_minus_fresh": dB,
           "ok": {"a": ok_a, "b": ok_b, "c": ok_c}, "supported": ok_a and ok_b and ok_c,
           "J_world": {"A_nom_minus_B_nom": pt("A", "B", "J_nominal"), "B_Bw_minus_A_Bw": pt("B", "A", "J_B_world")}}
    NUM["memory"] = out
    return out


# ------------------------------------------------------------------ scaling
def scaling(tabs):
    f = os.path.join(RES, "v2_scaling.json")
    if not os.path.exists(f):
        return None
    S = json.load(open(f))
    th = tabs["heat"]
    pa = np.mean([mean(th, sc, "ei2", 1000, "p_act") for sc in SC]); pv = np.mean([mean(th, sc, "ei2", 1000, "p_ver") for sc in SC])
    pe = np.mean([mean(th, sc, "ei2", 1000, "p_esc") for sc in SC])
    s = ("\\setlength{\\tabcolsep}{3pt}\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}rrrrrrr}\n\\toprule\n"
         "Grid & sim.\\ run (s) & discr.\\ error & act/sim. & EI v2 (s) & always sim.\\ (s) & $J$, measured $c_\\mathrm{act}$ \\\\\n\\midrule\n")
    rows = {}
    for n in S["grids"]:
        ts = S["t_sim"][str(n)]
        tact = S["t_sur_single"] + S["t_perc_single"]
        ei_s = 2000 * (pa * tact + (pv + pe) * ts + S["t_ctrl"])
        av = 2000 * ts
        Jm = np.mean([r["J"] for r in S["J_cact"][str(n)]["runs"]])
        rows[n] = {"t_sim": ts, "disc": S["disc_err"][str(n)], "ratio": tact / ts, "ei_s": ei_s, "av_s": av, "J": Jm}
        s += "$%d\\times%d$ & %.3g & %.1e & %.1e & %.0f & %.0f & %.2f \\\\\n" % (n, n, ts, S["disc_err"][str(n)], tact / ts, ei_s, av, Jm)
    s += "\\botrule\n\\end{tabular*}\n"
    open(os.path.join(MS, "tab_v2_scaling.tex"), "w").write(s)
    NUM["scaling"] = {"rows": rows, "t_sur": S["t_sur_single"], "t_perc": S["t_perc_single"], "t_ctrl": S["t_ctrl"], "t_train": S["t_train_member"],
                      "t_gen31": S["t_gen_per_sample_31_batched"], "e2e": S["e2e"], "p": (pa, pv, pe)}
    return rows


# ------------------------------------------------------------------ v1 under direct assimilation
def dsim_v1():
    out = {}
    s = ("\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}llrrrr}\n\\toprule\nSystem & Scenario & EI v1 (approx.) & EI v1 (direct) & gate (approx.) & gate (direct) \\\\\n\\midrule\n")
    for kind, name in SYS[:2]:
        f = os.path.join(RES, "v2_dsim_v1_%s.json" % kind)
        if not os.path.exists(f):
            continue
        _, td = A.load(f)
        _, to = A.load(os.path.join(RES, "confirm_%s.json" % kind))
        ag = json.load(open(f))["agreement"]
        out[kind] = {"corr": float(np.mean([a[2]["corr"] for a in ag])), "mae_diff": float(np.mean([a[2]["mae_diff"] for a in ag])),
                     "mae_approx": float(np.mean([a[2]["mae_approx"] for a in ag])), "mae_direct": float(np.mean([a[2]["mae_direct"] for a in ag]))}
        for i, sc in enumerate(SC):
            v = (mean(to, sc, "ei", 1000), mean(td, sc, "ei", 1000), mean(to, sc, "conf", 1000), mean(td, sc, "conf", 1000))
            out[kind][sc] = v
            s += "%s & %s & %.2f & %.2f & %.2f & %.2f \\\\\n" % (name if i == 0 else "", sc, *v)
        # the ablations that change memory dynamics were not re-run here; only H2 (vs confidence gate), H4 and H7 are re-checked
        H = {"H2_conf": [], "H4": [], "H7": []}
        for sc in SC:
            for k in KE:
                if sc != "stationary":
                    H["H2_conf"].append(A.lower(td, sc, k, "ei", "conf")[0])
                H["H4"].append(A.lower(td, sc, k, "ei", A.best_baseline(td, sc, k))[0])
                H["H7"].append(A.lower(td, sc, k, "ei", "ei_feature_only")[0] and A.lower(td, sc, k, "ei", "ei_no_perception")[0])
        out[kind]["H"] = {h: [int(sum(v)), len(v)] for h, v in H.items()}
        if kind == "heat":
            s += "\\midrule\n"
    s += "\\botrule\n\\end{tabular*}\n"
    open(os.path.join(MS, "tab_v2_dsim.tex"), "w").write(s)
    NUM["dsim_v1"] = out
    return out


# ------------------------------------------------------------------ quadrants (familiar/unfamiliar x unchanged/changed)
def quad(tabs, k=1000):
    out = {}
    for kind, _ in SYS:
        tab = tabs[kind]
        for lab in ("conf", "ei", "ei2", "ei2_noattr"):
            for q in ("FS", "FC", "US", "UC"):
                pa, er, n = [], [], []
                for sc in DRIFT:
                    for sd, s in tab[(sc, lab, k)].items():
                        if "q_" + q in s:
                            pa.append(s["q_" + q]["p_esc"]); er.append(s["q_" + q]["err"]); n.append(s["q_" + q]["n"])
                out["%s_%s_%s" % (kind, lab, q)] = (float(np.average(pa, weights=n)), float(np.average(er, weights=n)))
        # stationary false alarms: escalation share for unfamiliar-but-unchanged inputs in the stationary scenario
        for lab in ("ei", "ei2", "ei2_noattr"):
            vals = [s["q_US"]["p_esc"] for sd, s in tab[("stationary", lab, k)].items() if "q_US" in s]
            out["%s_%s_stat_US_esc" % (kind, lab)] = float(np.mean(vals)) if vals else None
    NUM["quad"] = out
    return out


def hyp_table(H, cal, mem, e1):
    rows = []
    def fmt_sys(rr):
        return ", ".join("%s %d/%d" % (n[:4] if n != "Reaction-diffusion" else "RD", *share(rr, k)) for k, n in SYS if share(rr, k)[1])
    def sup(rr):
        a, b = share(rr); return a == b
    rows.append(("H8", "Source attribution of surprise beats surrogate-referenced surprise", fmt_sys(H["H8"]), sup(H["H8"])))
    h9 = H["H9_fixed"] + H["H9_rate"]
    rows.append(("H9", "Statistical hazard beats fixed and surprise-rate ageing", "fixed: %s; rate: %s" % (fmt_sys(H["H9_fixed"]), fmt_sys(H["H9_rate"])), sup(h9)))
    rows.append(("H10", "EI-SFP v2 beats v1", fmt_sys(H["H10"]), sup(H["H10"])))
    rows.append(("H11", "EI-SFP v2 beats the best of nine baseline families", fmt_sys(H["H11"]), sup(H["H11"])))
    okc = all(cal[k]["ei2"]["ok"] for k, _ in SYS)
    rows.append(("H12", "Predicted error of acting is calibrated", "; ".join("%s $\\rho$=%.2f, slope %.2f" % (n[:4] if n != "Reaction-diffusion" else "RD", cal[k]["ei2"]["rho"], cal[k]["ei2"]["slope"]) for k, n in SYS), okc))
    h13 = H["H13_100"] + H["H13_200"]
    rows.append(("H13", "Utility retention beats FIFO at capacity 100 and 200 (heat)", "%d/%d" % share(h13), sup(h13)))
    if mem:
        rows.append(("H14", "Verified experience causally changes decisions", "(a) %s, (b) %s, (c) %s" % tuple("yes" if mem["ok"][x] else "no" for x in "abc"), mem["supported"]))
    rows.append(("H15", "Orientation and composition channels improve perception (heat)", "%d/%d" % share(H["H15"]), sup(H["H15"])))
    if e1:
        rows.append(("H16", "One-pass fusion non-inferior to the matched network (margin 5\\%)", "ratio %.3f, upper bound %.3f" % (e1["ratio_mean"], e1["ratio_upper95"]), e1["noninferior"]))
    RR = r">{\raggedright\arraybackslash}"
    s = ("\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}" + RR + "p{0.6cm}" + RR + "p{4.4cm}" + RR + "p{4.3cm}" + RR + "p{1.7cm}}\n"
         "\\toprule\n & Hypothesis & Comparisons that held & Verdict \\\\\n\\midrule\n")
    for k, t, c, ok in rows:
        s += "%s & %s & %s & %s \\\\\n" % (k, t, c, "supported" if ok else "\\textbf{not supported}")
    s += "\\botrule\n\\end{tabular*}\n"
    open(os.path.join(MS, "tab_v2_hyp.tex"), "w").write(s)
    return rows

# ------------------------------------------------------------------ post hoc: decision regime against kappa, and what it means for compute
def regime(tabs):
    sj = json.load(open(os.path.join(RES, "v2_scaling.json")))
    t_fast = sj["t_sur_single"] + sj["t_perc_single"]; t_ctrl = sj["t_ctrl"]
    out = {}
    s = (r"\setlength{\tabcolsep}{3pt}\begin{tabular*}{\textwidth}{@{\extracolsep\fill}rrrrrrrrrr}" "\n" r"\toprule" "\n"
         r" & \multicolumn{3}{c}{Heat} & \multicolumn{3}{c}{Burgers} & \multicolumn{3}{c}{Reaction-diffusion} \\" "\n"
         r"\cmidrule{2-4}\cmidrule{5-7}\cmidrule{8-10}" "\n"
         r"$\kappa$ & act & verify & check & act & verify & check & act & verify & check \\" "\n" r"\midrule" "\n")
    for k in KS:
        row = []
        for kind, _ in SYS:
            v = [x for sc in SC for x in tabs[kind][(sc, "ei2", k)].values()]
            pa, pv, pe = (float(np.mean([x[q] for x in v])) for q in ("p_act", "p_ver", "p_esc"))
            out["%s_%d" % (kind, k)] = (pa, pv, pe)
            row += [pa, pv, pe]
        s += "{:,}".format(k) + " & " + " & ".join("%.2f" % x for x in row) + r" \\" + "\n"
    s += r"\botrule" + "\n" + r"\end{tabular*}" + "\n"
    open(os.path.join(MS, "tab_v2_regime.tex"), "w").write(s)
    # predicted wall-clock per episode relative to always simulating (heat, scenarios pooled)
    rel = {}
    for k in KS:
        pa = out["heat_%d" % k][0]
        for n in ("31", "127", "255"):
            ts = sj["t_sim"][n]
            rel["%d_%s" % (k, n)] = ((1 - pa) * ts + pa * t_fast + t_ctrl) / ts
    out["rel_compute"] = rel
    NUM["regime"] = out
    return out


# ------------------------------------------------------------------ timeline (heat, abrupt, seed 200)
def fig_timeline(kind="heat", sd=200, k=1000):
    mem = PL.ensemble(kind); cal = PL.calibration(kind, mem)
    ctx = PL.context2(kind, "abrupt", sd, mem, cal, 50_000 + sd * 13 + sorted(D.SCENARIOS).index("abrupt"), mech="v2")
    a, e, c, tr = X2.run2(ctx, "ei2", k, seed=sd, trace=1)
    t = np.arange(len(e)); st = ctx.st
    fig, axs = plt.subplots(3, 1, figsize=(7.2, 4.4), sharex=True)
    for cp in st["cps"]:
        for ax in axs:
            ax.axvline(cp, color="#bbbbbb", lw=0.6, zorder=0)
    sm = lambda x, w=25: np.convolve(x, np.ones(w), mode="same") / np.convolve(np.ones(len(x)), np.ones(w), mode="same")   # edge-corrected mean
    axs[0].plot(t, sm(np.abs(st["y_sim"] - st["y_true"]).mean(1)), color="k", lw=0.9, label="simulator error (hidden change)")
    axs[0].plot(t, sm(e), color="#d62728", lw=0.9, label="EI-SFP v2 error")
    axs[0].set_ylabel("error (25-ep. mean)"); axs[0].legend(frameon=False, fontsize=6, ncol=2, loc="upper left"); axs[0].set_ylim(0, None)
    axs[1].plot(t, sm(tr["F"], 15), color="#2ca02c", lw=0.9, label="familiarity $F_t$")
    axs[1].plot(t, sm(tr["R"], 15), color="#d62728", lw=0.9, label="reliability $R_t$")
    axs[1].set_ylabel("score"); axs[1].legend(frameon=False, fontsize=6, ncol=2, loc="lower left"); axs[1].set_ylim(0, 1.05)
    axs[2].plot(t, tr["lam"] * 1000, color="#9467bd", lw=0.9, label=r"hazard estimate $\hat\lambda_t$ ($\times10^{3}$)")
    esc = np.where(a % 10 == 2)[0]
    axs[2].plot(esc, np.full(len(esc), -0.5), "|", color="#d62728", ms=5, label="attributed checks")
    axs[2].set_ylabel(r"$\hat\lambda_t\times10^3$"); axs[2].set_xlabel("episode"); axs[2].legend(frameon=False, fontsize=6, ncol=2, loc="upper left")
    fig.tight_layout(); save(fig, "fig_v2_timeline")


if __name__ == "__main__":
    tabs = {}
    for kind, _ in SYS:
        _, tabs[kind] = A.load(os.path.join(RES, "v2_confirm_%s.json" % kind))
    A.seeds_of = lambda tab, sc: sorted(tab[(sc, "ei2", 1000)].keys())
    H = hypotheses(tabs)
    cal = {kind: calibration(kind) for kind, _ in SYS}
    NUM["calib"] = {k: {p: {kk: v for kk, v in c[p].items() if kk not in ("bx", "by")} for p in c} for k, c in cal.items()}
    fig_calib(cal); fig_cost(tabs); tab_main(tabs); tab_ablation(tabs); tab_retention(tabs["heat"])
    tab_detect({kind: detectability(kind) for kind, _ in SYS})
    mem = memory_causality()
    e1 = json.load(open(os.path.join(RES, "v2_e1_noninf_heat.json"))) if os.path.exists(os.path.join(RES, "v2_e1_noninf_heat.json")) else None
    if e1:
        e1 = {k: v for k, v in e1.items() if k != "runs"}
    scaling(tabs); dsim_v1(); quad(tabs); regime(tabs)
    rows = hyp_table(H, cal, mem, e1)
    fig_timeline()
    NUM["H"] = {k: {"share": share(v), "by_system": {s: share(v, s) for s, _ in SYS}} for k, v in H.items()}
    NUM["H_rows"] = {k: v for k, v in H.items()}
    NUM["e1"] = e1
    json.dump({"rows": rows, "NUM": NUM}, open(os.path.join(RES, "hypotheses_v2.json"), "w"), indent=1, default=str)
    for r in rows:
        print(r)
    print("done")
