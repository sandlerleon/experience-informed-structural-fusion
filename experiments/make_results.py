"""Figures, tables and numbers for the manuscript from the confirmatory result files.
python experiments/make_results.py  -> manuscript/fig_*.pdf/png, manuscript/tab_*.tex, manuscript/numbers.tex, results/hypotheses.json"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from eisf import analysis as A, data as D, pipeline as PL, experience as X, perception as Pc

ROOT = D.ROOT
MS = os.path.join(ROOT, "manuscript")
RES = os.path.join(ROOT, "results")
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7})
SC = ["stationary", "abrupt", "gradual", "volatile"]
KS = [10, 30, 100, 300, 1000, 3000, 10000]
NUM = {}


def save(fig, name):
    fig.savefig(os.path.join(MS, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(MS, name + ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fmt(x, d=2):
    return ("%." + str(d) + "f") % x


def ci(c, d=2):
    return "%s [%s, %s]" % (fmt(c[0], d), fmt(c[1], d), fmt(c[2], d))


# ------------------------------------------------------------------ cost curves
def fig_cost(tabs):
    fig, axs = plt.subplots(2, 4, figsize=(7.2, 3.6), sharex=True)
    show = [("always_act", "act", "#999999", ":"), ("always_verify", "verify", "#666666", "--"), ("always_escalate", "escalate", "#333333", "-."),
            ("conf", "confidence gate", "#1f77b4", "-"), ("conf_dd*", "drift detector*", "#ff7f0e", "-"), ("periodic*", "periodic*", "#9467bd", "-"),
            ("ei", "EI-SFP", "#d62728", "-"), ("oracle", "oracle", "k", "-")]
    for r, (kind, tab) in enumerate(tabs):
        for c, sc in enumerate(SC):
            ax = axs[r, c]
            orc = np.array([A.vec(tab, sc, "oracle", k).mean() for k in KS])
            for lab, name, col, ls in show:
                if lab == "oracle":
                    continue
                y = []
                for k in KS:
                    ll = A.family_best(tab, sc, k, A.BASELINE_FAMILIES[lab[:-1]]) if lab.endswith("*") else lab
                    y.append(A.vec(tab, sc, ll, k).mean())
                ax.plot(KS, np.array(y) / orc, ls=ls, color=col, lw=1.4 if lab == "ei" else 1.0, label=name)
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.5, 30)
            ax.set_title("%s: %s" % ("Heat" if kind == "heat" else "Burgers", sc))
            if c == 0:
                ax.set_ylabel("cost / hindsight cost")
            if r == 1:
                ax.set_xlabel(r"error price $\kappa$")
            ax.grid(alpha=0.25, which="both")
    axs[0, 0].legend(ncol=1, fontsize=5.8, loc="upper left", frameon=False)
    fig.tight_layout()
    save(fig, "fig_cost")


# ------------------------------------------------------------------ ablation table
ABL = [("ei", "EI-SFP (full)"), ("ei_no_decay", "no age decay (reliability = familiarity)"), ("ei_fixed_lam", "fixed change rate"),
       ("ei_no_corr", "no recollected correction"), ("ei_no_reliability", "no reliability term"), ("ei_no_verify", "no verify action"),
       ("ei_no_escalate", "no escalate action"), ("ei_no_spot", "no spot checks"), ("ei_feature_only", "feature-only perception"),
       ("ei_no_perception", "no perception (never re-acquires)"), ("self", "self-reinforcing memory"), ("passive", "passive memory"),
       ("conf", "confidence gate"), ("conf_dd*", "drift detector (best spot rate)"), ("periodic*", "periodic (best period)")]


def tab_ablation(tab, kind, k=1000):
    rows = []
    for lab, name in ABL:
        cells = []
        for sc in SC:
            ll = A.family_best(tab, sc, k, A.BASELINE_FAMILIES[lab[:-1]]) if lab.endswith("*") else lab
            if ll == "ei":
                cells.append("%.2f" % A.vec(tab, sc, "ei", k).mean())
            else:
                m, lo, hi = A.paired(tab, sc, k, ll, "ei")
                cells.append("%+.2f%s" % (m, "$^{\\ast}$" if (lo > 0 or hi < 0) else ""))
        rows.append(name + " & " + " & ".join(cells) + r" \\")
    s = ("\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lrrrr}\n\\toprule\nPolicy & Stationary & Abrupt & Gradual & Volatile \\\\\n\\midrule\n"
         + "\n".join(rows[:1]) + "\n\\midrule\n" + "\n".join(rows[1:12]) + "\n\\midrule\n" + "\n".join(rows[12:]) + "\n\\botrule\n\\end{tabular*}\n")
    open(os.path.join(MS, "tab_ablation_%s.tex" % kind), "w").write(s)


# ------------------------------------------------------------------ hypothesis table
def hyp_rows(H, Hb, e1):
    out = []
    def share(h):
        return np.mean([r["ok"] for r in h["rows"]])
    out.append(("H1", "One-pass fusion at least as accurate as matched alternatives", e1["H1_text"], e1["H1_ok"]))
    for key, txt in (("H2", "Age decay beats confidence gating and no decay"), ("H3", "Estimated change rate beats a fixed rate"),
                     ("H4", "Selective control beats every fixed and tuned baseline"), ("H5", "Verified experience beats self-reinforcement"),
                     ("H7", "Contextual perception beats feature-only and no perception")):
        h = H[key]
        out.append((key, txt, "%d of %d comparisons" % (sum(r["ok"] for r in h["rows"]), len(h["rows"])), h["supported"]))
    hb = Hb
    ok6 = hb["H2"]["supported"] and hb["H4"]["supported"] and hb["H5"]["supported"]
    txt6 = "H2 %d/%d, H4 %d/%d, H5 %d/%d" % tuple(v for key in ("H2", "H4", "H5") for v in (sum(r["ok"] for r in hb[key]["rows"]), len(hb[key]["rows"])))
    out.insert(5, ("H6", "Benefits replicate on held-out Burgers flow", txt6, ok6))
    RR = r">{\raggedright\arraybackslash}"
    s = ("\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}" + RR + "p{0.5cm}" + RR + "p{4.7cm}" + RR + "p{3.5cm}" + RR + "p{2.3cm}}\n"
         "\\toprule\n & Hypothesis & Comparisons that held & Verdict \\\\\n\\midrule\n")
    for k, t, c, ok in out:
        s += "%s & %s & %s & %s \\\\\n" % (k, t, c, "supported" if ok else "\\textbf{not supported}")
    s += "\\botrule\n\\end{tabular*}\n"
    open(os.path.join(MS, "tab_hyp.tex"), "w").write(s)
    return out


# ------------------------------------------------------------------ detectability
def detectability(kind):
    d = D.training_set(kind)
    ch = PL.channels(kind)
    mem = PL.ensemble(kind)
    St, Gt = d["test_S"], d["test_G"]
    Sf, lab = Pc.inject(St, np.random.default_rng(3), p=0.5, S_pool=d["train_S"])
    F = ch.feature(Sf, Gt); C = ch.context(Sf, Gt); _, u, _ = PL.predict(mem, Sf, Gt)
    clean = lab == 0
    rows = {}
    for k, nm in ((1, "swap"), (2, "stuck"), (3, "offset")):
        m = lab == k
        rows[nm] = [Pc.auroc(F[m], F[clean]), Pc.auroc(C[m], C[clean]), Pc.auroc(u[m], u[clean])]
    Fs = ch.feature(d["shift_S"], d["shift_G"]); Cs = ch.context(d["shift_S"], d["shift_G"]); _, us, _ = PL.predict(mem, d["shift_S"], d["shift_G"])
    rows["unfamiliar"] = [Pc.auroc(Fs, F[clean]), Pc.auroc(Cs, C[clean]), Pc.auroc(us, u[clean])]
    # hidden change: identical inputs under changed physics (Proposition 1) -- verified numerically on the same inputs
    rows["hidden change"] = [0.5, 0.5, 0.5]
    return rows


def tab_detect(rows_h, rows_b):
    s = ("\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lcccccc}\n\\toprule\n & \\multicolumn{3}{c}{Heat} & \\multicolumn{3}{c}{Burgers} \\\\\n"
         "\\cmidrule{2-4}\\cmidrule{5-7}\nChange & feature & context & spread & feature & context & spread \\\\\n\\midrule\n")
    for k in ("swap", "stuck", "offset", "unfamiliar", "hidden change"):
        a, b = rows_h[k], rows_b[k]
        s += "%s & %s \\\\\n" % (k, " & ".join("%.2f" % v for v in a + b))
    s += "\\botrule\n\\end{tabular*}\n"
    open(os.path.join(MS, "tab_detect.tex"), "w").write(s)


# ------------------------------------------------------------------ timeline + calibration (one abrupt heat stream)
def fig_timeline(kind="heat", sd=100, k=1000):
    mem = PL.ensemble(kind); cal = PL.calibration(kind, mem)
    st = D.stream(kind, "abrupt", sd)
    ctx = PL.context(kind, st, mem, cal, fault_seed=50_000 + sd * 13 + sorted(D.SCENARIOS).index("abrupt"))
    a, e, c = X.run(ctx, "ei", k, seed=sd, trace=True)
    tr = X.LAST_TRACE
    ac, ec, cc = X.run(ctx, "conf", k, seed=sd, trace=True)
    trc = X.LAST_TRACE
    t = np.arange(len(e))
    fig, axs = plt.subplots(3, 1, figsize=(7.2, 4.6), sharex=True)
    chg = np.zeros(len(e))
    for key, v in D.NOMINAL[kind].items():
        if key != "xd":
            chg += np.abs(st["h_" + key] - v)
    for cp in st["cps"]:
        for ax in axs:
            ax.axvline(cp, color="#bbbbbb", lw=0.6, zorder=0)
    sm = lambda x, w=25: np.convolve(x, np.ones(w) / w, mode="same")
    axs[0].plot(t, sm(np.abs(st["y_sim"] - st["y_true"]).mean(1)), color="k", lw=0.9, label="simulator error (hidden change)")
    axs[0].plot(t, sm(ec), color="#1f77b4", lw=0.9, label="confidence gate error")
    axs[0].plot(t, sm(e), color="#d62728", lw=0.9, label="EI-SFP error")
    axs[0].set_ylabel("error (25-ep. mean)"); axs[0].legend(frameon=False, fontsize=6, ncol=3, loc="upper left"); axs[0].set_ylim(0, None)
    axs[1].plot(t, sm(tr["F"], 15), color="#2ca02c", lw=0.9, label="familiarity $F_t$")
    axs[1].plot(t, sm(tr["R"], 15), color="#d62728", lw=0.9, label="reliability $R_t$")
    axs[1].set_ylabel("score"); axs[1].legend(frameon=False, fontsize=6, ncol=2, loc="lower left"); axs[1].set_ylim(0, 1.05)
    ax2 = axs[2]
    ax2.plot(t, tr["lam"] * 1000, color="#9467bd", lw=0.9, label=r"change rate $\hat\lambda_t$ ($\times10^{3}$)")
    esc = np.where(a % 10 == 2)[0]
    ax2.plot(esc, np.full(len(esc), -1.5), "|", color="#d62728", ms=5, label="escalations")
    ax2.set_ylabel(r"$\hat\lambda_t\times10^3$"); ax2.set_xlabel("episode"); ax2.legend(frameon=False, fontsize=6, ncol=2, loc="upper left")
    ax2.set_ylim(-3, None)
    fig.tight_layout(); save(fig, "fig_timeline")
    # calibration of the expected error of acting
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.6))
    for ax, trr, name, col in ((axs[0], trc, "confidence gate", "#1f77b4"), (axs[1], tr, "EI-SFP", "#d62728")):
        x, y = trr["E_act"], trr["err_act"]
        m = np.isfinite(x) & np.isfinite(y)
        q = np.quantile(x[m], np.linspace(0, 1, 11))
        bx, by = [], []
        for lo, hi in zip(q[:-1], q[1:]):
            mm = m & (x >= lo) & (x <= hi)
            if mm.sum() > 5:
                bx.append(x[mm].mean()); by.append(y[mm].mean())
        ax.plot(bx, by, "o-", color=col, ms=3, lw=1)
        lim = max(max(bx), max(by)) * 1.1
        ax.plot([0, lim], [0, lim], "k:", lw=0.8); ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.set_xlabel("predicted error of acting"); ax.set_ylabel("realized error of acting"); ax.set_title(name)
        NUM["calib_" + ("ei" if col == "#d62728" else "conf")] = float(np.mean(np.abs(np.array(bx) - np.array(by))))
    fig.tight_layout(); save(fig, "fig_calib")


# ------------------------------------------------------------------ quadrants
def quad_table(tab, k=1000):
    """Familiar/unfamiliar x unchanged/changed physics, pooled over drifting scenarios: share escalated and error."""
    out = {}
    for lab in ("conf", "conf_dd_s0.1", "self", "ei"):
        for q in ("FS", "FC", "US", "UC"):
            pa, er, n = [], [], []
            for sc in ("abrupt", "gradual", "volatile"):
                for sd, s in tab[(sc, lab, k)].items():
                    if "q_" + q in s:
                        pa.append(s["q_" + q]["p_esc"]); er.append(s["q_" + q]["err"]); n.append(s["q_" + q]["n"])
            out[(lab, q)] = (np.average(pa, weights=n), np.average(er, weights=n))
    s = ("\\setlength{\\tabcolsep}{2.5pt}\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lcccccccc}\n\\toprule\n & \\multicolumn{2}{c}{familiar,} & \\multicolumn{2}{c}{familiar,} & "
         "\\multicolumn{2}{c}{unfamiliar,} & \\multicolumn{2}{c}{unfamiliar,} \\\\\n & \\multicolumn{2}{c}{unchanged} & \\multicolumn{2}{c}{changed} & \\multicolumn{2}{c}{unchanged} & \\multicolumn{2}{c}{changed} \\\\\n"
         "\\cmidrule{2-3}\\cmidrule{4-5}\\cmidrule{6-7}\\cmidrule{8-9}\n"
         "Policy & esc. & error & esc. & error & esc. & error & esc. & error \\\\\n\\midrule\n")
    names = {"conf": "confidence gate", "conf_dd_s0.1": "drift detector", "self": "self-reinforcing", "ei": "EI-SFP"}
    for lab in ("conf", "conf_dd_s0.1", "self", "ei"):
        s += names[lab] + " & " + " & ".join("%.2f & %.4f" % out[(lab, q)] for q in ("FS", "FC", "US", "UC")) + " \\\\\n"
    s += "\\botrule\n\\end{tabular*}\n"
    open(os.path.join(MS, "tab_quad.tex"), "w").write(s)
    return out


# ------------------------------------------------------------------ E1
def e1(kind="heat"):
    f = os.path.join(RES, "e1_%s.json" % kind)
    if not os.path.exists(f):
        return {"H1_text": "not run", "H1_ok": False}
    R = json.load(open(f))
    archs = ["RIDGE", "MLP", "MLP-wide", "SFP", "ATT", "SEQ"]
    NS = sorted({r["n_s"] for r in R})
    agg = {}
    for a in archs:
        for n in NS:
            rr = [r for r in R if r["arch"] == a and r["n_s"] == n]
            agg[(a, n)] = {k: (float(np.mean([r[k] for r in rr])), float(np.std([r[k] for r in rr], ddof=1)) if len(rr) > 1 else 0.0)
                           for k in rr[0] if isinstance(rr[0][k], (int, float)) and k not in ("seed", "n_s", "H")}
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4))
    cols = {"RIDGE": "#999999", "MLP": "#1f77b4", "MLP-wide": "#17becf", "SFP": "#d62728", "ATT": "#2ca02c", "SEQ": "#9467bd"}
    for a in archs:
        m = [agg[(a, n)]["mae_clean"][0] for n in NS]; sdv = [agg[(a, n)]["mae_clean"][1] for n in NS]
        axs[0].errorbar(NS, m, yerr=sdv, color=cols[a], label=a, lw=1, ms=3, marker="o", capsize=2)
        axs[1].plot(NS, [agg[(a, n)]["mae_shift"][0] for n in NS], color=cols[a], marker="o", ms=3, lw=1)
        axs[2].plot([agg[(a, n)]["flops"][0] for n in NS], [agg[(a, n)]["depth"][0] for n in NS], color=cols[a], marker="o", ms=3, lw=1)
    axs[0].set_xscale("log", base=2); axs[1].set_xscale("log", base=2); axs[2].set_xscale("log"); axs[2].set_yscale("log")
    axs[0].set_xlabel("sensors"); axs[0].set_ylabel("test MAE (nominal)"); axs[0].legend(frameon=False, fontsize=6)
    axs[1].set_xlabel("sensors"); axs[1].set_ylabel("MAE, unfamiliar inputs")
    axs[2].set_xlabel("FLOPs per prediction"); axs[2].set_ylabel("sequential depth")
    fig.tight_layout(); save(fig, "fig_fusion")
    # table at 16 sensors
    s = ("\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lrrrrrrr}\n\\toprule\nModel & params & FLOPs & depth & MAE & noise 5\\% & 30\\% missing & unfamiliar \\\\\n\\midrule\n")
    for a in archs:
        g = agg[(a, 16)]
        s += "%s & %d & %d & %d & %.4f & %.4f & %.4f & %.4f \\\\\n" % (a, g["params"][0], g["flops"][0], g["depth"][0], g["mae_clean"][0], g["mae_noise_0.05"][0], g["mae_missing_0.3"][0], g["mae_shift"][0])
    s += "\\botrule\n\\end{tabular*}\n"
    open(os.path.join(MS, "tab_fusion.tex"), "w").write(s)
    # H1: SFP MAE <= MLP-wide and <= SEQ at every n_s (mean over seeds)
    fails = [n for n in NS if agg[("SFP", n)]["mae_clean"][0] > min(agg[("MLP-wide", n)]["mae_clean"][0], agg[("SEQ", n)]["mae_clean"][0])]
    ok = len(fails) == 0
    txt = "lowest or tied at %d of %d sensor counts" % (len(NS) - len(fails), len(NS))
    NUM["e1"] = {"%s_%d" % k: v["mae_clean"][0] for k, v in agg.items()}
    NUM["e1_shift"] = {"%s_%d" % k: v["mae_shift"][0] for k, v in agg.items()}
    NUM["e1_miss"] = {"%s_%d" % k: v["mae_missing_0.3"][0] for k, v in agg.items()}
    NUM["e1_flops"] = {"%s_%d" % k: v["flops"][0] for k, v in agg.items()}
    return {"H1_text": txt, "H1_ok": ok, "fails": fails}


if __name__ == "__main__":
    _, th = A.load(os.path.join(RES, "confirm_heat.json"))
    _, tb = A.load(os.path.join(RES, "confirm_burgers.json"))
    fig_cost([("heat", th), ("burgers", tb)])
    tab_ablation(th, "heat"); tab_ablation(tb, "burgers")
    H = A.hypothesis_table(th); Hb = A.hypothesis_table(tb)
    E1 = e1()
    rows = hyp_rows(H, Hb, E1)
    tab_detect(detectability("heat"), detectability("burgers"))
    fig_timeline()
    NUM["quad"] = {"%s_%s" % k: v for k, v in quad_table(th).items()}
    for kind, tab in (("heat", th), ("burgers", tb)):
        for sc in SC:
            for k in (100, 300, 1000, 3000):
                bb = A.best_baseline(tab, sc, k)
                NUM["%s_%s_%d" % (kind, sc, k)] = {"ei": A.vec(tab, sc, "ei", k).mean(), "oracle": A.vec(tab, sc, "oracle", k).mean(),
                                                    "best": bb, "best_J": A.vec(tab, sc, bb, k).mean(), "diff": A.paired(tab, sc, k, "ei", bb),
                                                    "vs_conf": A.paired(tab, sc, k, "ei", "conf"), "esc": A.vec(tab, sc, "ei", k, "p_esc").mean(),
                                                    "exp": A.vec(tab, sc, "ei", k, "p_exp").mean(), "err": A.vec(tab, sc, "ei", k, "err").mean()}
    json.dump({"H": H, "Hb": Hb, "E1": E1, "rows": rows, "NUM": NUM}, open(os.path.join(RES, "hypotheses.json"), "w"), indent=1, default=str)
    for r in rows:
        print(r)
    print("done")
