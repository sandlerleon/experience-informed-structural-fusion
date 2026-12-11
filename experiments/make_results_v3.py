"""Third phase results (PREREGISTRATION_v3.md): hypotheses H17-H21, descriptive tables and the figure.
python experiments/make_results_v3.py            -> results/v3_summary.json, manuscript/tab_v3_*.tex, manuscript/fig_v3_tep.{pdf,png}
python experiments/make_results_v3.py _delay10   -> results/v3_summary_delay10.json, manuscript/tab_v3_delay.tex
  (post hoc: the same pre-registered rules applied to the runs with measurement results delayed by 10 decisions)
Each comparison also reports a paired bootstrap 95% interval of the mean difference over the 21 faults (10,000 resamples)."""
import sys, os, json, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from scipy import stats
from eisf import data as D

RES = os.path.join(D.ROOT, "results"); MS = os.path.join(D.ROOT, "manuscript")
KAPPAS = [5, 10, 20]
FAULTS = list(range(1, 22))
SUF = sys.argv[1] if len(sys.argv) > 1 else ""
R = json.load(open(os.path.join(RES, "v3_tep_confirm%s.json" % SUF)))["runs"]
J = collections.defaultdict(list)          # (label, kappa, fault) -> [J over seeds]
S = collections.defaultdict(list)
for r in R:
    J[(r["label"], r["kappa"], r["fault"])].append(r["s"]["J"])
    S[(r["label"], r["kappa"], r["fault"])].append(r["s"])
labels = sorted({r["label"] for r in R})
MON = [l for l in labels if l.startswith("monitor_")]
BASE = [l for l in labels if not l.startswith("ei2")]


def fault_means(label, k):
    return np.array([np.mean(J[(label, k, f)]) for f in FAULTS])


def best_member(members, k):
    return min(members, key=lambda l: fault_means(l, k).mean())


def compare(a, b, k):
    x, y = fault_means(a, k), fault_means(b, k)
    d = x - y
    p = float(stats.wilcoxon(d, alternative="less").pvalue) if np.any(d != 0) else 1.0
    bs = d[np.random.default_rng(0).integers(0, len(d), (10_000, len(d)))].mean(1)
    return {"A": a, "B": b, "mean_A": float(x.mean()), "mean_B": float(y.mean()), "diff": float(d.mean()), "p": p,
            "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "rel": float(d.mean() / y.mean()),
            "wins": int((d < 0).sum()), "holds": bool(d.mean() < 0 and p < 0.05)}


out = {"H17": {}, "H18": {}, "H19": {}, "H21": {}}
for k in KAPPAS:
    out["H17"][k] = compare("ei2", "ei2_nohazard", k)
    out["H18"][k] = compare("ei2", best_member(MON, k), k)
    out["H21"][k] = compare("ei2", best_member(BASE, k), k)
    # H19 (a): escalation share on the normal test run (fault 0), paired over seeds; (b) J on faulty runs within 5%
    e1 = np.array([s["p_esc"] for s in S[("ei2", k, 0)]]); e0 = np.array([s["p_esc"] for s in S[("ei2_noattr", k, 0)]])
    d = e1 - e0; m = d.mean(); h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    ja, jb = fault_means("ei2", k).mean(), fault_means("ei2_noattr", k).mean()
    out["H19"][k] = {"esc_ei2": float(e1.mean()), "esc_noattr": float(e0.mean()), "diff": float(m), "ci": [float(m - h), float(m + h)],
                     "J_ei2": float(ja), "J_noattr": float(jb), "ratio": float(ja / jb), "holds": bool(m + h < 0 and ja <= 1.05 * jb)}
for h in ("H17", "H18", "H19", "H21"):
    out[h]["supported"] = all(out[h][k]["holds"] for k in KAPPAS)
    out[h]["share"] = "%d/%d" % (sum(out[h][k]["holds"] for k in KAPPAS), len(KAPPAS))

# H20 paired histories
C = json.load(open(os.path.join(RES, "v3_tep_causality%s.json" % SUF)))
def arr(cond, key="p_esc"):
    return np.array([v[cond][key] for v in C.values()])
def tci(d):
    m = d.mean(); h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); return float(m), [float(m - h), float(m + h)]
a_m, a_ci = tci(arr("B") - arr("A"))
b_m, b_ci = tci(arr("A_swap_full") - arr("B_swap_full"))
fr = arr("fresh")
c_ok = bool(np.abs(arr("A_delete").mean() - fr.mean()) <= 0.05 and np.abs(arr("B_delete").mean() - fr.mean()) <= 0.05)
out["H20"] = {"n_pairs": len(C), "esc": {c: float(arr(c).mean()) for c in ("fresh", "A", "B", "A_swap_full", "B_swap_full", "A_delete", "B_delete")},
              "R": {c: float(arr(c, "R").mean()) for c in ("fresh", "A", "B")},
              "a": {"diff": a_m, "ci": a_ci, "holds": a_ci[0] > 0}, "b": {"diff": b_m, "ci": b_ci, "holds": b_ci[0] > 0}, "c": {"holds": c_ok}}
out["H20"]["supported"] = bool(out["H20"]["a"]["holds"] and out["H20"]["b"]["holds"] and c_ok)

# descriptive: per fault (kappa = 10), monitors on faults without a target change, first-check delay, exploration
k = 10
per = []
for f in FAULTS:
    row = {"fault": f}
    for l in ("ei2", "ei2_nohazard", best_member(MON, k), best_member(BASE, k), "always_act", "always_escalate"):
        row[l] = float(np.mean(J[(l, k, f)]))
    row["post_dy"] = None
    per.append(row)
out["per_fault_k10"] = per
out["best_monitor"] = {k_: best_member(MON, k_) for k_ in KAPPAS}
out["best_baseline"] = {k_: best_member(BASE, k_) for k_ in KAPPAS}
out["means"] = {l: {k_: float(fault_means(l, k_).mean()) for k_ in KAPPAS} for l in labels}
out["normal_run"] = {l: {k_: float(np.mean(J[(l, k_, 0)])) for k_ in KAPPAS} for l in labels}
out["explore"] = {k_: float(np.mean([s["p_exp"] for f in FAULTS for s in S[("ei2", k_, f)]])) for k_ in KAPPAS}
out["delay"] = {l: {k_: float(np.nanmean([np.nan if s.get("first_check_delay") is None else s["first_check_delay"] for f in FAULTS for s in S[(l, k_, f)]]))
                    for k_ in KAPPAS} for l in ("ei2", "ei2_nohazard", "monitor_pca_s0.01", "monitor_iforest_s0.01", "periodic2_50")}
json.dump(out, open(os.path.join(RES, "v3_summary%s.json" % SUF), "w"), indent=1)
if SUF:                                      # post hoc delayed-feedback analysis: comparison table with the pre-registered runs
    O0 = json.load(open(os.path.join(RES, "v3_summary.json")))
    def cell(O, h, k):
        c = O[h][str(k)] if str(k) in O[h] else O[h][k]
        return "%.2f vs %.2f%s" % (c["mean_A"], c["mean_B"], "" if c["holds"] else " (n.s.)")
    rows = []
    for h, title in (("H17", "H17 vs no ageing"), ("H18", "H18 vs best monitor"), ("H21", "H21 vs best baseline")):
        for k_ in KAPPAS:
            rows.append("%s & %d & %s & %s \\\\" % (title if k_ == 5 else "", k_, cell(O0, h, k_), cell(out, h, k_)))
    for k_ in KAPPAS:
        a0, a1 = O0["H19"][str(k_)], out["H19"][k_]
        rows.append("%s & %d & %.1f\\%% vs %.1f\\%%%s & %.1f\\%% vs %.1f\\%%%s \\\\" % ("H19 checks, normal run" if k_ == 5 else "", k_, 100 * a0["esc_ei2"], 100 * a0["esc_noattr"],
                                                                 "" if a0["holds"] else " (n.s.)", 100 * a1["esc_ei2"], 100 * a1["esc_noattr"], "" if a1["holds"] else " (n.s.)"))
    h0, h1 = O0["H20"]["esc"], out["H20"]["esc"]
    rows.append("H20 checks, B vs A & 10 & %.0f\\%% vs %.1f\\%% & %.0f\\%% vs %.1f\\%% \\\\" % (100 * h0["B"], 100 * h0["A"], 100 * h1["B"], 100 * h1["A"]))
    rows.append("H20 after swap, A vs B & 10 & %.0f\\%% vs %.1f\\%% & %.0f\\%% vs %.1f\\%% \\\\" % (100 * h0["A_swap_full"], 100 * h0["B_swap_full"], 100 * h1["A_swap_full"], 100 * h1["B_swap_full"]))
    tab = ("\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}p{3.6cm}rp{3.9cm}p{3.9cm}}\n\\toprule\nComparison & $\\kappa$ & immediate results (pre-registered) & results delayed by 10 decisions \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\botrule\n\\end{tabular*}\n")
    open(os.path.join(MS, "tab_v3_delay.tex"), "w", encoding="utf-8").write(tab)
    print(json.dumps({h: (out[h]["share"], out[h]["supported"]) for h in ("H17", "H18", "H19", "H21")}), "H20", out["H20"]["supported"])
    for h in ("H17", "H18", "H21"):
        print(h, {k_: (round(out[h][k_]["mean_A"], 2), round(out[h][k_]["mean_B"], 2), out[h][k_]["B"], round(out[h][k_]["p"], 4)) for k_ in KAPPAS})
    print("H19", {k_: (round(out["H19"][k_]["esc_ei2"], 3), round(out["H19"][k_]["esc_noattr"], 3), out["H19"][k_]["holds"]) for k_ in KAPPAS}, "H20", out["H20"]["esc"])
    sys.exit(0)

# ----- tables
def f2(x):
    return "%.2f" % x
NICE = {"ei2": "EI-SFP v2", "ei2_nohazard": "no ageing", "ei2_noattr": "no attribution", "ei2_fixed": "fixed hazard", "ei2_noperc": "no perception",
        "conf_paid": "paid-label gate", "knn_recency": "recency kNN", "gp_local": "local GP", "always_act": "always act", "always_verify": "always verify",
        "always_escalate": "always measure"}
def nice(l):
    if l in NICE: return NICE[l]
    if l.startswith("monitor_pca"): return "PCA $T^2$/SPE monitor (spot %s)" % l.split("_s")[1]
    if l.startswith("monitor_iforest"): return "isolation-forest monitor (spot %s)" % l.split("_s")[1]
    if l.startswith("bocpd"): return "BOCPD (spot %s)" % l.split("_s")[1]
    if l.startswith("adwin"): return "ADWIN (spot %s)" % l.split("_s")[1]
    if l.startswith("periodic2_"): return "periodic, every %s" % l.split("_")[1]
    return l
def short(l):
    if l.startswith("monitor_iforest"): return "isol.\\ forest, %s" % l.split("_s")[1]
    if l.startswith("monitor_pca"): return "PCA, %s" % l.split("_s")[1]
    return {"knn_recency": "recency kNN", "gp_local": "local GP", "conf_paid": "paid-label gate"}.get(l, nice(l))
rows = []
for h, title in (("H17", "H17 ageing vs familiarity only"), ("H18", "H18 vs best process monitor"), ("H21", "H21 vs best baseline")):
    for k_ in KAPPAS:
        c = out[h][k_]
        rows.append("%s & %d & %s & %s & %s & %d/21 & %s & %s \\\\" % (title if k_ == 5 else "", k_, f2(c["mean_A"]), f2(c["mean_B"]) + (" (%s)" % short(c["B"]) if h != "H17" else ""),
                                                                    f2(c["diff"]) + " [%s, %s]" % (f2(c["ci"][0]), f2(c["ci"][1])), c["wins"], ("$<$0.001" if c["p"] < 0.001 else "%.3f" % c["p"]), "yes" if c["holds"] else "no"))
tab = ("\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}p{2.3cm}rrp{2.9cm}p{2.5cm}rrr}\n\\toprule\nHypothesis & $\\kappa$ & EI-SFP v2 & comparator & difference [95\\% CI] & wins & $p$ & holds \\\\\n\\midrule\n"
       + "\n".join(rows) + "\n\\botrule\n\\end{tabular*}\n")
open(os.path.join(MS, "tab_v3_hyp.tex"), "w", encoding="utf-8").write(tab)
lines = []
for l in ["ei2", "ei2_nohazard", "ei2_noattr", "ei2_fixed", "ei2_noperc", "conf_paid", "knn_recency", "gp_local", "always_act", "always_verify", "always_escalate"] + \
         sorted(set(out["best_monitor"].values()) | set(v for v in out["best_baseline"].values() if v.startswith(("bocpd", "adwin", "periodic2")))):
    lines.append("%s & %s & %s & %s & %s \\\\" % (nice(l), *[f2(out["means"][l][k_]) for k_ in KAPPAS], f2(out["normal_run"][l][10])))
tab2 = ("\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}p{5.6cm}rrrr}\n\\toprule\nPolicy & $\\kappa=5$ & $\\kappa=10$ & $\\kappa=20$ & normal run ($\\kappa=10$) \\\\\n\\midrule\n"
        + "\n".join(lines) + "\n\\botrule\n\\end{tabular*}\n")
open(os.path.join(MS, "tab_v3_main.tex"), "w", encoding="utf-8").write(tab2)

# ----- figure: per-fault J at kappa = 10
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [3, 1.2]})
x = np.arange(len(FAULTS)); w = 0.2
bm, bb = out["best_monitor"][10], out["best_baseline"][10]
for i, (l, c) in enumerate((("ei2", "#1f77b4"), ("ei2_nohazard", "#ff7f0e"), (bm, "#2ca02c"), (bb, "#9467bd"))):
    ax[0].bar(x + (i - 1.5) * w, fault_means(l, 10), w, label=nice(l), color=c)
ax[0].set_yscale("log"); ax[0].set_xticks(x); ax[0].set_xticklabels([str(f) for f in FAULTS], fontsize=8)
ax[0].set_xlabel("process fault IDV"); ax[0].set_ylabel("decision loss J ($\\kappa$ = 10)"); ax[0].legend(fontsize=7, ncol=2)
H = out["H20"]["esc"]
names = ["fresh", "A", "B", "A_swap_full", "B_swap_full", "A_delete", "B_delete"]
ax[1].bar(range(len(names)), [H[n] for n in names], color=["#7f7f7f", "#1f77b4", "#d62728", "#1f77b4", "#d62728", "#1f77b4", "#d62728"])
ax[1].set_xticks(range(len(names))); ax[1].set_xticklabels(["fresh", "A", "B", "A\nswap", "B\nswap", "A\ndel.", "B\ndel."], fontsize=8)
ax[1].set_ylabel("share of checks on identical probes")
ax[0].set_title("(a) Tennessee Eastman fault runs", fontsize=9); ax[1].set_title("(b) paired histories", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(MS, "fig_v3_tep.pdf")); fig.savefig(os.path.join(MS, "fig_v3_tep.png"), dpi=300)
print(json.dumps({h: (out[h]["share"], out[h]["supported"]) for h in ("H17", "H18", "H19", "H21")}), "H20", out["H20"]["supported"])
for h in ("H17", "H18", "H21"):
    print(h, {k_: (round(out[h][k_]["mean_A"], 2), round(out[h][k_]["mean_B"], 2), out[h][k_]["B"], out[h][k_]["wins"], round(out[h][k_]["p"], 4)) for k_ in KAPPAS})
print("H19", {k_: (round(out["H19"][k_]["esc_ei2"], 3), round(out["H19"][k_]["esc_noattr"], 3), [round(v, 3) for v in out["H19"][k_]["ci"]], round(out["H19"][k_]["ratio"], 3)) for k_ in KAPPAS})
print("H20", out["H20"]["esc"], out["H20"]["a"], out["H20"]["b"], out["H20"]["c"])
print("explore", out["explore"], "delay", out["delay"])
