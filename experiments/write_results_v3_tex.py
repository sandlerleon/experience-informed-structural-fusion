"""Writes manuscript/part_results_v3.tex from results/v3_summary.json and results/v3_tep_confirm.json (all numbers generated)."""
import sys, os, json, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eisf import data as D
O = json.load(open(os.path.join(D.ROOT, "results", "v3_summary.json")))
R = json.load(open(os.path.join(D.ROOT, "results", "v3_tep_confirm.json")))["runs"]
S = collections.defaultdict(list)
for r in R:
    S[(r["label"], r["kappa"], r["fault"])].append(r["s"])
STRONG = [1, 5, 6, 7, 8, 12, 13, 18]
WEAK = [f for f in range(1, 22) if f not in STRONG]
def m(l, k, fs, key="J"):
    return float(np.mean([np.mean([s[key] for s in S[(l, k, f)]]) for f in fs]))
def esc(l, k, fs):
    return float(np.mean([np.mean([s["p_esc"] for s in S[(l, k, f)]]) for f in fs]))
K = ["5", "10", "20"]
H17, H18, H19, H21, H20 = O["H17"], O["H18"], O["H19"], O["H21"], O["H20"]
f2 = lambda x: "%.2f" % x
pf = lambda p: "$p<0.001$" if p < 0.001 else "$p=%.3f$" % p
pct = lambda x: "%.0f\\%%" % (100 * x)
pct1 = lambda x: "%.1f\\%%" % (100 * x)
nice = {"knn_recency": "the recency-weighted nearest-neighbour memory", "gp_local": "the local spatio-temporal Gaussian process", "conf_paid": "the paid-label confidence gate"}
def nm(l):
    if l in nice: return nice[l]
    if l.startswith("monitor_iforest"): return "the isolation-forest monitor (spot rate %s)" % l.split("_s")[1]
    if l.startswith("monitor_pca"): return "the PCA $T^2$/SPE monitor (spot rate %s)" % l.split("_s")[1]
    return l
txt = r"""\section{Third phase: results on the Tennessee Eastman process}\label{sec:results3}

Table~\ref{tab:hyp3} gives the pre-registered decisions and Table~\ref{tab:main3} the mean decision loss of every policy. Figure~\ref{fig:tep}(a) shows the loss of each faulty test run.

\begin{table}[t]
\caption{Third phase: pre-registered comparisons on the 21 faulty Tennessee Eastman test runs. Each value is the mean decision loss $J$ over faults, with ten seeds per fault. ``Wins'' counts the faults with lower $J$ for EI-SFP v2; $p$ is the one-sided Wilcoxon signed-rank test over faults. Each hypothesis requires all three error prices.}\label{tab:hyp3}
\footnotesize
\input{tab_v3_hyp}
\end{table}

\begin{table}[t]
\caption{Third phase: mean decision loss $J$ over the 21 faulty test runs for each policy and error price, and $J$ on the normal test run at $\kappa=10$. The monitor and periodic rows are the best members of their families.}\label{tab:main3}
\footnotesize
\input{tab_v3_main}
\end{table}

\paragraph{Ageing experience transfers (H17, supported).} Discounting verified experience by its age lowered the loss at all three error prices: %(h17)s. The gain comes from the eight faults that move the product composition by more than two standard deviations. On those faults the loss at $\kappa=10$ was %(s_ei)s against %(s_nh)s without ageing. On the other thirteen faults the two differed little (%(w_ei)s and %(w_nh)s). Several of the latter faults leave the composition unchanged, and some are invisible to every method.

\paragraph{Process monitoring with the same actions (H18, supported).} The best member of the monitor family was always an isolation-forest monitor. EI-SFP v2 had the lower loss at every error price (%(h18)s), and was better on %(w18)s of the 21 faults.

Most of the difference came from the faults that change the product. On the eight strong faults the loss at $\kappa=10$ was %(s_ei)s against %(s_if)s for the best monitor. There the controller decided when to buy new evidence from how old its evidence was, whereas the monitor's corrections came only from its alarm bursts and spot checks. A second reason lies in the faults that a monitor detects but that do not matter for the product. Faults 4, 11 and 14 trip the PCA alarm almost continuously, so the PCA monitor measured in %(pca_irr)s of their decisions, although the soft sensor's targets were unaffected. EI-SFP v2 measured in %(ei_irr)s: its decisions are driven by what verified outcomes say about the quantity of interest, not by whether the inputs look unusual. Detectability is not relevance.

The monitors' advantage is speed. After a fault started, the PCA monitor made its first measurement after %(d_pca)s decisions on average, whereas EI-SFP v2 needed %(d_ei5)s, %(d_ei10)s and %(d_ei20)s decisions at $\kappa=5$, 10 and 20.

\paragraph{Source attribution (H19, not supported).} On the normal test run, EI-SFP v2 and the variant without attribution measured almost equally rarely at $\kappa=5$ and 10 (%(a5)s against %(n5)s, and %(a10)s against %(n10)s). Attribution therefore could not reduce unnecessary measurements there. At $\kappa=20$ it halved them (%(a20)s against %(n20)s), and the loss on the faulty runs stayed within 5\%% at every price (ratios %(r19)s). The hypothesis required all three prices and was not supported.

\paragraph{Verified experience changes decisions (H20, supported).} In the paired-history experiment (%(npairs)d pairs), the two machines saw identical normal probes. The machine whose history contained a strong process fault measured in %(pB)s of them, the machine with a normal history in %(pA)s (difference %(dab)s, 95\%% interval %(ci_a)s).

Exchanging the complete learned states exchanged the behaviour exactly: the normal-history machine with the other's experience measured in %(pAs)s and the fault-history machine with normal experience in %(pBs)s. Deleting the experience returned both to the fresh machine's %(pf)s (Fig.~\ref{fig:tep}b). This replicates the second-phase result on industrial data.

\paragraph{Against every baseline (H21, not supported).} EI-SFP v2 beat the best baseline at $\kappa=10$ and 20 (%(h21b)s). At $\kappa=5$ the recency-weighted nearest-neighbour memory was not significantly worse (%(h21a)s). On the faults that barely affect the product, never measuring at all was the cheapest policy at $\kappa=5$ and 10 (%(aa5)s and %(aa10)s, against %(we5)s and %(we10)s for EI-SFP v2). There, the 2\%% random spot checks of EI-SFP v2, which keep its experience fresh, are a cost without a benefit.

\paragraph{Delayed measurement results (post hoc).} In the pre-registered runs a measured result entered the experience memory at once, although the analyzers report it 5 to 10 samples later. We therefore repeated all runs and the paired-history experiment with every measured result held back for 10 samples before it could be learned, and applied the same decision rules (Table~\ref{tab:delay3}). This analysis was not pre-registered.

With delayed learning the controller's mean loss stayed below that of familiarity-only control and of the best process monitor at every error price, but fewer differences were significant:
\begin{itemize}
\item ageing over familiarity only (H17): %(d17)s; significant only at $\kappa=10$;
\item against the best monitor (H18): %(d18)s; significant at $\kappa=5$ and 10 only;
\item against the best baseline (H21): significant only at $\kappa=20$.
\end{itemize}
The paired-history effect was unchanged in kind. The fault-history machine measured in %(dB)s of the identical normal probes, against %(dA)s for the normal-history machine, and swapping their experience swapped the behaviour.

Part of the pre-registered advantage therefore came from learning measured results before they would have been available. The direction of the main results survives realistic timing; their strength is smaller.

\begin{table}[t]
\caption{Third phase with realistic timing (post hoc): mean decision loss of EI-SFP v2 against the comparator, and measurement shares, when measured results enter the experience memory at once (the pre-registered runs) and when they are held back for 10 samples, the analyzer delay. (n.s.): the pre-registered rule is not met at that error price.}\label{tab:delay3}
\footnotesize
\input{tab_v3_delay}
\end{table}

\begin{figure}[t]
\centering\includegraphics[width=\textwidth]{fig_v3_tep.pdf}
\caption{Tennessee Eastman process. (a) Decision loss $J$ at $\kappa=10$ for each faulty test run (mean of ten seeds; log scale): EI-SFP v2, the same controller without ageing, and the best process monitor and best baseline at this error price. (b) Paired histories: share of measurements on identical normal probes for a fresh machine, the machines with a normal (A) and a faulty (B) history, after a full exchange of their learned states, and after deletion of their experience (%(npairs)d pairs).}\label{fig:tep}
\end{figure}
"""
def cmp_str(H):
    return "; ".join("$\\kappa=%s$: %s against %s, %s" % (k, f2(H[k]["mean_A"]), f2(H[k]["mean_B"]), pf(H[k]["p"])) for k in K)
OD = json.load(open(os.path.join(D.ROOT, "results", "v3_summary_delay10.json")))
def dl(h):
    return "; ".join("$\\kappa=%s$: %s against %s, %s" % (k, f2(OD[h][k]["mean_A"]), f2(OD[h][k]["mean_B"]), pf(OD[h][k]["p"])) for k in K)
vals = {
    "h17": cmp_str(H17), "h18": cmp_str(H18),
    "s_ei": f2(m("ei2", 10, STRONG)), "s_if": f2(m(O["best_monitor"]["10"], 10, STRONG)), "s_nh": f2(m("ei2_nohazard", 10, STRONG)), "w_ei": f2(m("ei2", 10, WEAK)), "w_nh": f2(m("ei2_nohazard", 10, WEAK)),
    "w18": "%d, %d and %d" % tuple(H18[k]["wins"] for k in K),
    "pca_irr": pct(esc("monitor_pca_s0.01", 10, [4, 11, 14])), "ei_irr": pct(esc("ei2", 10, [4, 11, 14])),
    "d_pca": "%.0f" % O["delay"]["monitor_pca_s0.01"]["10"], "d_ei5": "%.0f" % O["delay"]["ei2"]["5"], "d_ei10": "%.0f" % O["delay"]["ei2"]["10"], "d_ei20": "%.0f" % O["delay"]["ei2"]["20"],
    "a5": pct1(H19["5"]["esc_ei2"]), "n5": pct1(H19["5"]["esc_noattr"]), "a10": pct1(H19["10"]["esc_ei2"]), "n10": pct1(H19["10"]["esc_noattr"]),
    "a20": pct(H19["20"]["esc_ei2"]), "n20": pct(H19["20"]["esc_noattr"]), "r19": ", ".join("%.2f" % H19[k]["ratio"] for k in K),
    "npairs": H20["n_pairs"], "pB": pct(H20["esc"]["B"]), "pA": pct1(H20["esc"]["A"]), "dab": "%.2f" % H20["a"]["diff"],
    "ci_a": "%.2f--%.2f" % tuple(H20["a"]["ci"]), "pAs": pct(H20["esc"]["A_swap_full"]), "pBs": pct1(H20["esc"]["B_swap_full"]), "pf": pct(H20["esc"]["fresh"]),
    "h21b": "; ".join("$\\kappa=%s$: %s against %s for %s, %s" % (k, f2(H21[k]["mean_A"]), f2(H21[k]["mean_B"]), nm(H21[k]["B"]), pf(H21[k]["p"])) for k in ("10", "20")),
    "h21a": "%s against %s, $p=%.2f$" % (f2(H21["5"]["mean_A"]), f2(H21["5"]["mean_B"]), H21["5"]["p"]),
    "d17": dl("H17"), "d18": dl("H18"), "dB": pct(OD["H20"]["esc"]["B"]), "dA": pct1(OD["H20"]["esc"]["A"]),
    "aa5": f2(m("always_act", 5, WEAK)), "aa10": f2(m("always_act", 10, WEAK)), "we5": f2(m("ei2", 5, WEAK)), "we10": f2(m("ei2", 10, WEAK)),
}
open(os.path.join(D.ROOT, "manuscript", "part_results_v3.tex"), "w", encoding="utf-8").write(txt % vals)
print(open(os.path.join(D.ROOT, "manuscript", "part_results_v3.tex"), encoding="utf-8").read()[1800:4200])
