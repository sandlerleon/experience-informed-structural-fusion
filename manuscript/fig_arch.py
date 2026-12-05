"""Architecture diagram (Fig. 1).  python manuscript/fig_arch.py"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
fig, ax = plt.subplots(figsize=(7.2, 4.3))
ax.set_xlim(0, 100); ax.set_ylim(-7, 56); ax.axis("off")

C = {"in": "#e8eef7", "per": "#fdf1dc", "mem": "#e6f2e6", "ctl": "#f3e6f2", "act": "#f2f2f2"}


def box(x, y, w, h, text, col, fs=7.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=col, ec="#555555", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal", linespacing=1.15)


def arrow(x1, y1, x2, y2, style="-|>", ls="-", col="#333333"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=8, lw=0.9, ls=ls, color=col))


box(1, 23, 13, 12, "Observation\n$x_t=(s_t,c_t)$\nsensors +\nglobals", C["in"])
box(19, 37, 21, 13, "Structural fusion\n(one pass)\n$z_t=\\Phi_\\theta(x_t)$\n$\\hat y_t=g_\\theta(z_t)$, spread $u_t$", C["per"])
box(19, 21, 21, 12, "Perception channels\nfeature rarity $p_F$\ncontextual consistency $p_C$", C["per"])
box(19, 4, 21, 13, "Detectability\nwhich changes each\nsource of evidence\ncan reveal", C["per"], fs=6.8)
box(46, 33, 23, 19, "Episodic memory of\nverified outcomes\n$(z_j, r_j^g, r_j^s, \\tau_j)$\nrecollection $\\hat d_t$\ndispersion $\\hat s_t$\nreliability $R_t$", C["mem"], fs=6.8)
box(46, 15, 23, 14, "Working memory\nrecent surprises\n$\\Rightarrow$ change rate $\\hat\\lambda_t$,\nchange size $\\hat D_t$", C["mem"])
box(46, 1.5, 23, 10, "Semantic / spatial memory\nsurrogate, reference set,\nsensor-arrangement model", C["mem"], fs=6.6)
box(75, 22, 24, 20, "Metacognitive controller\n$\\arg\\min_a\\, c_a+\\kappa \\hat E_a$\n\n$\\hat E_{act}=e(u_t)+\\delta_t$\n$\\hat E_{ver}=\\delta_t$\n$\\delta_t=(1-R_t)\\hat D_t+\\hat s_t$", C["ctl"], fs=6.8)
box(75, 1.5, 24, 16, "ACT   fast answer + $\\hat d^g_t$\nEXPLORE   re-acquire $x_t$\nVERIFY   simulator + $\\hat d^s_t$\nESCALATE   ground truth", C["act"], fs=6.6)

arrow(14, 31, 19, 43); arrow(14, 28, 19, 27)
arrow(40, 43, 46, 42)
arrow(40, 27, 75, 31)
arrow(69, 46, 75, 38); arrow(69, 22, 75, 26)
arrow(87, 22, 87, 17.5)
arrow(29.5, 17, 29.5, 21, style="-")
# verified outcomes (escalation) feed the episodic and working memories
g = "#2a7a2a"
ax.plot([75, 72], [6, 6], color=g, lw=0.9, ls="--"); ax.plot([72, 72], [6, 49], color=g, lw=0.9, ls="--")
arrow(72, 49, 69.2, 49, col=g, ls="--"); arrow(72, 18, 69.2, 18, col=g, ls="--")
ax.text(71.6, 52.3, "verified outcome", fontsize=6, color=g, ha="center")
# explore: look again
o = "#8a5a00"
ax.plot([87, 87], [1.5, -4.5], color=o, lw=0.9, ls=":"); ax.plot([87, 7], [-4.5, -4.5], color=o, lw=0.9, ls=":")
arrow(7, -4.5, 7, 22.6, col=o, ls=":")
ax.text(47, -6.6, "explore: re-acquire the observation", fontsize=6, color=o, ha="center")
plt.savefig(os.path.join(HERE, "fig_arch.pdf"), bbox_inches="tight")
plt.savefig(os.path.join(HERE, "fig_arch.png"), dpi=300, bbox_inches="tight")
print("ok")
