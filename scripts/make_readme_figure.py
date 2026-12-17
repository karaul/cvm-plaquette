"""Figure for the README: error of T_c, pair (Bethe) approximation vs the
smallest closed cluster, on five planar and three 3D lattices.

Planar: this package (arXiv:2612.06364 v2, Table 3); 3D: cvm-cube
(doi:10.5281/zenodo.25098722). Exact / best T_c: see the paper.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROWS = [  # lattice, cluster, kT_c pair, kT_c cluster, kT_c exact/best
    ("honeycomb", "hexagon", 1.8205, 1.6092, 1.5187),
    ("square", "2×2", 2.8854, 2.4257, 2.2692),
    ("triangular", "triangle", 4.9326, 3.9152, 3.6410),
    ("kagome", "tri + hex", 2.8854, 2.2792, 2.1433),
    ("4.8.8", "sq + oct", 1.8205, 1.5206, 1.4387),
    ("diamond", "adamantane", 2.8854, 2.7337, 2.7043),
    ("simple cubic", "2×2×2 cube", 4.9326, 4.5810, 4.5115),
    ("fcc", "tetrahedron", 10.9696, 10.0254, 9.7971),
]
here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(os.path.dirname(here), "docs", "img", "tc_error.png")
lab = [f"{l}\n{c}" for l, c, *_ in ROWS]
ep = [100 * (p / e - 1) for _, _, p, c, e in ROWS]
ec = [100 * (c / e - 1) for _, _, p, c, e in ROWS]
x = range(len(ROWS))
fig, ax = plt.subplots(figsize=(8.2, 3.6))
w = 0.38
ax.bar([i - w / 2 for i in x], ep, w, color="#9a9a9a", label="pair (Bethe / BP)")
ax.bar([i + w / 2 for i in x], ec, w, color="#2e75b6", label="smallest closed cluster (this method)")
for i, (a, b) in enumerate(zip(ep, ec)):
    ax.text(i - w / 2, a + 0.6, f"{a:.0f}", ha="center", fontsize=8, color="#555")
    ax.text(i + w / 2, b + 0.6, f"{b:.1f}", ha="center", fontsize=8, color="#1f4e79")
ax.axvline(4.5, color="k", lw=0.6, ls=":")
ax.text(2.0, 38, "planar", ha="center", fontsize=9)
ax.text(6.0, 38, "3D", ha="center", fontsize=9)
ax.set_xticks(list(x)); ax.set_xticklabels(lab, fontsize=8)
ax.set_ylabel("error of $T_c$, %"); ax.set_ylim(0, 41)
ax.set_title("Ising critical temperature: pair approximation vs smallest closed cluster", fontsize=10)
ax.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.92))
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(out, dpi=140)
print(out)
