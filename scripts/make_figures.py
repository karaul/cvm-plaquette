"""Reproduce all figures of the paper.  Runs in a few seconds.

    python scripts/make_figures.py [output_directory]
"""

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import cvm_plaquette as cp
from cvm_plaquette import qca

BLUE, ORANGE, GREEN, INK, GREY = "#257de0", "#d9541e", "#1f9d6b", "#191919", "#8a8a8a"

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.4,
        "legend.frameon": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "pdf.fonttype": 42,
    }
)


def fig_isotherms(out):
    """Isotherms and y_AB of the square lattice above, at and below tau_g."""
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.9))
    styles = [(0.80, BLUE, "-"), (0.75, ORANGE, "--"), (0.70, GREEN, "-.")]
    for tau, col, ls in styles:
        st = cp.isotherm(tau, 4, 4001)
        ok = st.physical & (np.abs(st.bh) < 0.3)
        th = np.where(ok, st.theta, np.nan)
        ax[0].plot(th, np.where(ok, st.bh, np.nan), color=col, ls=ls, label=rf"$\tau={tau:.2f}$")
        ax[1].plot(th, np.where(ok, st.y_AB, np.nan), color=col, ls=ls, label=rf"$\tau={tau:.2f}$")
        mg = cp.degeneracy_boundary(tau, 4)[0]
        if np.isfinite(mg):  # trivial state: flat segment
            seg = [(1 - mg) / 2, (1 + mg) / 2]
            ax[0].plot(seg, [0, 0], color=col, ls=":", lw=1.4)
            ax[1].plot(seg, [0, 0], color=col, ls=":", lw=1.4)
    ax[0].axhline(0, color=GREY, lw=0.5, zorder=0)
    ax[0].set_ylim(-0.12, 0.12)
    ax[0].set_xlabel(r"density $\theta$")
    ax[0].set_ylabel(r"$\beta h$")
    ax[1].set_xlabel(r"density $\theta$")
    ax[1].set_ylabel(r"$y_{AB}$")
    ax[1].set_ylim(-0.005, 0.1)
    ax[1].legend(loc="upper center", ncol=3, fontsize=8, columnspacing=1.0, handlelength=1.8)
    ax[0].text(0.5, 0.95, "(a)", transform=ax[0].transAxes, va="top")
    ax[1].text(0.02, 0.83, "(b)", transform=ax[1].transAxes, va="top")
    fig.tight_layout()
    fig.savefig(out / "fig_isotherms.pdf")
    plt.close(fig)


def fig_phase_diagram(out):
    """(a) square lattice against the exact solution; (b) three lattices."""
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 3.1))
    # (a) temperatures in units of the exact T_c
    bex = cp.exact_beta_c(4)
    t = np.linspace(0.45, 1.0, 400)
    th_ex = 0.5 * (1 + cp.exact_magnetization(bex / t, 4))
    ax[0].plot(np.r_[1 - th_ex, th_ex[::-1]], np.r_[t, t[::-1]], color=INK, label="exact")
    tau = np.r_[np.linspace(0.42, 0.98, 250), 1 - np.logspace(-1.75, -7, 80), 1.0]
    for name, mb, bc, col, ls in [
        ("ring CVM (2$\\times$2)", cp.binodal(tau, 4), cp.beta_c(4), BLUE, "-"),
        ("QCA", qca.binodal(tau, 4), qca.beta_c(4), ORANGE, "--"),
    ]:
        T = tau * bex / bc
        th = 0.5 * (1 + mb)
        ax[0].plot(np.r_[1 - th, th[::-1]], np.r_[T, T[::-1]], color=col, ls=ls, label=name)
    taug = cp.beta_c(4) / cp.beta_g(4)
    tg = np.r_[np.linspace(0.42, taug * 0.999, 200), taug * (1 - np.logspace(-3.2, -9, 60))]
    mg = cp.degeneracy_boundary(tg, 4)
    T = tg * bex / cp.beta_c(4)
    thg = 0.5 * (1 + mg)
    ax[0].fill_betweenx(T, 1 - thg, thg, color=BLUE, alpha=0.15, lw=0)
    ax[0].plot(np.r_[1 - thg, thg[::-1]], np.r_[T, T[::-1]], color=BLUE, ls=":", lw=1.0)
    ax[0].text(0.5, 0.62, "no solution\n$y_{AB}<0$", ha="center", va="center", fontsize=8)
    ax[0].set_xlabel(r"density $\theta$")
    ax[0].set_ylabel(r"$T/T_c^{\rm exact}$")
    ax[0].set_ylim(0.5, 1.6)
    ax[0].legend(loc="upper right", fontsize=8)
    ax[0].text(0.02, 0.97, "(a) square lattice", transform=ax[0].transAxes, va="top")
    # (b) three lattices, reduced temperature of the approximation itself
    for z, col, ls in [(3, GREEN, "-."), (4, BLUE, "-"), (6, ORANGE, "--")]:
        th = 0.5 * (1 + cp.binodal(tau, z))
        ax[1].plot(np.r_[1 - th, th[::-1]], np.r_[tau, tau[::-1]], color=col, ls=ls, label=f"$z={z}$")
        taug = cp.beta_c(z) / cp.beta_g(z)
        tg = np.r_[np.linspace(0.42, taug * 0.999, 200), taug * (1 - np.logspace(-3.2, -9, 60))]
        thg = 0.5 * (1 + cp.degeneracy_boundary(tg, z))
        ax[1].plot(np.r_[1 - thg, thg[::-1]], np.r_[tg, tg[::-1]], color=col, ls=ls, lw=0.9)
    ax[1].set_xlabel(r"density $\theta$")
    ax[1].set_ylabel(r"$\tau=T/T_c$")
    ax[1].set_ylim(0.5, 1.6)
    ax[1].legend(loc="upper right", fontsize=8)
    ax[1].text(0.02, 0.97, "(b) binodal (thick),\nboundary of the region\nwithout solutions (thin)", transform=ax[1].transAxes, va="top")
    fig.tight_layout()
    fig.savefig(out / "fig_phase_diagram.pdf")
    plt.close(fig)


def fig_barrier(out):
    """Loop area A(tau) of the isotherm: ring CVM against QCA, square lattice."""
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    tau = np.linspace(0.45, 0.999, 500)
    A = 0.5 * cp.barrier(tau, 4)
    ax.semilogy(tau, 0.5 * qca.barrier(tau, 4), color=ORANGE, ls="--", label="QCA")
    ax.semilogy(tau, A, color=BLUE, label="ring CVM (2$\\times$2)")
    a = np.array([cp.a_of_tau(t, 4) for t in tau])
    low = 0.5 * (a**4 + 2 * a**6)
    sel = tau < 0.66
    ax.semilogy(tau[sel], low[sel], color=INK, ls=":", lw=1.0, label=r"$\frac{1}{2}(a^4+2a^6)$")
    taug = cp.beta_c(4) / cp.beta_g(4)
    ax.axvline(taug, color=GREY, lw=0.6)
    ax.text(taug - 0.008, 2.2e-4, r"$\tau_g$", ha="right", color=INK)
    ax.set_xlabel(r"$\tau=T/T_c$")
    ax.set_ylabel(r"loop area $A$")
    ax.set_ylim(1e-4, 0.3)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_barrier.pdf")
    plt.close(fig)


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("figures")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    for f in (fig_isotherms, fig_phase_diagram, fig_barrier):
        f(out)
    print(f"figures written to {out}/ in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
