"""Quasi-chemical (Bethe pair) approximation, for comparison.

Same model and notation as :mod:`cvm_plaquette.model`.  Everything is in
closed form as a function of the magnetization m at given a = exp(-2K).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

__all__ = ["critical_a", "beta_c", "a_of_tau", "pair_AB", "field", "free_energy", "binodal", "barrier"]


def critical_a(z: int = 4) -> float:
    return (z - 2.0) / z


def beta_c(z: int = 4) -> float:
    return -0.5 * np.log(critical_a(z))


def a_of_tau(tau: float, z: int = 4) -> float:
    return critical_a(z) ** (1.0 / tau)


def pair_AB(a: float, m):
    """y_AB from the quasi-chemical condition y_AA*y_BB / y_AB**2 = 1/a**2."""
    m = np.asarray(m, dtype=float)
    xA = 0.5 * (1.0 + m)
    xB = 0.5 * (1.0 - m)
    # (xA - y)(xB - y) a^2 = y^2
    # (1 - a^2) y^2 + a^2 y - a^2 xA xB = 0
    root = np.sqrt(a * a + 4.0 * (1.0 - a * a) * xA * xB)
    return a * (root - a) / (2.0 * (1.0 - a * a))


def field(a: float, m, z: int = 4):
    """beta*h(m)."""
    m = np.asarray(m, dtype=float)
    xA = 0.5 * (1.0 + m)
    xB = 0.5 * (1.0 - m)
    y = pair_AB(a, m)
    return 0.25 * z * np.log((xA - y) / (xB - y)) - 0.5 * (z - 1.0) * np.log(xA / xB)


def free_energy(a: float, m, z: int = 4):
    """beta*g(m) per site."""
    m = np.asarray(m, dtype=float)
    K = -0.5 * np.log(a)
    xA = 0.5 * (1.0 + m)
    xB = 0.5 * (1.0 - m)
    y = pair_AB(a, m)
    yAA = xA - y
    yBB = xB - y
    s_pair = yAA * np.log(yAA) + yBB * np.log(yBB) + 2.0 * y * np.log(y)
    s_site = xA * np.log(xA) + xB * np.log(xB)
    return -0.5 * z * K * (1.0 - 4.0 * y) + 0.5 * z * s_pair - (z - 1.0) * s_site


def binodal(tau, z: int = 4):
    """Magnetization of the dense coexisting phase."""
    taus = np.atleast_1d(np.asarray(tau, dtype=float))
    out = np.full(taus.shape, np.nan)
    for i, t in enumerate(taus):
        if t >= 1.0:
            out[i] = 0.0 if t == 1.0 else np.nan
            continue
        a = a_of_tau(t, z)
        f = lambda m: float(field(a, m, z))
        ms = np.linspace(1e-6, 1.0 - 1e-12, 20001)
        v = field(a, ms, z)
        idx = np.where((v[:-1] < 0) & (v[1:] >= 0))[0]
        if len(idx):
            out[i] = brentq(f, ms[idx[-1]], ms[idx[-1] + 1], xtol=1e-15)
    return out


def barrier(tau, z: int = 4):
    """beta*[g(0) - g(m_b)] per site."""
    taus = np.atleast_1d(np.asarray(tau, dtype=float))
    out = np.full(taus.shape, np.nan)
    mb = binodal(taus, z)
    for i, t in enumerate(taus):
        if t >= 1.0:
            out[i] = 0.0
            continue
        a = a_of_tau(t, z)
        out[i] = float(free_energy(a, 0.0, z) - free_energy(a, mb[i], z))
    return out
