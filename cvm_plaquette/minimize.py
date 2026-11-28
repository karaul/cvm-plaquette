"""Independent check: direct numerical minimization of the CVM functional.

This module does not use any of the closed-form results.  It builds the
free-energy functional of the ring approximation,

    beta*f = beta*e - s,   s = (z/n) S_ring - (z/2) S_pair + S_site,

as a function of the 2**n ring probabilities and minimizes it at fixed
field.  It is slow and is meant for tests only.
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy.optimize import minimize

from .model import RING

__all__ = ["functional", "minimize_functional"]


def _tables(n):
    conf = np.array(list(itertools.product([0, 1], repeat=n)))  # 1 = A (up)
    spins = 2 * conf - 1
    nxt = np.roll(conf, -1, axis=1)
    pair_index = 2 * conf + nxt  # 0 BB, 1 BA, 2 AB, 3 AA, per edge
    return conf, spins, pair_index


def functional(P, a, bh, z):
    """beta*f for ring probabilities P (length 2**n, normalized)."""
    n = RING[z]
    conf, spins, pair_index = _tables(n)
    K = -0.5 * np.log(a)
    y = np.zeros(4)
    for e in range(n):
        np.add.at(y, pair_index[:, e], P / n)
    x = np.array([np.sum(P * (1 - conf).mean(axis=1)), np.sum(P * conf.mean(axis=1))])
    corr = np.sum(P * (spins * np.roll(spins, -1, axis=1)).mean(axis=1))
    m = x[1] - x[0]

    def xlx(v):
        v = np.clip(v, 1e-300, None)
        return np.sum(v * np.log(v))

    minus_s = (z / n) * xlx(P) - 0.5 * z * xlx(y) + xlx(x)
    return -0.5 * z * K * corr - bh * m + minus_s, m, y


def minimize_functional(a, bh, z=4, m0=0.3, seed=0):
    """Minimize beta*f at fixed field.  Returns dict(bf, m, y_AB)."""
    n = RING[z]
    conf, _, _ = _tables(n)
    rng = np.random.default_rng(seed)
    t0 = np.log((1 + m0) / (1 - m0)) * 0.5 * (2 * conf.sum(axis=1) - n) + 1e-3 * rng.normal(size=2**n)

    def obj(t):
        t = t - t.max()
        P = np.exp(t)
        P /= P.sum()
        return functional(P, a, bh, z)[0]

    res = minimize(obj, t0, method="BFGS", options={"gtol": 1e-10, "maxiter": 5000})
    t = res.x - res.x.max()
    P = np.exp(t)
    P /= P.sum()
    bf, m, y = functional(P, a, bh, z)
    return {"bf": bf, "m": m, "y_AB": 0.5 * (y[1] + y[2]), "P": P}
