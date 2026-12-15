"""Ring CVM on the kagome lattice (3.6.3.6): rings of two kinds.

Every bond separates a triangle from a hexagon, so it carries two matrices
of pair factors: X_t on the triangle side and X_h on the hexagon side, with
a fixed element-wise product.  Normalised to the AB element,
X = [[p, 1], [1, q]].  Cayley-Hamilton on each ring gives (paper, Sec. 4)

    p_t - a*g*p_h = q_t - (a/g)*q_h = k_t,   k_t = D_t U_1/U_2 = D_t/T_t
    p_h - a*g*p_t = q_h - (a/g)*q_t = k_h,   k_h = D_h U_4/U_5

with a = exp(-2 beta J) and g = gamma, gamma**4 = (x_A/x_B) exp(-2 beta h).
For given (k_t, k_h) this is linear in p, q; two scalar equations remain.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.optimize import brentq, fsolve, minimize

__all__ = ["solve", "isotherm", "a_c", "beta_c", "a_g", "exact_beta_c",
           "functional", "minimize_direct"]

Z = 4
A_G = 1.0 / math.sqrt(10.0)  # loss of the symmetric solution, a_g**2 = 1/((3-1)(6-1))


def _U(T, D, k):
    u0, u1 = 0.0, 1.0
    for _ in range(k - 1):
        u0, u1 = u1, T * u1 - D * u0
    return u1


def _pq(kt, kh, a, g):
    ag, ab = a * g, a / g
    return ((kt + ag * kh) / (1 - ag**2), (kt + ab * kh) / (1 - ab**2),
            (kh + ag * kt) / (1 - ag**2), (kh + ab * kt) / (1 - ab**2))


def _residual(k, a, g):
    pt, qt, ph, qh = _pq(k[0], k[1], a, g)
    Tt, Dt, Th, Dh = pt + qt, pt * qt - 1, ph + qh, ph * qh - 1
    return [k[0] * Tt - Dt, k[1] * _U(Th, Dh, 5) - Dh * _U(Th, Dh, 4)]


def _ring_probs(X, n):
    conf = np.array(list(itertools.product([0, 1], repeat=n)))  # 1 = A
    s = 1 - conf  # matrix index: 0 = A, 1 = B
    P = np.ones(len(conf))
    for e in range(n):
        P *= X[s[:, e], s[:, (e + 1) % n]]
    return P / P.sum()


def solve(a, gamma, guess=None):
    """State at (a, gamma) as a dict, or None if there is no positive solution."""
    guesses = [guess] if guess is not None else [
        [k, k * r] for k in np.geomspace(0.05, 20, 25) for r in (1.0, 0.7, 1.4)]
    for k0 in guesses:
        k = fsolve(_residual, k0, args=(a, gamma), xtol=1e-14)
        ok = max(abs(np.array(_residual(k, a, gamma)))) < 1e-9 * (1 + max(abs(k))) ** 5
        if ok and min(_pq(k[0], k[1], a, gamma)) > 0:
            break
    else:
        return None
    pt, qt, ph, qh = _pq(k[0], k[1], a, gamma)
    W = 2 + a * gamma * pt * ph + a / gamma * qt * qh
    yAB, yAA, yBB = 1 / W, a * gamma * pt * ph / W, a / gamma * qt * qh / W
    xA, xB = yAA + yAB, yBB + yAB
    bh = 0.5 * math.log(xA / xB) - 0.5 * Z * math.log(gamma)
    P3 = _ring_probs(np.array([[pt, 1], [1, qt]]), 3)
    P6 = _ring_probs(np.array([[ph, 1], [1, qh]]), 6)
    return dict(kappa=k, pt=pt, qt=qt, ph=ph, qh=qh, yAA=yAA, yAB=yAB, yBB=yBB,
                theta=xA, m=xA - xB, bh=bh, bf=functional(P3, P6, a, bh)[0],
                P3=P3, P6=P6)


def isotherm(a, gammas):
    """Follow the solution along a sequence of gamma values (continuation)."""
    out, guess = [], None
    for g in gammas:
        st = solve(a, g, guess) or solve(a, g)
        if st is None:
            break
        guess = st["kappa"]
        out.append(st)
    return out


def _slope(a, dg=1e-5):
    s0 = solve(a, 1.0)
    s1 = solve(a, 1.0 + dg, s0["kappa"])
    return (s1["bh"] - s0["bh"]) / (s1["m"] - s0["m"])


def a_c():
    """Critical point: d(beta h)/dm = 0 on the symmetric line gamma = 1."""
    return brentq(_slope, 0.40, 0.45, xtol=1e-14)


def beta_c():
    return -0.5 * math.log(a_c())


def a_g():
    return A_G


def exact_beta_c():
    """Exact kagome value, (1/4) ln(3 + 2 sqrt 3)."""
    return 0.25 * math.log(3 + 2 * math.sqrt(3))


# ---------- independent check: the functional itself ----------

def _pair_marginal(P, n):
    conf = np.array(list(itertools.product([0, 1], repeat=n)))
    idx = 2 * conf + np.roll(conf, -1, axis=1)  # 0 BB, 1 BA, 2 AB, 3 AA
    y = np.zeros(4)
    for e in range(n):
        np.add.at(y, idx[:, e], P / n)
    return y


def functional(P3, P6, a, bh):
    """beta*f per site, s = (2/3)S3 + (1/3)S6 - 2 S2 + S1."""
    K = -0.5 * math.log(a)
    y3, y6 = _pair_marginal(P3, 3), _pair_marginal(P6, 6)
    y = 0.5 * (y3 + y6)
    xA = y[2] + y[3]
    x = np.array([1 - xA, xA])
    corr = y[0] + y[3] - y[1] - y[2]

    def xlx(v):
        v = np.clip(v, 1e-300, None)
        return float(np.sum(v * np.log(v)))

    minus_s = (2 / 3) * xlx(P3) + (1 / 3) * xlx(P6) - 2 * xlx(y) + xlx(x)
    return -2 * K * corr - bh * (xA - x[0]) + minus_s, xA - x[0], y3, y6


def minimize_direct(a, bh, m0=0.3):
    """Constrained minimisation over 8 + 64 ring probabilities (slow; tests only)."""
    c3 = np.array(list(itertools.product([0, 1], repeat=3)))
    c6 = np.array(list(itertools.product([0, 1], repeat=6)))
    t = 0.5 * math.log((1 + m0) / (1 - m0))
    P3 = np.exp(t * (2 * c3.sum(1) - 3)); P3 /= P3.sum()
    P6 = np.exp(t * (2 * c6.sum(1) - 6)); P6 /= P6.sum()
    cons = [dict(type="eq", fun=lambda v: [v[:8].sum() - 1, v[8:].sum() - 1]),
            dict(type="eq", fun=lambda v: (_pair_marginal(v[:8], 3)
                                            - _pair_marginal(v[8:], 6))[[0, 2, 3]])]
    v, last = np.concatenate([P3, P6]), np.inf
    for _ in range(20):  # restart: older SLSQP versions stop early
        r = minimize(lambda w: functional(w[:8], w[8:], a, bh)[0], v,
                     method="SLSQP", constraints=cons, bounds=[(1e-14, 1)] * 72,
                     options=dict(ftol=1e-15, maxiter=2000))
        v = r.x
        if abs(r.fun - last) < 1e-13:
            break
        last = r.fun
    bf, m, y3, _ = functional(r.x[:8], r.x[8:], a, bh)
    return dict(bf=bf, m=m, yAB=y3[2], success=r.success)
