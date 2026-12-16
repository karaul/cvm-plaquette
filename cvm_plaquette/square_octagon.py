"""Ring CVM on the square-octagon lattice 4.8.8 (z=3), arXiv:2612.06364 v2 Sec. 4.

Entropy per site: s = 1/4 S4 + 1/4 S8 - S2s - 1/2 S2o + S1.
Bond s = side of a square (square | octagon), bond o = octagon | octagon.
Matrices (index 0=A, 1=B), normalised to AB = 1:
 Xs (s-bond, square side), Xa (s-bond, octagon side), Xo (o-bond, both sides).
P4 ~ prod Xs around the square;  P8 ~ Xa Xo Xa Xo ... around the octagon.
y_s(AA)/y_s(AB) = a1 gamma ps pa,  y_o(AA)/y_o(AB) = a2 gamma_o po^2  (BB: 1/gamma)
beta h = 1/2 ln(x_A/x_B) - ln gamma - 1/2 ln gamma_o.
The gauge (Xa, Xo) -> (D Xa D, D^-1 Xo D^-1) leaves P8 unchanged: gamma_o = 1.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.optimize import brentq, fsolve, minimize

__all__ = ["solve", "a_c", "beta_c", "a_g", "exact_beta_c", "functional",
           "minimize_direct", "free_energy"]

def M(p, q):
    return np.array([[p, 1.0], [1.0, q]])

def marg_ratios(X, C):
    # pair marginal y(s,t) ~ X(s,t) * C(t,s); return AA/AB, BB/AB
    Y = X * C.T
    return Y[0, 0] / Y[0, 1], Y[1, 1] / Y[0, 1], Y

def pieces(v):
    ps, qs, pa, qa, po, qo, lgo = v
    Xs, Xa, Xo = M(ps, qs), M(pa, qa), M(po, qo)
    C4 = Xs @ Xs @ Xs
    Ca = Xo @ Xa @ Xo @ Xa @ Xo @ Xa @ Xo
    Co = Xa @ Xo @ Xa @ Xo @ Xa @ Xo @ Xa
    return Xs, Xa, Xo, C4, Ca, Co, math.exp(lgo)

def residual(v, a1, a2, g):
    Xs, Xa, Xo, C4, Ca, Co, go = pieces(v)
    r4a, r4b, Y4 = marg_ratios(Xs, C4)
    r8a, r8b, Y8 = marg_ratios(Xa, Ca)
    roa, rob, Yo = marg_ratios(Xo, Co)
    ps, qs, pa, qa, po, qo = v[:6]
    return [math.log(r4a / r8a), math.log(r4b / r8b),
            math.log(r4a / (a1 * g * g * ps * pa)), math.log(r4b / (a1 * qs * qa / (g * g))),
            math.log(roa / (a2 * go * go * po * po)), math.log(rob / (a2 * qo * qo / (go * go)))]

def state(v, a1, a2, g):
    Xs, Xa, Xo, C4, Ca, Co, go = pieces(v)
    r4a, r4b, _ = marg_ratios(Xs, C4)
    roa, rob, _ = marg_ratios(Xo, Co)
    ys = np.array([r4a, 1, r4b]) / (r4a + 2 + r4b)   # AA, AB, BB
    yo = np.array([roa, 1, rob]) / (roa + 2 + rob)
    xA = ys[0] + ys[1]
    bh = 0.5 * math.log(xA / (1 - xA)) - 2 * math.log(g) - math.log(go)
    return dict(ys=ys, yo=yo, theta=xA, m=2 * xA - 1, bh=bh, go=go,
                P4=ring(Xs), P8=ring8(Xa, Xo))

def ring(X, _=None):
    conf = np.array(list(itertools.product([0, 1], repeat=4))); s = 1 - conf
    P = np.ones(16)
    for e in range(4): P *= X[s[:, e], s[:, (e + 1) % 4]]
    return P / P.sum()

def ring8(Xa, Xo):
    conf = np.array(list(itertools.product([0, 1], repeat=8))); s = 1 - conf
    P = np.ones(256)
    for e in range(8):
        X = Xa if e % 2 == 0 else Xo   # edges 0,2,4,6 = s-type ; 1,3,5,7 = o-type
        P *= X[s[:, e], s[:, (e + 1) % 8]]
    return P / P.sum()

def solve(a1, a2, gamma, guess=None):
    """State at a1 = exp(-2 beta J1) (square sides), a2 = exp(-2 beta J2)
    (octagon-octagon bonds) and the running parameter gamma (paper notation),
    or None if no solution with positive probabilities was found."""
    g = math.sqrt(gamma)
    # gauge (Xa, Xo) -> (D Xa D, D^-1 Xo D^-1) leaves P8 invariant: fix go = 1
    def F(w):
        v = list(np.exp(w[:6])) + [0.0]
        return residual(v, a1, a2, g)
    gs = [guess] if guess is not None else [np.full(6, math.log(k)) for k in (1.2, 1.5, 2, 3, 5, 8)]
    for w0 in gs:
        try:
            with np.errstate(all="ignore"):
                w, info, ier, msg = fsolve(F, w0, full_output=True, xtol=1e-14)
                ok = max(abs(np.array(F(w)))) < 1e-10
        except (ValueError, OverflowError):
            continue
        if ok:
            v = list(np.exp(w[:6])) + [0.0]
            st = state(v, a1, a2, g); st['w'] = w; st['v'] = v
            return st
    return None

# ---------- independent functional ----------
def _pm(P, n, edges):
    conf = np.array(list(itertools.product([0, 1], repeat=n)))
    y = np.zeros(4)
    for e in edges:
        idx = 2 * conf[:, e] + conf[:, (e + 1) % n]
        np.add.at(y, idx, P / len(edges))
    return y  # BB, BA, AB, AA

def functional(P4, P8, a1, a2, bh):
    K1, K2 = -0.5 * math.log(a1), -0.5 * math.log(a2)
    y4 = _pm(P4, 4, range(4)); y8s = _pm(P8, 8, [0, 2, 4, 6]); y8o = _pm(P8, 8, [1, 3, 5, 7])
    ys = 0.5 * (y4 + y8s); yo = y8o
    xA = ys[2] + ys[3]; x = np.array([1 - xA, xA])
    c = lambda y: y[0] + y[3] - y[1] - y[2]
    xlx = lambda v: float(np.sum(np.clip(v, 1e-300, None) * np.log(np.clip(v, 1e-300, None))))
    e = -K1 * c(ys) - 0.5 * K2 * c(yo) - bh * (2 * xA - 1)
    return e + 0.25 * xlx(P4) + 0.25 * xlx(P8) - xlx(ys) - 0.5 * xlx(yo) + xlx(x), 2 * xA - 1, y4, y8s, y8o

def _A(n, edges):
    conf = np.array(list(itertools.product([0, 1], repeat=n)))
    A = np.zeros((4, 2**n))
    for e in edges:
        idx = 2 * conf[:, e] + conf[:, (e + 1) % n]
        A[idx, np.arange(2**n)] += 1.0 / len(edges)
    return A

def minimize_direct(a1, a2, bh, m0=0.3):
    """SLSQP with analytic gradients over 16 + 256 ring probabilities."""
    K1, K2 = -0.5 * math.log(a1), -0.5 * math.log(a2)
    A4, A8s, A8o = _A(4, range(4)), _A(8, [0, 2, 4, 6]), _A(8, [1, 3, 5, 7])
    corr = np.array([1, -1, -1, 1.0]); xa = np.array([0, 0, 1, 1.0])
    Z4, Z8 = np.zeros((4, 256)), np.zeros((4, 16))
    As = 0.5 * np.hstack([A4, A8s]); Ao = np.hstack([Z8, A8o])
    def f(v):
        P4, P8 = v[:16], v[16:]
        ys, yo = As @ v, Ao @ v
        xA = xa @ ys; x = np.array([1 - xA, xA])
        L = lambda u: np.log(np.clip(u, 1e-300, None))
        val = (-K1 * corr @ ys - 0.5 * K2 * corr @ yo - bh * (2 * xA - 1)
               + 0.25 * P4 @ L(P4) + 0.25 * P8 @ L(P8) - ys @ L(ys) - 0.5 * yo @ L(yo) + x @ L(x))
        gx = (L(x)[1] - L(x)[0] - 2 * bh)
        gr = (np.r_[0.25 * (L(P4) + 1), 0.25 * (L(P8) + 1)]
              + As.T @ (-K1 * corr - (L(ys) + 1) + gx * xa) + Ao.T @ (-0.5 * K2 * corr - 0.5 * (L(yo) + 1)))
        return val, gr
    Cm = np.vstack([np.r_[np.ones(16), np.zeros(256)], np.r_[np.zeros(16), np.ones(256)],
                    np.hstack([A4, -A8s])[[0, 2, 3]]])
    cvec = np.r_[1, 1, 0, 0, 0.0]
    return _run(f, Cm, cvec, m0, a1, a2, bh)

def _run(f, Cm, cvec, m0, a1, a2, bh):
    c4 = np.array(list(itertools.product([0, 1], repeat=4))); c8 = np.array(list(itertools.product([0, 1], repeat=8)))
    t = 0.5 * math.log((1 + m0) / (1 - m0))
    P4 = np.exp(t * (2 * c4.sum(1) - 4)); P4 /= P4.sum()
    P8 = np.exp(t * (2 * c8.sum(1) - 8)); P8 /= P8.sum()
    v, last = np.r_[P4, P8], np.inf
    for _ in range(50):
        r = minimize(f, v, jac=True, method='SLSQP',
                     constraints=[dict(type='eq', fun=lambda w: Cm @ w - cvec, jac=lambda w: Cm)],
                     bounds=[(1e-15, 1)] * 272, options=dict(ftol=1e-15, maxiter=5000))
        v = r.x
        if abs(r.fun - last) < 1e-13: break
        last = r.fun
    bf, m, *_ = functional(v[:16], v[16:], a1, a2, bh)
    return dict(bf=bf, m=m)


def _slope(a, dg=1e-6):
    s0 = solve(a, a, 1.0)
    s1 = solve(a, a, 1.0 + dg, s0["w"])
    return (s1["bh"] - s0["bh"]) / (s1["m"] - s0["m"])


def a_c():
    """Critical point of the isotropic lattice (J1 = J2)."""
    return brentq(_slope, 0.25, 0.28, xtol=1e-13)


def beta_c():
    return -0.5 * math.log(a_c())


def a_g():
    """Loss of the symmetric solution: (u-3)^2 (u+3) = 48, u = 1/a_g."""
    return 1.0 / brentq(lambda u: (u - 3) ** 2 * (u + 3) - 48, 4.0, 7.0)


def exact_beta_c():
    return 0.5 * math.log(1 + math.sqrt(2) / 2 + 0.5 * math.sqrt(10 + 8 * math.sqrt(2)))


def free_energy(st, a1, a2):
    """beta*f per site of a solved state (functional evaluated at its ring probabilities)."""
    return functional(st["P4"], st["P8"], a1, a2, st["bh"])[0]
