"""Closed-form cluster variation method (CVM) with the minimal closed cluster.

Ising model, H = -J sum_<fg> s_f s_g - h sum_f s_f, on the three regular
planar lattices.  The basic cluster is the elementary ring of the lattice:

    z = 3  honeycomb lattice,   ring of n = 6 sites (hexagon)
    z = 4  square lattice,      ring of n = 4 sites (plaquette, "2x2")
    z = 6  triangular lattice,  ring of n = 3 sites (triangle)

Notation (A = spin up, B = spin down):

    K     = beta*J                 a = exp(-2K)
    x_A   = site probability       m = x_A - x_B,  theta = x_A
    y_AA, y_AB, y_BB = nearest-neighbour pair probabilities
    gamma : parameter along an isotherm, gamma**z = (x_A/x_B) exp(-2 beta h)

The equilibrium ring probability is a product of pair factors around the
ring, P(s_1..s_n) = x(s_1,s_2) x(s_2,s_3) ... x(s_n,s_1) / Z, Z = tr X^n,
with the symmetric 2x2 matrix X = [[p, 1], [1, q]].  For every lattice

    p (1 - a*gamma) = q (1 - a/gamma) = kappa ,

and kappa**2 follows from a linear (z = 4, 6) or quadratic (z = 3)
equation.  The pair (quasi-chemical, Bethe) approximation is the limit of
an infinitely long ring, kappa**2 = (1 - a*gamma)(1 - a/gamma)/a**2; it is
available as ``state(a, gamma, z, ring=math.inf)``.

Everything below is explicit; no iterations are needed to
obtain a state.  Root finding is used only to locate special points
(binodal for z = 3, 6; critical point for z = 3).

Units: temperatures are reported as tau = T/T_c of the same approximation,
fields and free energies are dimensionless (beta*h, beta*f per site).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

__all__ = [
    "RING",
    "LATTICE_NAME",
    "State",
    "state",
    "trivial_free_energy",
    "critical_a",
    "degeneracy_a",
    "beta_c",
    "beta_g",
    "exact_beta_c",
    "a_of_tau",
    "tau_of_a",
    "gamma_range",
    "degeneracy_gamma",
    "binodal_gamma",
    "binodal",
    "degeneracy_boundary",
    "isotherm",
    "barrier",
    "exact_magnetization",
]

#: ring length n of the basic cluster for coordination number z
RING = {3: 6, 4: 4, 6: 3}
LATTICE_NAME = {3: "honeycomb", 4: "square", 6: "triangular"}


def _check_z(z: int) -> int:
    if z not in RING:
        raise ValueError("z must be 3 (honeycomb), 4 (square) or 6 (triangular)")
    return RING[z]


# ----------------------------------------------------------------------
# the state at given (a, gamma)
# ----------------------------------------------------------------------
@dataclass
class State:
    """Equilibrium state of the ring approximation at given (a, gamma).

    All fields are numpy arrays of the shape of ``gamma``.  Where the
    equations have no solution with positive probabilities, ``physical``
    is False and the other fields are NaN.
    """

    a: float
    z: int
    gamma: np.ndarray
    physical: np.ndarray  #: True where all probabilities are positive
    p: np.ndarray  #: pair factor x_AA / x_AB
    q: np.ndarray  #: pair factor x_BB / x_AB
    y_AA: np.ndarray
    y_AB: np.ndarray
    y_BB: np.ndarray
    x_A: np.ndarray  #: density theta of the lattice gas
    m: np.ndarray  #: magnetization, 2*theta - 1
    bh: np.ndarray  #: beta*h
    bf: np.ndarray  #: beta*f(h) per site, f = e - T s - h m
    bg: np.ndarray  #: beta*g(m) per site, g = f + h m
    ring: float = 0  #: ring length n used (math.inf = pair approximation)

    @property
    def theta(self) -> np.ndarray:
        return self.x_A

    @property
    def nn_correlation(self) -> np.ndarray:
        """<s_f s_g> for nearest neighbours."""
        return 1.0 - 4.0 * self.y_AB

    def ring_probability(self, config) -> np.ndarray:
        """Probability of one configuration of the basic ring.

        ``config`` is a sequence of n spins (+1/-1 or 1/0) listed around
        the ring.
        """
        n = self.ring or RING[self.z]
        if math.isinf(n):
            raise ValueError("no ring probability in the pair approximation (ring = inf)")
        s = [1 if c > 0 else 0 for c in config]
        if len(s) != n:
            raise ValueError(f"need {n} spins for z = {self.z}")
        num = np.ones_like(self.p)
        for i in range(n):
            pair = s[i] + s[(i + 1) % n]
            num = num * (self.p if pair == 2 else self.q if pair == 0 else 1.0)
        return num / _trace_power(self.p, self.q, n)


def _kappa2(a, gamma, n):
    """kappa**2 as a function of (a, gamma) for ring length n."""
    A = 1.0 - a * gamma
    B = 1.0 - a / gamma
    P = A * B
    S = A + B
    with np.errstate(divide="ignore", invalid="ignore"):
        if math.isinf(n):
            w = P / (a * a)
        elif n == 3:
            w = P / (1.0 - S)
        elif n == 4:
            w = P * (P + S) / (P + S - S * S)
        elif n == 6:
            # c2 w^2 + c1 w + c0 = 0 with s = S/P, c = 1/P
            s = S / P
            c = 1.0 / P
            c2 = s**4 - s**3 * c - 3.0 * s * s * c + 2.0 * s * c * c + c * c
            c1 = s**3 + 3.0 * s * s - 4.0 * s * c - 2.0 * c
            c0 = 1.0 + 2.0 * s
            disc = c1 * c1 - 4.0 * c2 * c0
            sq = np.sqrt(np.where(disc >= 0, disc, np.nan))
            # the physical root is the one that is positive for c2 < 0
            w = np.where(c2 < 0, (-c1 - sq) / (2.0 * c2), np.nan)
        else:  # pragma: no cover
            raise ValueError(n)
    return w, A, B


def _eigen(p, q):
    T = p + q
    D = p * q - 1.0
    r = np.sqrt(T * T - 4.0 * D)
    return 0.5 * (T + r), 0.5 * (T - r)


def _trace_power(p, q, n):
    lp, lm = _eigen(p, q)
    return lp**n + lm**n


def _log_trace_power(p, q, n):
    lp, lm = _eigen(p, q)
    return n * np.log(lp) + np.log1p((lm / lp) ** n)


def state(a: float, gamma, z: int = 4, ring=None) -> State:
    """Explicit solution of the CVM equations at given ``a`` and ``gamma``.

    Parameters
    ----------
    a : float
        exp(-2*beta*J), 0 < a < 1 for the ferromagnet (attractive gas).
    gamma : float or array
        Parameter along the isotherm, a < gamma < 1/a.  gamma = 1 is the
        symmetric state m = 0; gamma > 1 gives m > 0.
    z : {3, 4, 6}
        Coordination number.
    ring : None or math.inf
        None (default): the elementary ring of the lattice, n = RING[z].
        math.inf: an infinitely long ring, which is the pair
        (quasi-chemical) approximation for the same z.
    """
    n = _check_z(z)
    if ring is not None:
        if not (math.isinf(ring) or ring == n):
            raise ValueError("ring must be None, RING[z] or math.inf")
        n = ring
    g = np.atleast_1d(np.asarray(gamma, dtype=float))
    w, A, B = _kappa2(a, g, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        ok = np.isfinite(w) & (w > 0) & (A > 0) & (B > 0)
        w = np.where(ok, w, np.nan)
        kappa = np.sqrt(w)
        p = kappa / A
        q = kappa / B
        W = 2.0 + a * g * p * p + (a / g) * q * q
        y_AB = 1.0 / W
        y_AA = a * g * p * p / W
        y_BB = (a / g) * q * q / W
        x_A = y_AA + y_AB
        x_B = y_BB + y_AB
        m = y_AA - y_BB
        bh = 0.5 * np.log(x_A / x_B) - 0.5 * z * np.log(g)
        log_r2 = np.log(y_AB) + 0.5 * np.log(a) - np.log(x_A * x_B) / z
        if math.isinf(n):
            bf = -z * (0.5 * log_r2 + np.log(_eigen(p, q)[0]))
        else:
            bf = -(z / n) * (0.5 * n * log_r2 + _log_trace_power(p, q, n))
        bg = bf + bh * m
    return State(a, z, g, ok, p, q, y_AA, y_AB, y_BB, x_A, m, bh, bf, bg, n)


def trivial_free_energy(a: float, z: int = 4) -> float:
    """beta*g of the trivial state (y_AB = 0): pure energy, no entropy."""
    return 0.25 * z * np.log(a)  # = -(z/2) K


# ----------------------------------------------------------------------
# special temperatures
# ----------------------------------------------------------------------
def _dbh_dm_at_zero(a, z):
    e = 1e-5
    st = state(a, np.array([1.0 - e, 1.0 + e]), z)
    return (st.bh[1] - st.bh[0]) / (st.m[1] - st.m[0])


def critical_a(z: int = 4) -> float:
    """a_c = exp(-2 K_c) of the phase-separation critical point."""
    _check_z(z)
    if z == 4:
        return 0.5 * (5.0 - np.sqrt(17.0))
    if z == 6:
        return 0.6
    # z = 3: susceptibility at m = 0 diverges; a_g = 1/5 < a_c < 1
    return brentq(lambda a: _dbh_dm_at_zero(a, 3), 0.21, 0.6, xtol=1e-14)


def degeneracy_a(z: int = 4) -> float:
    """a_g: below it the state m = 0 with positive probabilities is lost."""
    _check_z(z)
    return {3: 1.0 / 5.0, 4: 1.0 / 3.0, 6: 1.0 / 2.0}[z]


def beta_c(z: int = 4) -> float:
    """Critical beta*J of the ring approximation."""
    return -0.5 * np.log(critical_a(z))


def beta_g(z: int = 4) -> float:
    """beta*J at the top of the region without solutions."""
    return -0.5 * np.log(degeneracy_a(z))


def exact_beta_c(z: int = 4) -> float:
    """Exact critical beta*J of the planar Ising model."""
    _check_z(z)
    if z == 4:
        return 0.5 * np.log(1.0 + np.sqrt(2.0))
    if z == 6:
        return 0.25 * np.log(3.0)
    return 0.5 * np.log(2.0 + np.sqrt(3.0))


def a_of_tau(tau: float, z: int = 4) -> float:
    """a at reduced temperature tau = T/T_c (T_c of this approximation)."""
    return critical_a(z) ** (1.0 / tau)


def tau_of_a(a: float, z: int = 4) -> float:
    return np.log(critical_a(z)) / np.log(a)


# ----------------------------------------------------------------------
# special points on an isotherm
# ----------------------------------------------------------------------
def gamma_range(a: float):
    """Open interval (a, 1/a) of the parameter gamma."""
    return a, 1.0 / a


def _gamma_from_rho(rho):
    return 0.5 * (rho + np.sqrt(rho * rho - 4.0))


def _c2_ring6(a, g):
    A = 1.0 - a * g
    B = 1.0 - a / g
    P = A * B
    S = A + B
    return S**4 - S**3 - 3.0 * S * S * P + 2.0 * S * P + P * P


def degeneracy_gamma(a: float, z: int = 4) -> float:
    """gamma_g >= 1 at which y_AB -> 0.  NaN above the degeneracy temperature.

    For 1/gamma_g < gamma < gamma_g the equations have no solution with
    positive probabilities.
    """
    _check_z(z)
    if a >= degeneracy_a(z):
        return np.nan
    if z == 4:
        return _gamma_from_rho(1.0 / a - 1.0)
    if z == 6:
        return _gamma_from_rho(1.0 / a)
    lo, hi = 1.0, 1.0 / a
    return brentq(lambda g: _c2_ring6(a, g), lo, hi * (1 - 1e-12), xtol=1e-15)


def binodal_gamma(a: float, z: int = 4) -> float:
    """gamma_b > 1 of the coexisting dense phase (beta*h = 0).  NaN for T >= T_c."""
    _check_z(z)
    ac = critical_a(z)
    if a >= ac:
        return np.nan
    if z == 4:
        rho = (1.0 + 3.0 * a * a + np.sqrt((1.0 - a * a) * (1.0 - 5.0 * a * a))) / (2.0 * a)
        return _gamma_from_rho(rho)
    gg = degeneracy_gamma(a, z)
    lo = 1.0 if np.isnan(gg) else gg
    hi = 1.0 / a

    def f(t):  # t in (0, 1) maps to gamma in (lo, hi)
        g = lo + (hi - lo) * t
        return float(state(a, g, z).bh[0])

    # beta*h < 0 just above lo, -> +inf at hi
    t_lo, t_hi = 1e-9, 1.0 - 1e-12
    ts = np.linspace(t_lo, t_hi, 4001)
    vals = state(a, lo + (hi - lo) * ts, z).bh
    idx = np.where(np.isfinite(vals[:-1]) & np.isfinite(vals[1:]) & (vals[:-1] < 0) & (vals[1:] >= 0))[0]
    if len(idx) == 0:
        return np.nan
    i = idx[-1]
    t = brentq(f, ts[i], ts[i + 1], xtol=1e-15)
    return lo + (hi - lo) * t


def binodal(tau, z: int = 4):
    """Coexistence curve: magnetization m_b(tau) of the dense phase.

    The dilute phase has -m_b; densities are (1 -+ m_b)/2.
    """
    taus = np.atleast_1d(np.asarray(tau, dtype=float))
    out = np.full(taus.shape, np.nan)
    for i, t in enumerate(taus):
        if t >= 1.0:
            out[i] = 0.0 if t == 1.0 else np.nan
            continue
        a = a_of_tau(t, z)
        gb = binodal_gamma(a, z)
        if np.isfinite(gb):
            out[i] = state(a, gb, z).m[0]
    return out


def degeneracy_boundary(tau, z: int = 4):
    """Boundary of the region without solutions: m_g(tau) >= 0 (NaN above tau_g)."""
    taus = np.atleast_1d(np.asarray(tau, dtype=float))
    out = np.full(taus.shape, np.nan)
    for i, t in enumerate(taus):
        a = a_of_tau(t, z)
        gg = degeneracy_gamma(a, z)
        if np.isfinite(gg):
            # y_AB = 0 there, so m = y_AA - y_BB with y_AA/y_BB = gamma^2 p^2/q^2
            A = 1.0 - a * gg
            B = 1.0 - a / gg
            ratio = (gg * B / A) ** 2
            out[i] = (ratio - 1.0) / (ratio + 1.0)
    return out


def isotherm(tau: float, z: int = 4, npts: int = 2001) -> State:
    """Whole isotherm -1 < m < 1 at reduced temperature tau.

    Points inside the region without solutions have ``physical == False``.
    The grid is uniform in ln(gamma) and symmetric about gamma = 1.
    """
    a = a_of_tau(tau, z)
    lo, hi = gamma_range(a)
    eps = 1e-9
    g = np.exp(np.linspace(np.log(lo) * (1 - eps), np.log(hi) * (1 - eps), npts))
    return state(a, g, z)


def barrier(tau, z: int = 4):
    """Free-energy excess of the m = 0 state over the coexisting phases.

    Returns beta*[g(m=0) - g(m_b)] per site.  Above tau_g the state m = 0 is
    the symmetric solution gamma = 1; below tau_g it is the trivial state
    y_AB = 0.  In lattice-gas variables the area under the loop of the
    isotherm, int beta*h d(theta) from the binodal to theta = 1/2, equals
    one half of this number.
    """
    taus = np.atleast_1d(np.asarray(tau, dtype=float))
    out = np.full(taus.shape, np.nan)
    for i, t in enumerate(taus):
        if t >= 1.0:
            out[i] = 0.0
            continue
        a = a_of_tau(t, z)
        gb = binodal_gamma(a, z)
        if not np.isfinite(gb):
            continue
        g_coex = state(a, gb, z).bg[0]
        if a > degeneracy_a(z):
            g_mid = state(a, 1.0, z).bg[0]
        else:
            g_mid = trivial_free_energy(a, z)
        out[i] = g_mid - g_coex
    return out


# ----------------------------------------------------------------------
# exact results for comparison
# ----------------------------------------------------------------------
def exact_magnetization(K, z: int = 4):
    """Exact spontaneous magnetization of the planar Ising model.

    Square: Onsager-Yang; triangular: Potts (1952); honeycomb: Naya (1954).
    Zero above the exact critical point.
    """
    _check_z(z)
    K = np.atleast_1d(np.asarray(K, dtype=float))
    x = np.exp(-2.0 * K)
    with np.errstate(divide="ignore", invalid="ignore"):
        if z == 4:
            t = 1.0 - np.sinh(2.0 * K) ** -4
        elif z == 6:
            t = 1.0 - 16.0 * x**6 / ((1.0 + 3.0 * x * x) * (1.0 - x * x) ** 3)
        else:
            t = 1.0 - 16.0 * x**3 * (1.0 + x**3) / ((1.0 - x) ** 3 * (1.0 - x * x) ** 3)
    return np.where(t > 0, np.abs(t) ** 0.125, 0.0)
