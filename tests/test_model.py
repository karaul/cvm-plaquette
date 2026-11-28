import itertools
import math

import numpy as np
import pytest

import cvm_plaquette as cp
from cvm_plaquette import qca
from cvm_plaquette.minimize import functional, minimize_functional

ZS = (3, 4, 6)


def ring_distribution(st, z):
    n = cp.RING[z]
    conf = list(itertools.product([0, 1], repeat=n))
    return np.array([st.ring_probability(c)[0] for c in conf])


@pytest.mark.parametrize("z", ZS)
def test_critical_and_degeneracy_temperatures(z):
    published_bc = {3: 0.621426, 4: 0.412258, 6: 0.255413}[z]
    published_tg = {3: 0.77222, 4: 0.750507, 6: 0.736966}[z]
    assert cp.beta_c(z) == pytest.approx(published_bc, abs=2e-6)
    assert cp.beta_c(z) / cp.beta_g(z) == pytest.approx(published_tg, abs=1e-5)
    assert cp.beta_c(z) < cp.exact_beta_c(z)
    assert qca.beta_c(z) < cp.beta_c(z)


@pytest.mark.parametrize("z", ZS)
@pytest.mark.parametrize("tau,rel", [(1.3, 0.2), (0.95, 0.5), (0.85, 0.9), (0.7, 0.97)])
def test_closed_form_is_stationary_point(z, tau, rel):
    """The explicit ring probabilities make the CVM functional stationary."""
    a = cp.a_of_tau(tau, z)
    g = (1.0 / a) ** rel  # 1 < gamma < 1/a
    st = cp.state(a, g, z)
    assert st.physical[0]
    P = ring_distribution(st, z)
    assert P.sum() == pytest.approx(1.0, abs=1e-12)
    bf, m, y = functional(P, a, st.bh[0], z)
    assert bf == pytest.approx(st.bf[0], abs=1e-11)
    assert m == pytest.approx(st.m[0], abs=1e-12)
    assert y[1] == pytest.approx(st.y_AB[0], abs=1e-12)
    # gradient with respect to log-probabilities, projected on sum(P) = 1
    t0 = np.log(P)

    def F(t):
        Q = np.exp(t)
        return functional(Q / Q.sum(), a, st.bh[0], z)[0]

    eps = 1e-6
    grad = np.array([(F(t0 + eps * e) - F(t0 - eps * e)) / (2 * eps) for e in np.eye(len(P))])
    assert np.max(np.abs(grad)) < 1e-8


@pytest.mark.parametrize("z", ZS)
def test_against_direct_minimization(z):
    a = cp.a_of_tau(1.2, z)
    st = cp.state(a, 1.3, z)
    res = minimize_functional(a, st.bh[0], z, m0=float(st.m[0]))
    assert res["bf"] == pytest.approx(st.bf[0], abs=1e-8)
    assert res["m"] == pytest.approx(st.m[0], abs=1e-4)
    assert res["y_AB"] == pytest.approx(st.y_AB[0], abs=1e-4)


@pytest.mark.parametrize("z", ZS)
def test_binodal_has_zero_field(z):
    for tau in (0.99, 0.9, 0.76, 0.6):
        a = cp.a_of_tau(tau, z)
        st = cp.state(a, cp.binodal_gamma(a, z), z)
        assert abs(st.bh[0]) < 1e-10
        assert 0 < st.m[0] < 1


@pytest.mark.parametrize("z", ZS)
def test_degeneracy_boundary(z):
    a = cp.a_of_tau(0.65, z)
    gg = cp.degeneracy_gamma(a, z)
    just_above = cp.state(a, gg * (1 + 1e-7), z)
    just_below = cp.state(a, gg * (1 - 1e-7), z)
    assert just_above.physical[0] and not just_below.physical[0]
    assert just_above.y_AB[0] < 1e-5
    assert abs(just_above.bh[0]) < 1e-5  # the loop returns to h = 0 there
    assert just_above.bg[0] == pytest.approx(cp.trivial_free_energy(a, z), abs=1e-5)
    assert just_above.m[0] == pytest.approx(cp.degeneracy_boundary(0.65, z)[0], abs=1e-5)
    assert np.isnan(cp.degeneracy_gamma(cp.a_of_tau(0.9, z), z))


def test_loop_area_square_lattice():
    """Loop area read off Fig. 1a of Russ. J. Phys. Chem. A 97, 1574 (2023)."""
    assert 0.5 * cp.barrier(0.85, 4)[0] == pytest.approx(0.00668, abs=2e-5)
    assert 0.5 * qca.barrier(0.85, 4)[0] == pytest.approx(0.0108, abs=1e-4)
    tau = np.linspace(0.5, 0.99, 200)
    A = cp.barrier(tau, 4)
    assert 0.76 < tau[np.argmax(A)] < 0.80  # maximum just above tau_g
    assert np.all(np.diff(qca.barrier(tau, 4)) < 0)  # QCA: monotonic


def test_low_temperature_series_square_lattice():
    """Exact series: -beta f = 2K + a^4 + 2a^6 + (9/2)a^8, m = 1 - 2a^4 - 8a^6 - 34a^8."""
    a = 0.03
    st = cp.state(a, cp.binodal_gamma(a, 4), 4)
    d = cp.trivial_free_energy(a, 4) - st.bg[0]
    assert (d - a**4 - 2 * a**6) / a**8 == pytest.approx(4.5, abs=0.02)
    assert (1 - st.m[0] - 2 * a**4 - 8 * a**6) / a**8 == pytest.approx(34, abs=0.3)


@pytest.mark.parametrize("z", ZS)
def test_long_ring_is_the_pair_approximation(z):
    """ring = inf (v = 1/a^2, same u) reproduces the independent QCA module."""
    a = 0.5
    g = np.array([0.6, 0.9, 1.3, 1.8])
    st = cp.state(a, g, z, ring=math.inf)
    assert np.all(st.physical)
    assert st.p * st.q == pytest.approx(1 / a**2)
    assert st.y_AA * st.y_BB / st.y_AB**2 == pytest.approx(1 / a**2)
    assert st.y_AB == pytest.approx(qca.pair_AB(a, st.m), abs=1e-13)
    assert st.bh == pytest.approx(qca.field(a, st.m, z), abs=1e-12)
    assert st.bg == pytest.approx(qca.free_energy(a, st.m, z), abs=1e-12)
