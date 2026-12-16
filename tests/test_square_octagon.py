import math

import pytest

from cvm_plaquette import square_octagon as so


@pytest.mark.parametrize("a1,a2,gamma", [(0.3, 0.3, 1.21), (0.35, 0.5, 0.81), (0.5, 0.25, 1.1025)])
def test_against_direct_minimisation(a1, a2, gamma):
    st = so.solve(a1, a2, gamma)
    d = so.minimize_direct(a1, a2, st["bh"], m0=st["m"])
    assert d["bf"] == pytest.approx(so.free_energy(st, a1, a2), abs=1e-8)
    assert d["m"] == pytest.approx(st["m"], abs=1e-4)


def test_critical_point_and_loss():
    assert so.a_c() == pytest.approx(0.268411, abs=2e-6)
    assert so.beta_c() < so.exact_beta_c()
    assert so.exact_beta_c() == pytest.approx(0.695074, abs=1e-6)
    assert so.a_g() == pytest.approx(0.185472, abs=1e-6)
    assert so.solve(0.1855, 0.1855, 1.0) is not None or so.solve(0.186, 0.186, 1.0) is not None
    assert so.solve(0.18, 0.18, 1.0) is None
