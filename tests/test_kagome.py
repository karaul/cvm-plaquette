import math

import pytest

from cvm_plaquette import kagome as kg


@pytest.mark.parametrize("a,g", [(0.45, 1.3), (0.6, 0.8), (0.5, 1.0)])
def test_against_direct_minimisation(a, g):
    st = kg.solve(a, g)
    d = kg.minimize_direct(a, st["bh"], m0=st["m"] if abs(st["m"]) > 0.05 else 0.2)
    assert d["bf"] == pytest.approx(st["bf"], abs=1e-8)
    assert d["m"] == pytest.approx(st["m"], abs=1e-4)


def test_critical_point():
    assert kg.a_c() == pytest.approx(0.415813, abs=2e-6)
    assert kg.beta_c() == pytest.approx(0.438760, abs=2e-6)
    assert kg.beta_c() < kg.exact_beta_c()
    assert kg.exact_beta_c() == pytest.approx(0.466566, abs=1e-6)


def test_loss_of_symmetric_solution():
    assert kg.a_g() == pytest.approx(1 / math.sqrt(10))
    st = kg.solve(0.3165, 1.0, [25.0, 62.0])
    assert st is not None and st["yAB"] < 1e-3
    assert kg.solve(0.31, 1.0) is None
