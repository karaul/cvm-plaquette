# cvm-plaquette

[![tests](https://github.com/karaul/cvm-plaquette/actions/workflows/tests.yml/badge.svg)](https://github.com/karaul/cvm-plaquette/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25098863.svg)](https://doi.org/10.5281/zenodo.25098863)
[![arXiv](https://img.shields.io/badge/arXiv-2612.06364-b31b1b.svg)](https://arxiv.org/abs/2612.06364)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Closed-form cluster variation method (CVM) for the Ising model / lattice gas
on the three regular planar lattices, with the smallest closed cluster as the
basic one:

| lattice    | z | basic cluster      |
|------------|---|--------------------|
| honeycomb  | 3 | hexagon (6 sites)  |
| square     | 4 | plaquette (2×2)    |
| triangular | 6 | triangle (3 sites) |

The module `cvm_plaquette.kagome` treats the kagome lattice (z = 4), where
each bond separates a triangle from a hexagon and carries two pair factors,
one per side; two scalar equations remain (arXiv:2612.06364 v2, Sec. 4).
The module `cvm_plaquette.square_octagon` treats the 4.8.8 lattice (z = 3),
with squares and octagons and two couplings; six polynomial equations,
solved by Newton's method (Sec. 4.3).

In this approximation the equilibrium state is known **explicitly**: no
iterations and no message passing.  The code returns isotherms, the binodal,
pair and cluster probabilities and the free energy, and it tells you where
inside the binodal the equations have **no solution with positive
probabilities** (the "region without solutions").

It accompanies the paper

> E. V. Votyakov, *Closed-form ring cluster variation method on planar
> lattices: explicit solution, the region without solutions, and open code*,
> [arXiv:2612.06364](https://arxiv.org/abs/2612.06364) (2026).

and the journal articles it builds on: E. V. Votyakov and Yu. K. Tovbin,
Russ. J. Phys. Chem. A **97**, 1089 (2023) and **97**, 947 (2023).

## Install

    pip install -e .

Requires Python ≥ 3.9, numpy, scipy; matplotlib for the figures; pytest for
the tests.

## Quick start

```python
import numpy as np
import cvm_plaquette as cp

cp.beta_c(4)                 # 0.412258  critical J/kT, square lattice
cp.beta_c(4) / cp.beta_g(4)  # 0.750507  top of the region without solutions

iso = cp.isotherm(tau=0.70, z=4)       # tau = T/Tc
ok = iso.physical                      # False inside the region without solutions
theta, bh, y_AB = iso.theta[ok], iso.bh[ok], iso.y_AB[ok]

cp.binodal([0.9, 0.8, 0.7], z=4)       # magnetization of the dense phase
cp.degeneracy_boundary(0.7, z=4)       # where y_AB reaches zero

st = cp.state(a=0.45, gamma=1.3, z=4)  # one state, a = exp(-2J/kT)
st.m, st.bh, st.bf, st.ring_probability([1, 1, -1, -1])
```

The pair (quasi-chemical) approximation is the limit of an infinitely long
ring in the same formulas, `p*q = 1/a**2` instead of the ring expression:

```python
import math
cp.state(a=0.45, gamma=1.3, z=4, ring=math.inf)   # QCA from the same code
```

`python scripts/make_figures.py` writes the three figures of the paper into
`figures/` in a few seconds.

## What is inside

- `cvm_plaquette/model.py` — the explicit solution and everything derived from it.
- `cvm_plaquette/qca.py` — quasi-chemical (Bethe) approximation, for comparison.
- `cvm_plaquette/minimize.py` — an independent check: direct numerical
  minimization of the CVM functional, sharing no formulas with `model.py`.
- `tests/` — the closed form is checked to be a stationary point of the
  functional for all three lattices; published critical and degeneracy
  temperatures and the exact low-temperature series are reproduced.

      pytest

## Notation

`a = exp(-2J/kT)`; `gamma` is the parameter along an isotherm,
`gamma**z = (x_A/x_B) exp(-2h/kT)`; `m = 2*theta - 1`.  The ring probability
is a product of pair factors around the ring, `P = x x ... x / tr X^n` with
`X = [[p, 1], [1, q]]` and

    p (1 - a*gamma) = q (1 - a/gamma) = kappa .

See the module docstring of `model.py` and the paper for the formulas.

## Questions

The author is glad to explain any detail privately: karaul@gmail.com.

## License

MIT, see `LICENSE`.  If you use this code or method in a publication, please cite
[arXiv:2612.06364](https://arxiv.org/abs/2612.06364) (`CITATION.cff`); for the plaquette as a replacement of
the pair (Bethe) approximation in belief propagation and tensor-network contraction, please also cite
[arXiv:2612.15298](https://arxiv.org/abs/2612.15298).
