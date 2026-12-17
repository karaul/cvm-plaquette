# cvm-plaquette

[![tests](https://github.com/karaul/cvm-plaquette/actions/workflows/tests.yml/badge.svg)](https://github.com/karaul/cvm-plaquette/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25098862.svg)](https://doi.org/10.5281/zenodo.25098862)
[![arXiv](https://img.shields.io/badge/arXiv-2612.06364-b31b1b.svg)](https://arxiv.org/abs/2612.06364)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Cluster variation method (CVM) for the Ising model / lattice gas on planar
lattices, with the smallest closed cluster (the elementary ring) as the basic
one: a simple and fast replacement for the pair (quasi-chemical, Bethe)
approximation.  The cost is close to that of the pair approximation, the
error of the critical temperature is three to five times smaller:

| lattice    | z | basic clusters        | equations                 | module                         | T_c error (pair) |
|------------|---|-----------------------|---------------------------|--------------------------------|------------------|
| honeycomb  | 3 | hexagon               | closed form (quadratic)   | `cvm_plaquette` (z=3)          | 6.0% (19.9%)     |
| square     | 4 | plaquette 2×2         | closed form (linear)      | `cvm_plaquette` (z=4)          | 6.9% (27.2%)     |
| triangular | 6 | triangle              | closed form (linear)      | `cvm_plaquette` (z=6)          | 7.5% (35.5%)     |
| kagome     | 4 | triangle + hexagon    | 2 scalar equations        | `cvm_plaquette.kagome`         | 6.3% (34.6%)     |
| 4.8.8      | 3 | square + octagon      | 6 polynomial equations    | `cvm_plaquette.square_octagon` | 5.7% (26.5%)     |

On the three regular lattices the equilibrium state is known **explicitly**:
no iterations and no message passing.  On the kagome and 4.8.8 lattices a bond
separates rings of two kinds and carries two pair factors, one per side; the
remaining equations are solved by Newton's method in about a millisecond per
point.  The code returns isotherms, the binodal, pair and cluster
probabilities and the free energy, and it tells you where inside the binodal
the equations have **no solution with positive probabilities** (the "region
without solutions"); its boundary is explicit on all five lattices.

The same construction in three dimensions (2×2×2 cube on the simple cubic
lattice, tetrahedron on fcc, adamantane cage on diamond) is in the companion
package [cvm-cube](https://github.com/karaul/cvm-cube)
([doi:10.5281/zenodo.25098722](https://doi.org/10.5281/zenodo.25098722)).

![Error of T_c: pair approximation vs smallest closed cluster](docs/img/tc_error.png)

*Error of the Ising critical temperature against the exact or best known value.
Grey: the pair (Bethe) approximation, which is also the fixed point of belief
propagation. Blue: the smallest closed cluster, at nearly the same cost.
Planar lattices: this package; 3D: [cvm-cube](https://github.com/karaul/cvm-cube).
Script: `scripts/make_readme_figure.py`.*

It accompanies the paper

> E. V. Votyakov, *Closed-form ring cluster variation method on planar
> lattices and its extension to rings of two kinds and to three dimensions:
> a simple and fast replacement for the pair approximation*,
> [arXiv:2612.06364](https://arxiv.org/abs/2612.06364) (2026; v1 covers the
> three regular lattices, v2 adds kagome, 4.8.8 and the 3D clusters).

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

Rings of two kinds (module functions take `a = exp(-2J/kT)` and the
parameter `gamma` along the isotherm, as above):

```python
from cvm_plaquette import kagome as kg, square_octagon as so

kg.beta_c(), kg.exact_beta_c()   # 0.438760, 0.466566
kg.a_g()                         # 1/sqrt(10): symmetric solution lost
st = kg.solve(a=0.45, gamma=1.3)
st["m"], st["bh"], st["bf"]      # 0.49822, 0.02220, -0.89593
kg.isotherm(0.45, [1.0, 1.1, 1.2, 1.3])   # continuation along gamma

so.beta_c(), so.exact_beta_c()   # 0.657619, 0.695074
so.a_g()                         # 0.185472, root of (u-3)^2 (u+3) = 48, u = 1/a_g
st = so.solve(a1=0.3, a2=0.3, gamma=1.21)  # a1: square sides, a2: octagon-octagon bonds
so.free_energy(st, 0.3, 0.3)     # -0.97451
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
- `cvm_plaquette/kagome.py` — kagome lattice: triangle and hexagon, two pair
  factors per bond; includes its own direct minimization over the 8 + 64 ring
  probabilities.
- `cvm_plaquette/square_octagon.py` — 4.8.8 lattice with two couplings; three
  matrices of pair factors, the octagon-side gauge fixed by `gamma_o = 1`;
  includes a direct minimization over the 16 + 256 ring probabilities.
- `tests/` — the closed form is checked to be a stationary point of the
  functional for all three regular lattices; published critical and
  degeneracy temperatures and the exact low-temperature series are
  reproduced; the kagome and 4.8.8 solvers are checked against direct
  minimization (the 4.8.8 test takes about two minutes).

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

MIT, see `LICENSE`.  Software DOI (all versions): [10.5281/zenodo.25098862](https://doi.org/10.5281/zenodo.25098862); v1.1.0: [10.5281/zenodo.25262411](https://doi.org/10.5281/zenodo.25262411).  If you use this code or method in a publication, please cite
[arXiv:2612.06364](https://arxiv.org/abs/2612.06364) (`CITATION.cff`); for the plaquette as a replacement of
the pair (Bethe) approximation in belief propagation and tensor-network contraction, please also cite
[arXiv:2612.15298](https://arxiv.org/abs/2612.15298).
