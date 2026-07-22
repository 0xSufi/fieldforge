# SPDX-License-Identifier: Apache-2.0
"""M3.1 gates: (a) sphere RCS vs Mie <=1 dB over ka; (c) Z symmetry +
S... reciprocity via Z; (d) refinement. Gate (b) dipole lives in the
p30 driver (needs a feed model). CPU-only tier `mom`."""
import numpy as np
import pytest

from mom.efie import assemble, backscatter_rcs, plane_wave_rhs
from mom.mesh import build_rwg, icosphere
from mom.mie import pec_sphere_backscatter


def _rcs_db_err(ka, subdiv):
    v, t = icosphere(subdiv, radius=1.0)
    r = build_rwg(v, t)
    Z = assemble(v, t, r, ka)
    I = np.linalg.solve(Z, plane_wave_rhs(v, t, r, ka))
    sig = backscatter_rcs(v, t, r, ka, I)
    ref = pec_sphere_backscatter(ka) * np.pi
    return 10 * np.log10(sig / ref), Z


def test_gate_a_sphere_rcs_vs_mie():
    # mesh sized ~ >=8 edges/lambda: subdiv 2 to ka~2, subdiv 3 above
    errs = {}
    for ka in (0.5, 0.8, 1.0, 1.4, 2.0):
        e, _ = _rcs_db_err(ka, 2)
        errs[ka] = e
    for ka in (3.0, 4.0, 5.0):
        e, _ = _rcs_db_err(ka, 3)
        errs[ka] = e
    worst = max(abs(x) for x in errs.values())
    assert worst <= 1.0, errs


def test_gate_c_symmetry():
    v, t = icosphere(2)
    r = build_rwg(v, t)
    Z = assemble(v, t, r, 1.0)
    num = np.linalg.norm(Z - Z.T)
    den = np.linalg.norm(Z)
    assert num / den < 1e-10, num / den


def test_gate_d_refinement():
    e1, _ = _rcs_db_err(1.0, 1)
    e2, _ = _rcs_db_err(1.0, 2)
    assert abs(e2) < abs(e1), (e1, e2)
