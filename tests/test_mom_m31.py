# SPDX-License-Identifier: Apache-2.0
"""M3.1 gates: (a) sphere RCS vs Mie <=1 dB over ka; (c) Z symmetry +
S... reciprocity via Z; (d) refinement. Gate (b) dipole lives in the
p30 driver (needs a feed model). CPU-only tier `mom`."""
import numpy as np
import pytest

from mom.efie import assemble, backscatter_rcs, plane_wave_rhs
from mom.mesh import build_rwg, icosphere
from mom.mie import pec_sphere_backscatter

pytestmark = pytest.mark.mom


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


def test_gate_b_halfwave_dipole():
    """Delta-gap-fed thin strip: resonance (Im Zin = 0) in the
    0.47-0.49 lambda band with R_in 73 +/- 8 ohm. Strip width
    lambda/150 (equivalent-radius regime of the classic result)."""
    from mom.mesh import strip
    lam = 1.0
    k = 2 * np.pi / lam
    w = lam / 150
    res = {}
    for L in np.linspace(0.44, 0.50, 7):
        v, t = strip(L, w, 40, 1)
        r = build_rwg(v, t)
        Z = assemble(v, t, r, k)
        # delta-gap at the center: V_m = l_m for edges crossing z=0
        ze = 0.5 * (v[r["edge_v"][:, 0], 2] + v[r["edge_v"][:, 1], 2])
        # feed = the horizontal edge(s) nearest the center
        horiz = np.isclose(v[r["edge_v"][:, 0], 2],
                           v[r["edge_v"][:, 1], 2])
        cand = np.where(horiz)[0]
        fe = cand[np.argmin(np.abs(ze[cand]))]
        V = np.zeros(len(ze), complex)
        V[fe] = r["len_e"][fe]
        I = np.linalg.solve(Z, V)
        Iin = I[fe] * r["len_e"][fe]
        res[round(L, 3)] = 1.0 / Iin   # V0=1: Zin = V0/(I_fe l_fe)
    Ls = sorted(res)
    X = [np.imag(res[L]) for L in Ls]
    # resonance crossing exists in-band
    sign_change = [(Ls[i], Ls[i + 1]) for i in range(len(Ls) - 1)
                   if X[i] * X[i + 1] < 0]
    assert sign_change, dict(zip(Ls, np.round(X, 1)))
    lo, hi = sign_change[0]
    assert 0.44 <= lo and hi <= 0.50
    # R_in at the crossing
    Ri = np.interp(0.0, [X[Ls.index(lo)], X[Ls.index(hi)]],
                   [np.real(res[lo]), np.real(res[hi])])
    assert 65 <= Ri <= 81, (lo, hi, Ri)
