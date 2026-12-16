# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from mom.mesh import build_rwg, icosphere, strip

pytestmark = pytest.mark.mom


def test_icosphere_geometry():
    v, t = icosphere(2, radius=2.0)
    assert np.allclose(np.linalg.norm(v, axis=1), 2.0, rtol=1e-12)
    r = build_rwg(v, t)
    # closed mesh: every edge interior; Euler: Ne = 3/2 Nt
    assert len(r["len_e"]) == 3 * len(t) // 2
    # total area approaches sphere area from below
    assert 0.97 < r["area"].sum() / (4 * np.pi * 4) < 1.0


def test_strip_rwg():
    v, t = strip(1.0, 0.02, 20, 1)
    r = build_rwg(v, t)
    assert len(t) == 40
    assert len(r["len_e"]) > 0
    # free vertices belong to their triangles
    for e in range(len(r["len_e"])):
        for s in range(2):
            ti = r["tri_pm"][e, s]
            assert r["free_v"][e, s] in t[ti]
