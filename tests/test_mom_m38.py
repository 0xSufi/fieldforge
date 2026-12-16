# SPDX-License-Identifier: Apache-2.0
"""M3.8 gates: edge-singular basis (row-grouped couplings,
augmentation-only invariant, Z0 convergence)."""
import numpy as np
import pytest

from mom.edgebasis import (assemble_with_edges, edge_dofs,
                           edge_transforms, nport_y_edges,
                           two_port_y_edges)
from mom.ports import two_port_y
from mom.rooftop import RooftopZ
from mom.shielded import Stack, z_pars

pytestmark = pytest.mark.mom

C0 = 299792458.0


def _small_rz():
    """Tiny asymmetric two-strip layout: interior + wall-touching
    metal, distinct edge rows, so every coupling path is hit."""
    nx, ny = 6, 9
    mask = np.zeros((nx, ny), bool)
    mask[:, 2:4] = True          # full-length strip (wall ports)
    mask[2:5, 6:8] = True        # floating interior patch
    return RooftopZ(6e-4, 9e-4, nx, ny, mask,
                    Stack(((1.0, 5e-4), (1.0, 5e-4)), 1), km=2)


def _brute_zz(rz, freq):
    """First-principles reference: explicit mode sums for every
    edge coupling (no product-to-sum identity, no grouping, no
    shared tables) - independent of the implementation path."""
    t = rz._tables()
    kx, ky = t["kx"], t["ky"]
    z_tm, z_te = z_pars(freq, t["krho2"], rz.stack)
    gxx = -(t["kx2"] * z_tm + t["ky2"] * z_te) / t["krho2"]
    gxy = -(kx[:, None] * ky[None, :]) * (z_tm - z_te) \
        / t["krho2"]
    gxx[:, 0] = 0.0
    gxy[0, :] = 0.0
    gxy[:, 0] = 0.0
    a, b = rz.a, rz.b
    dx, dy = a / rz.nx, b / rz.ny
    em = np.where(np.arange(len(kx)) == 0, 1.0, 2.0)
    en = np.where(np.arange(len(ky)) == 0, 1.0, 2.0)
    fx = dx * np.sinc(kx * dx / 2 / np.pi) ** 2
    fy = dy * np.sinc(ky * dy / 2 / np.pi)
    gxw = dx * np.sinc(kx * dx / 2 / np.pi)
    gyw = dy * np.sinc(ky * dy / 2 / np.pi) ** 2
    tc, ts = edge_transforms(ky, dy)
    cxx = (em[:, None] / a) * (2.0 / b) * gxx * (fx * fx)[:, None]
    cxy = (2.0 / a) * (en[None, :] / b) * gxy \
        * (fx * gxw)[:, None]
    edges = edge_dofs(rz)
    ne = len(edges)
    n = rz.n
    wh = {e: (0.5 if e[0] in (0, rz.nx) else 1.0) for e in edges}

    def yrow(e):
        yl = (e[1] if e[2] == 0 else e[1] + 1) * dy
        sg = 1.0 if e[2] == 0 else -1.0
        return np.sin(ky * yl) * tc + sg * np.cos(ky * yl) * ts

    zz = np.zeros((n + ne, n + ne), complex)
    for eidx, e in enumerate(edges):
        cxe = np.cos(kx * e[0] * dx)
        yr = yrow(e)
        for p in range(rz.nux):
            v = -np.sum(cxx * np.outer(
                cxe * np.cos(kx * rz.ix[p] * dx),
                yr * fy * np.sin(ky * (rz.jx[p] + 0.5) * dy)))
            zz[n + eidx, p] = v * rz.wx_half[p] * wh[e]
        for q in range(rz.nuy):
            v = -np.sum(cxy * np.outer(
                cxe * np.sin(kx * (rz.iy[q] + 0.5) * dx),
                yr * gyw * np.cos(ky * rz.jy[q] * dy)))
            zz[n + eidx, rz.nux + q] = v * rz.wy_half[q] * wh[e]
        for fidx, f in enumerate(edges):
            v = -np.sum(cxx * np.outer(
                cxe * np.cos(kx * f[0] * dx), yr * yrow(f)))
            zz[n + eidx, n + fidx] = v * wh[e] * wh[f]
    zz[:n, n:] = zz[n:, :n].T
    zz[:n, :n] = rz.assemble(freq)
    return zz


def test_edge_blocks_match_brute_force():
    rz = _small_rz()
    freq = 5e9
    zz, edges = assemble_with_edges(rz, freq)
    ref = _brute_zz(rz, freq)
    assert len(edges) > 4
    scale = np.max(np.abs(ref))
    assert np.max(np.abs(zz - ref)) / scale < 1e-10


def test_edges_are_pure_augmentation():
    rz = _small_rz()
    zz, _ = assemble_with_edges(rz, 5e9)
    assert np.array_equal(zz[:rz.n, :rz.n], rz.assemble(5e9))


def test_nport_matches_two_port():
    rz = _small_rz()
    y2 = two_port_y_edges(rz, 3e9)
    yn = nport_y_edges(rz, 3e9,
                       [('x0', 0, None), ('xa', 0, None)])
    assert np.allclose(y2, yn, rtol=0, atol=1e-14)


def test_edge_z0_beats_rect():
    """Coarse Rautio strip (4 cells/w): the edge basis must cut
    the Z0 error at least 3x (full ladder banked in p37: 3.66% ->
    0.45%)."""
    w = 1.4423896e-3
    dy = w / 4
    marg = int(np.ceil(1.5e-3 / dy))
    ny = 4 + 2 * marg
    nx = 20
    length = 2.4e-3
    mask = np.zeros((nx, ny), bool)
    mask[:, marg:marg + 4] = True
    rz = RooftopZ(length, ny * dy, nx, ny, mask,
                  Stack(((1.0, 5e-4), (1.0, 5e-4)), 1), km=8)
    errs = {}
    for use_edges, fn in ((False, two_port_y),
                          (True, two_port_y_edges)):
        rows, rhs = [], []
        for f in np.linspace(2e9, 10e9, 5):
            y11 = fn(rz, f)[0, 0]
            bl = 2 * np.pi * f / C0 * length
            rows.append([-1.0 / np.tan(bl), 2 * np.pi * f])
            rhs.append(np.imag(y11))
        sol, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs),
                                  rcond=None)
        errs[use_edges] = abs(1.0 / sol[0] - 50.0) / 50.0
    assert errs[True] < errs[False] / 3
    assert errs[True] < 0.01



def test_thick_three_sheet_toy():
    """Mid-edge three-sheet thick model: builds, reciprocal,
    and shifts Z0-proxy DOWN vs zero thickness (thickness always
    lowers stripline Z0)."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent
                           / "validation"))
    from gen_p37_thick import two_port_y_thick, two_sheet_model
    nx, ny = 16, 24
    mask = np.zeros((nx, ny), bool)
    mask[:, 10:14] = True
    args = (16 * 0.2e-3, 24 * 0.1e-3, nx, ny, mask, 2.2, 1.58e-3)
    y0 = two_port_y_thick(two_sheet_model(*args, 0.0), 2e9)
    y3 = two_port_y_thick(
        two_sheet_model(*args, 0.08e-3, mid_edge=True), 2e9)
    assert abs(y3[0, 1] - y3[1, 0]) < 1e-9 * abs(y3[0, 1])
    # thicker metal => lower Z0 => larger |Im y11| on the
    # inductive thru at fixed frequency
    assert np.imag(y3[0, 0]) < np.imag(y0[0, 0]) < 0
if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
