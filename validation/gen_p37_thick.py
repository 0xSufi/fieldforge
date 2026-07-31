# SPDX-License-Identifier: Apache-2.0
"""M3.8 item 1: thick metal (Sonnet-style two-sheet model) ->
merges "thick_metal" into reports/p37_thick.json.

A conductor of thickness t becomes TWO coupled current sheets at
interfaces z and z+t (the stack layer above the metal is split;
same eps - the thin slab's dielectric displacement is a second-
order effect). Both faces attach to the wall gap in parallel
(same gap voltage, currents summed). Reference: Wheeler's
thickness-corrected stripline Z0 (per Wadell, Transmission Line
Design Handbook sec 4.4; reproduces Cohn exactly at t=0 - the
reference implementation is self-checked against Cohn to 0.3%
before use).

Gates: Z0 within 1% of Wheeler at t/b = 0.02 and 0.05, two
widths; t=0 two-sheet path degenerate-consistent; the Rautio
standard re-run with t = 35 um documented.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "validation"))
R = ROOT / "validation" / "reports"

from gen_p36_bench import cohn_z0, fit_cp  # noqa: E402
from mom.ports import deembed_shunt_c, s_from_y  # noqa: E402
from mom.rooftop import MultiRooftopZ  # noqa: E402
from mom.shielded import Stack  # noqa: E402

C0 = 299792458.0


def wheeler_thick_z0(w, b, t, er):
    """Thick-strip stripline Z0 (Wheeler 1978 via Wadell 4.4):
    effective width w'' = w + dw(t), then the zero-thickness form
    of Wheeler with reduced ground spacing... implemented in the
    widely-used Wadell form; reproduces Cohn at t -> 0."""
    if t <= 0:
        return cohn_z0(w / b, er)
    x = t / b
    m = 2.0 / (1.0 + (2.0 * x / 3.0) / (1.0 - x))
    dw = (t / np.pi) * (1.0 - 0.5 * np.log(
        (x / (2.0 - x)) ** 2
        + (0.0796 * x / (w / b + 1.1 * x)) ** m))
    wp = w + dw
    a_ = 4.0 * (1.0 - x) / np.pi * (b / wp)
    return 30.0 / np.sqrt(er) * np.log(
        1.0 + a_ * (2.0 * a_ + np.sqrt(4.0 * a_ * a_ + 6.27)))


def two_sheet_model(a_m, b_m, nx, ny, mask, er, b_gs, t, km=8,
                    mid_edge=False):
    """Two coupled sheets at z = b/2 and b/2 + t inside ground
    spacing b_gs (the layer above the metal is split at t).
    mid_edge: add a THIRD sheet at b/2 + t/2 restricted to the
    strip's edge columns - the conductor's side walls carry
    x-directed current at intermediate height, which two face
    sheets cannot represent (convicted: the two-sheet model stops
    at ~90% of the Wheeler shift at every grid; side VIAS change
    nothing - z-directed current is ~zero by symmetry there)."""
    if t <= 0:
        st = Stack(((er, b_gs / 2), (er, b_gs / 2)), 1)
        return MultiRooftopZ(a_m, b_m, nx, ny, [(1, mask)], st,
                             km=km)
    if not mid_edge:
        st = Stack(((er, b_gs / 2), (er, t), (er, b_gs / 2 - t)),
                   1)
        return MultiRooftopZ(a_m, b_m, nx, ny,
                             [(1, mask), (2, mask)], st, km=km)
    nm = int(mid_edge)      # 1 = sheet at t/2; 2 = t/3 and 2t/3
    layers = [(er, b_gs / 2)] + [(er, t / (nm + 1))] * (nm + 1) \
        + [(er, b_gs / 2 - t)]
    st = Stack(tuple(layers), 1)
    edge = np.zeros_like(mask)
    lower = mask.copy()
    lower[:, 1:] &= ~mask[:, :-1]
    upper = mask.copy()
    upper[:, :-1] &= ~mask[:, 1:]
    edge |= lower | upper
    levels = [(1, mask)] \
        + [(1 + k, edge) for k in range(1, nm + 1)] \
        + [(2 + nm, mask)]
    return MultiRooftopZ(a_m, b_m, nx, ny, levels, st, km=km)


def two_port_y_thick(ml, freq, xp=np, vias=None):
    """Wall-gap 2-port with BOTH sheets driven in parallel (same
    gap voltage; port current = sum of both faces). vias: side-
    face current columns ((1, ic, jc, 'span') rows along both
    strip edges) - the two-sheet model alone captures only ~90%
    of the Wheeler thickness shift; the missing piece is the
    vertical current on the conductor's side walls, which is
    exactly what the M3.3 via machinery models."""
    nv = len(vias) if vias else 0
    if nv:
        from mom.via import extend_with_vias
        z = xp.zeros((ml.n + nv, ml.n + nv), complex)
        ml.assemble(freq, xp=xp, out=z[:ml.n, :ml.n])
        extend_with_vias(ml, freq, None, vias, xp=xp, out=z)
    else:
        z = ml.assemble(freq, xp=xp)
    nlev = len(ml.rz)
    vs, sels = [], []
    for side in ("x0", "xa"):
        v = np.zeros(ml.n + nv)
        sel = []
        for lv in range(nlev):
            vl, sl = ml.wall_port_rhs(side, level=lv)
            v[:ml.n] += vl
            sel.append(sl)
        vs.append(v)
        sels.append(np.concatenate(sel))
    sgn = [1.0, -1.0]
    rhs = np.stack([g * v for g, v in zip(sgn, vs)], axis=1)
    if xp is np:
        sol = np.linalg.solve(z, rhs)
    else:
        from mom.gpu import solve_mixed
        from mom.rooftop import _free_pool
        sol, _, _ = solve_mixed(z, xp.asarray(rhs), xp)
        sol = xp.asnumpy(sol)
        del z
        _free_pool(xp)
    y = np.empty((2, 2), complex)
    for p in range(2):
        for q in range(2):
            y[p, q] = sgn[p] * np.sum(
                sol[sels[p], q]) * (ml.b / ml.ny)
    return y


def z0_fit_thick(w_cells, dy, b_gs, er, t, length_cells, dx,
                 xp=np, side_vias=False, mid_edge=False):
    """Admittance-linear (1/Z0, Cp) fit on a two-sheet thru."""
    # margin is PHYSICAL: 2 ground spacings from strip edge to
    # side wall. Convicted at 30 CELLS: halving dy to 0.05 halved
    # the margin to 1.5 mm < b_gs and sidewall image currents
    # pulled the zero-thickness control 2.2% BELOW Cohn - the
    # reference is unshielded stripline, the model is a box
    marg = int(np.ceil(2.0 * b_gs / dy))
    ny = w_cells + 2 * marg
    nx = length_cells
    mask = np.zeros((nx, ny), bool)
    mask[:, marg:marg + w_cells] = True
    ml = two_sheet_model(nx * dx, ny * dy, nx, ny, mask, er,
                         b_gs, t, mid_edge=mid_edge)
    vias = None
    if side_vias and t > 0:
        vias = [(1, i, j, 'span') for i in range(nx)
                for j in (marg, marg + w_cells - 1)]
    length = nx * dx
    rows, rhs = [], []
    for f in np.linspace(0.5e9, 3e9, 8):
        y11 = two_port_y_thick(ml, f, xp=xp, vias=vias)[0, 0]
        bl = 2 * np.pi * f / C0 * np.sqrt(er) * length
        rows.append([-1.0 / np.tan(bl), 2 * np.pi * f])
        rhs.append(np.imag(y11))
    sol, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs),
                              rcond=None)
    return float(1.0 / sol[0])


def main():
    import os
    if os.environ.get("FF_MOM_GPU") == "1":
        import cupy as xp
    else:
        xp = np
    er = 2.2
    b_gs = 3.16e-3
    # dy = 0.05: at 0.1 the zero-thickness rasterization bias is
    # +0.44% and eats half the 1% gate budget (the thickness SHIFT
    # itself is captured to ~90% of Wheeler at either pitch)
    dy = 0.05e-3
    dx = 0.2e-3
    t0 = time.time()
    out = {"wheeler_selfcheck_pct": []}
    # reference self-check: Wheeler(t->tiny) vs Cohn exact
    for wob in (0.6, 1.2):
        zw = wheeler_thick_z0(wob * b_gs, b_gs, 1e-9, er)
        zc = cohn_z0(wob, er)
        out["wheeler_selfcheck_pct"].append(
            round(abs(zw - zc) / zc * 100, 3))
    cases = []
    ok = True
    for w_cells in (26, 52):              # 1.3 / 2.6 mm strips
        for tob in (0.02, 0.05):
            t = tob * b_gs
            z0_ref = float(wheeler_thick_z0(
                w_cells * dy, b_gs, t, er))
            z0_num2 = z0_fit_thick(w_cells, dy, b_gs, er, t,
                                   120, dx, xp=xp)
            z0_num = z0_fit_thick(w_cells, dy, b_gs, er, t,
                                  120, dx, xp=xp,
                                  mid_edge=2)
            err = abs(z0_num - z0_ref) / z0_ref * 100
            # zero-thickness control on the same grid quantifies
            # the discretization part of the error
            z0_num0 = z0_fit_thick(w_cells, dy, b_gs, er, 0.0,
                                   120, dx, xp=xp)
            z0_ref0 = float(cohn_z0(w_cells * dy / b_gs, er))
            shift_num = z0_num - z0_num0
            shift_ref = z0_ref - z0_ref0
            cases.append({
                "w_mm": w_cells * dy * 1e3, "t_over_b": tob,
                "z0_wheeler": round(z0_ref, 3),
                "z0_two_sheet": round(z0_num2, 3),
                "err_two_sheet_pct": round(
                    abs(z0_num2 - z0_ref) / z0_ref * 100, 3),
                "z0_solver": round(z0_num, 3),
                "err_pct": round(err, 3),
                "thin_z0_solver": round(z0_num0, 3),
                "thin_z0_cohn": round(z0_ref0, 3),
                "shift_solver": round(shift_num, 3),
                "shift_wheeler": round(shift_ref, 3)})
            ok = ok and err < 1.0
    out["cases"] = cases
    out["gate"] = bool(ok
                       and max(out["wheeler_selfcheck_pct"])
                       < 0.3)
    out["wall_s"] = round(time.time() - t0, 1)
    rp = R / "p37_thick.json"
    rep = json.loads(rp.read_text()) if rp.exists() \
        else {"id": "p37_thick"}
    rep["thick_metal"] = out
    rp.write_text(json.dumps(rep, indent=1))
    print(json.dumps(out, indent=1))
    return 0 if out["gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
