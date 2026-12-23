# SPDX-License-Identifier: Apache-2.0
"""M3.2c FDTD cross-check: coupled-stripline section S21 (sealed box).

Geometry (identical to the MoM twin in gen_p31_shielded --fdtd):
  box 24 x 24 x 2 mm, eps_r 2.2 everywhere (stripline), strips at
  mid-height z = 1 mm, w = 1.2 mm, edge gap 0.6 mm:
    strip A: x 0.4..15.0 mm, y 10.2..11.4 (port 1 at the x0 end)
    strip B: x 9.0..23.6 mm, y 12.0..13.2 (port 2 at the xa end)
  overlap 9.0..15.0 mm (6 mm backward-wave section). Band 1.5-5 GHz
  (below the first box mode at ~5.96 GHz).

Construction per the p22 loss-instrument rule: sealed ctx (PEC outer
boundary = the box + ground/cover), canonical FIELD materials
(uniform eps_r 2.2, sheets stay air), strips as near-PEC SIBC masks
built from the rasterized mat. Ports are the standard GpuPort
resistor columns; step loop = solve()'s hook branch (yee step + sibc
applies + ports hook). Runs on a free GPU (ws3); --dry builds
everything but the GPU context.
"""
import ctypes
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
R = Path(__file__).resolve().parent / "reports"

A_MM, B_MM, C_MM = 24.0, 24.0, 2.0
ER = 2.2
W_MM = 1.2
SC = 0.2                       # mm/cell
FMAX = 6e9
NSTEPS = 120000

STRIP_A = (0.4, 15.0, 10.2, 11.4)     # x0, x1, y0, y1 (mm)
STRIP_B = (9.0, 23.6, 12.0, 13.2)


def build():
    from pyff.model import (BoardGeometry, CopperLayerGeometry,
                            LayerRole, Polygon, Stackup, StackupLayer)
    from pyff.ffdtd_solver import FfdtdBoardSolver, GpuPort
    NM = 1_000_000
    nx = int(round(A_MM / SC)) + 1
    ny = int(round(B_MM / SC)) + 1
    nz = int(round(C_MM / SC)) + 1
    lx = np.arange(nx) * SC
    ly = np.arange(ny) * SC
    lz = np.arange(nz) * SC
    # exact-snap: strip sheet must land on the z = 1.0 mm line.
    # B.Cu sheet at 17.5 um; strip = F.Cu sheet at 35 + t_sub + 17.5
    # um -> t_sub = 1.0 mm - 35 um puts F.Cu at exactly 1.0 mm above
    # B.Cu's sheet plane; B.Cu itself sits 17.5 um off the floor -
    # within a tenth of a cell of the PEC boundary, whose plane is
    # the real ground here.
    t_sub = 1.0 - 0.035

    def rect(xa, ya, xb, yb):
        return Polygon(outline=(
            (int(xa * NM), int(ya * NM)), (int(xb * NM), int(ya * NM)),
            (int(xb * NM), int(yb * NM)), (int(xa * NM), int(yb * NM))))
    st = Stackup(layers=(
        StackupLayer("B.Cu", LayerRole.COPPER, 35_000, kicad_layer=34),
        StackupLayer("core", LayerRole.DIELECTRIC_CORE,
                     int(t_sub * NM), epsilon_r=ER),
        StackupLayer("F.Cu", LayerRole.COPPER, 35_000, kicad_layer=3),
    ))
    g = BoardGeometry(
        source="synthetic://p31-coupled", stackup=st,
        copper=(
            CopperLayerGeometry("B.Cu", (rect(0, 0, A_MM, B_MM),),
                                net="GND"),
            CopperLayerGeometry("F.Cu", (rect(*[STRIP_A[i] for i in
                                               (0, 2, 1, 3)]),
                                         rect(*[STRIP_B[i] for i in
                                               (0, 2, 1, 3)])),
                                net="SIG"),
        ), nets=("SIG", "GND"))
    zs = st.copper_sheet_z_nm("F.Cu") / NM
    zg = st.copper_sheet_z_nm("B.Cu") / NM
    ports = [
        GpuPort(1, STRIP_A[0] + SC, (STRIP_A[2] + STRIP_A[3]) / 2,
                zs, zg, "+x", W_MM, 50.0),
        GpuPort(2, STRIP_B[1] - SC, (STRIP_B[2] + STRIP_B[3]) / 2,
                zs, zg, "-x", W_MM, 50.0),
    ]
    sv = FfdtdBoardSolver(g, lx, ly, lz, ports, fmax_hz=FMAX)
    sv.sealed = True
    return sv


def run(sv, sigma=5.8e7 * 1e6):
    """Sealed solve, canonical fields + SIBC strip masks, ports on.
    sigma defaults near-PEC (x1e6) - this is a lossless cross-check.
    """
    from pyff.ffdtd import load_lib
    from pyff.ffdtd_solver import _fp
    lib = load_lib()
    t = sv.t
    mat, eps, kap, port_cells = sv._prepare()
    nx, ny, nz = len(sv.lx), len(sv.ly), len(sv.lz)
    ctx = ctypes.c_void_p()
    assert lib.ff_yee3d_create(ctypes.byref(ctx), nx, ny, nz,
                               ctypes.c_float(0.9), 0, 0, 0) == 0
    assert lib.ff_yee3d_set_dt(ctx, ctypes.c_float(t.dt_norm)) == 0
    keep = []
    ptrs = []
    for a in (t.x.dual, t.y.dual, t.z.dual, t.x.primal, t.y.primal,
              t.z.primal):
        a, p = _fp(a)
        keep.append(a)
        ptrs.append(p)
    assert lib.ff_yee3d_set_graded(ctx, *ptrs) == 0
    # canonical fields (p22 rule): ER dielectric EVERYWHERE - the
    # copper sheets stay dielectric in eps (uniform-fill stripline)
    # and live only in the SIBC masks. Port resistor columns keep the
    # standard board convention (eps 1.0 + their kappa; the resistor
    # dominates). Ports stay painted: they are the termination - this
    # is an S-param instrument, not a Q one.
    mat_a = np.asarray(mat, np.uint8)
    eps_a = np.asarray(eps)
    kap_a = np.asarray(kap)
    # every material with a resistor in it: the column, and the feed
    # sheet cell at its base (copper as sheet material: Ez there is the
    # column's first segment, _sheets)
    port_ids = [i for i in range(len(eps_a)) if kap_a[i] > 0]
    m3 = np.ones_like(mat_a)            # id 1 = ER dielectric
    eps_push = [ER, ER]
    kap_push = [0.0, 0.0]
    for q, pid in enumerate(port_ids):
        m3[mat_a == pid] = 2 + q
        eps_push.append(1.0)
        kap_push.append(float(kap_a[pid]))
    # a column must reach the floor or the termination floats on a
    # series C (symptom: S11 = 0 dB at every frequency, S21 ~20 dB
    # low). Before copper was sheet material the column started one
    # cell above the floor, under the B.Cu paint, and that cell was
    # plugged with PEC here; now it starts on the floor - its base cell
    # is the feed - and nothing needs a plug.
    pec_id = len(eps_push)
    eps_push.append(-1.0)
    kap_push.append(0.0)
    ids = set(range(2, 2 + len(port_ids)))
    for pid in port_ids:
        cols = np.argwhere(mat_a == pid)
        for i, j in {(int(i), int(j)) for i, j, _ in cols}:
            if int(m3[i, j, 0]) not in ids:
                m3[i, j, 0] = pec_id
    eps_push = np.array(eps_push, np.float32)
    kap_push = np.array(kap_push, np.float32)
    mflat = np.ascontiguousarray(m3.transpose(2, 1, 0)).ravel()
    e_arr, e_p = _fp(eps_push)
    k_arr, k_p = _fp(kap_push)
    assert lib.ff_yee3d_set_materials(
        ctx, mflat.ctypes.data_as(ctypes.c_char_p), e_p, k_p,
        len(eps_push)) == 0
    # the sealed-box floor is already PEC (domain boundary), so the
    # B.Cu sheet at k=0 is redundant - and SibcGPU requires k >= 1.
    # SIBC masks carry the strips only.
    mat_sibc = mat_a.copy()
    floor = mat_sibc[:, :, 0]
    floor[eps_a[floor] < 0] = 0
    hooks = sv._make_sibc(ctx, mat_sibc, eps, sigma, 3.35)
    out = {}
    for excite in (1,):
        pctx, freq = sv._attach_ports(lib, ctx, port_cells, excite,
                                      keep)
        src = sv.make_excitation(NSTEPS)
        lib.ff_ports_step_hook.restype = ctypes.c_int
        lib.ff_ports_step_hook.argtypes = [ctypes.c_void_p,
                                           ctypes.c_float,
                                           ctypes.c_int]
        for fn in ("ff_sibc_apply", "ff_sibc2_apply",
                   "ff_sibc3_apply"):
            getattr(lib, fn).restype = ctypes.c_int
        for q in range(NSTEPS):
            assert lib.ff_yee3d_step(ctx, 1, -1, -1, -1, -1,
                                     None) == 0
            assert lib.ff_sibc2_apply(hooks["damp"].ctx) == 0
            assert lib.ff_sibc3_apply(hooks["edge"].ctx) == 0
            assert lib.ff_sibc_apply(hooks["pin"].ctx) == 0
            assert lib.ff_ports_step_hook(pctx, float(src[q]), 1) == 0
        out[excite] = sv._extract(lib, pctx, freq, excite)
        lib.ff_ports_destroy(pctx)
    for h in hooks.values():
        h.close()
    lib.ff_yee3d_destroy(ctx)
    return out, freq


def main():
    sv = build()
    if "--dry" in sys.argv:
        mat, eps, kap, port_cells = sv._prepare()
        print("grid", mat.shape, "eps", list(np.round(eps, 2)),
              "ports", len(port_cells))
        print("DRY_OK")
        return 0
    out, freq = run(sv)
    r1 = out[1]["ports"][1]
    r2 = out[1]["ports"][2]
    s11 = r1["b"] / r1["a"]
    s21 = r2["b"] / r1["a"]
    band = (freq >= 1.5e9) & (freq <= 5.0e9)
    rep = {"id": "p31_fdtd_coupled",
           "f_ghz": list(np.round(freq[band] / 1e9, 3)),
           "s21_db": list(np.round(
               20 * np.log10(np.abs(s21[band]) + 1e-30), 3)),
           "s11_db": list(np.round(
               20 * np.log10(np.abs(s11[band]) + 1e-30), 3))}
    R.mkdir(exist_ok=True)
    (R / "p31_fdtd_coupled.json").write_text(json.dumps(rep))
    print(json.dumps({k: rep[k] for k in ("f_ghz", "s21_db")},
                     indent=1))
    print("FDTD_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
