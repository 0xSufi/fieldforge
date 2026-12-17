# SPDX-License-Identifier: Apache-2.0
"""Stage C close: ffdtd patch pattern with the PROPER edge feed (the
board solver's own port), FaceDumper -> nf2ff at f_res; compare vs the
openEMS twin (same physical structure, normal-orientation mirror)."""
import ctypes
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
R = Path(__file__).resolve().parent / "reports"

from pyff.canon_battery import case_patch
from pyff.cpml import CpmlParams, axis_cpml_tables
from pyff.ffdtd_solver import _fp
from pyff.fielddump import FaceDumper
from pyff.nf2ff import directivity_db, far_field

F_RES = 3.3927e9


def main():
    base = case_patch().solver
    # the canonical patch z-domain (31 planes, CPML 12+12) leaves no
    # room for a CLOSED nf2ff box - its z-faces sliced through the
    # substrate (Dmax survived, the pattern shape did not). Extend z
    # both ways with uniform air so box and CPML both fit clear.
    from pyff.ffdtd_solver import FfdtdBoardSolver
    lz0 = np.asarray(base.lz, np.float64)
    dz0 = lz0[1] - lz0[0]
    dz1 = lz0[-1] - lz0[-2]
    below = lz0[0] - dz0 * np.arange(20, 0, -1)
    above = lz0[-1] + dz1 * np.arange(1, 21)
    lz_ext = np.concatenate([below, lz0, above])
    sv = FfdtdBoardSolver(base.geometry, base.lx, base.ly,
                          list(lz_ext), base.ports,
                          fmax_hz=base.fmax_hz)
    lib, t = sv.lib, sv.t
    lib.ff_ports_step_hook.restype = ctypes.c_int
    lib.ff_ports_step_hook.argtypes = [ctypes.c_void_p, ctypes.c_float,
                                       ctypes.c_int]
    for fn in ("ff_yee3d_step", "ff_yee3d_read"):
        getattr(lib, fn).restype = ctypes.c_int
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
    mat, eps, kap, pcs = sv._prepare()
    mflat = np.ascontiguousarray(
        np.asarray(mat).transpose(2, 1, 0)).ravel()
    e_arr, e_p = _fp(np.asarray(eps))
    k_arr, k_p = _fp(np.asarray(kap))
    assert lib.ff_yee3d_set_materials(
        ctx, mflat.ctypes.data_as(ctypes.c_char_p), e_p, k_p,
        len(eps)) == 0
    d = sv.cpml_depth
    tabs = []
    for ax in (t.x, t.y, t.z):
        for a in axis_cpml_tables(ax.primal, ax.dual, t.dt_norm, d, d,
                                  CpmlParams.for_band(sv.fmax_hz,
                                                      t.scale_mm)):
            a, p = _fp(a)
            keep.append(a)
            tabs.append(p)
    assert lib.ff_yee3d_set_cpml(ctx, d, d + 1, d, d + 1, d, d + 1,
                                 *tabs) == 0
    pctx, freq = sv._attach_ports(lib, ctx, pcs, 1, keep)

    class _Sim:
        def read(self, comp):
            buf = np.empty(nx * ny * nz, np.float32)
            assert lib.ff_yee3d_read(ctx, comp, buf.ctypes.data_as(
                ctypes.POINTER(ctypes.c_float))) == 0
            return buf.reshape(nz, ny, nx).transpose(2, 1, 0)

    NS = 50000
    src = sv.make_excitation(NS)
    m = d + 4
    box = (m, nx - m, m, ny - m, m, nz - m)
    EVERY = 12
    fd = FaceDumper(_Sim(), t, box, EVERY, t.dt_seconds)
    for q in range(NS):
        assert lib.ff_yee3d_step(ctx, 1, -1, -1, -1, -1, None) == 0
        assert lib.ff_ports_step_hook(pctx, float(src[q]), 1) == 0
        if q % EVERY == 0:
            fd.snap()
    faces = fd.faces(F_RES)
    theta = np.radians(np.arange(0, 181, 2))
    phi = np.radians(np.arange(0, 361, 5))
    E_th, E_ph = far_field(faces, F_RES, theta, phi)
    D = directivity_db(E_th, E_ph, theta, phi)
    np.savez(R / "p15_patch_fres_ffdtd_edgefed.npz", theta=theta,
             phi=phi, D_db=D, f_hz=F_RES)
    im = np.unravel_index(np.argmax(D), D.shape)
    print(f"ffdtd EDGE-FED: Dmax {D.max():.2f} dB at theta "
          f"{np.degrees(theta[im[0]]):.0f} phi "
          f"{np.degrees(phi[im[1]]):.0f}", flush=True)

    oe = np.load(R / "p15_patch_fres_oems.npz")
    Dfm = D[::-1, :]                    # inverted stackup mirror
    Do = oe["D_db"]
    msk = (Dfm > Dfm.max() - 10) | (Do > Do.max() - 10)
    dd = np.abs(Dfm - Do)[msk]
    rep = {"id": "p15_nf2ff", "f_res_ghz": 3.3927,
           "ffdtd_dmax_db": round(float(D.max()), 2),
           "oems_dmax_db": round(float(Do.max()), 2),
           "dmax_delta_db": round(float(abs(Dfm.max() - Do.max())), 2),
           "main_lobe_mean_delta_db": round(float(dd.mean()), 2),
           "main_lobe_p90_delta_db": round(
               float(np.percentile(dd, 90)), 2),
           "gate_1db": bool(abs(Dfm.max() - Do.max()) <= 1.0
                            and dd.mean() <= 3.0)}
    (R / "p15_nf2ff.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    lib.ff_ports_destroy(pctx)
    lib.ff_yee3d_destroy(ctx)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
