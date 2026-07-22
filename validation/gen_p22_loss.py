# SPDX-License-Identifier: Apache-2.0
"""P2-fidelity item 2 gate: BOARD-LEVEL conductor loss vs Wheeler.

The resonator-Q instrument (window-immune, control-subtracted) run
against SIBC contexts built by the BOARD pathway's mask construction
(FfdtdBoardSolver._make_sibc over a rasterized BoardGeometry) instead
of hand-built masks. Gate: alpha/Wheeler in [0.90, 1.10] at BOTH
resonator lengths. Runs on the rig.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pyff"))
R = Path(__file__).resolve().parent / "reports"

# msl_sibc canonical cross-section (matches the calibration)
import pyff.msl_sibc as MM
from pyff.resonator_q import q_from_ringdown, alpha_from_q, ring_down
from pyff.msl_sibc import wheeler_alpha_c  # closed form


def board_path_ring_down(l_cells, sigma, nsteps):
    """ring_down but with pin/damp/edge built via the BOARD pathway:
    a strip-resonator BoardGeometry -> rasterize -> _make_sibc."""
    import ctypes
    from pyff.ffdtd import FF3D, load_lib
    from pyff.ffdtd_solver import _fp
    from pyff.ffdtd_driver import grid_tables_from_lines
    from pyff.ffdtd_solver import FfdtdBoardSolver, GpuPort

    lib = load_lib()
    nx = l_cells + 120
    SC = MM.SCALE
    lx = np.arange(nx) * SC
    ly = np.arange(MM.NY) * SC
    lz = (np.arange(MM.NZ) - MM.K_GND) * SC   # stackup z=0 at k=K_GND
    x0 = (nx - l_cells) // 2
    # BoardGeometry: ground plane full extent + open strip at K_STRIP
    from pyff.model import (BoardGeometry, CopperLayerGeometry, LayerRole,
                            Polygon, Stackup, StackupLayer)
    NM = 1_000_000
    # EXACT-SNAP (bisection step a): sheets must land exactly on the
    # canonical K_GND/K_STRIP lines. Sheet z's: B.Cu at 17.5um,
    # F.Cu at 35um + t_sub + 17.5um; want their separation to be
    # (K_STRIP-K_GND)*SC exactly -> t_sub = that - 35um. The old
    # (K_STRIP-K_GND-1)*SC put the strip ONE CELL LOW.
    t_sub = (MM.K_STRIP - MM.K_GND) * SC - 0.035
    st = Stackup(layers=(
        StackupLayer("B.Cu", LayerRole.COPPER, 35_000, kicad_layer=34),
        StackupLayer("core", LayerRole.DIELECTRIC_CORE,
                     int(t_sub * NM), epsilon_r=MM.EPS_R),
        StackupLayer("F.Cu", LayerRole.COPPER, 35_000, kicad_layer=3),
    ))
    yc = MM.NY // 2
    w2 = MM.W_CELLS // 2

    def rect(xa, ya, xb, yb):
        return Polygon(outline=(
            (int(xa * NM), int(ya * NM)), (int(xb * NM), int(ya * NM)),
            (int(xb * NM), int(yb * NM)), (int(xa * NM), int(yb * NM))))
    g = BoardGeometry(
        source="synthetic://p22-resonator", stackup=st,
        copper=(
            CopperLayerGeometry("B.Cu", (rect(lx[0], ly[0], lx[-1],
                                              ly[-1]),), net="GND"),
            CopperLayerGeometry("F.Cu", (rect(lx[x0], ly[yc - w2],
                                              lx[x0 + l_cells],
                                              ly[yc + w2]),), net="SIG"),
        ), nets=("SIG", "GND"))
    # NO PORTS: the canonical instrument is probe-only. A port's 50-ohm
    # resistor column painted into the sealed cavity WAS the spurious
    # channel - it capped control Q at 1.4k-9.7k where the canonical
    # reaches 24k-271k, and compressed lossy/control separation.
    sv = FfdtdBoardSolver(g, lx, ly, lz, [], fmax_hz=2e10)
    mat, eps, kap, _pcs = sv._prepare()

    # sealed ctx: graded + materials, NO cpml
    t = sv.t
    ctx = ctypes.c_void_p()
    assert lib.ff_yee3d_create(ctypes.byref(ctx), nx, MM.NY, MM.NZ,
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
    import os
    m3 = np.asarray(mat, np.uint8)
    if os.environ.get("P22_RASTER_MAT") == "1":
        # bisection variant (KEPT for the record): push the rasterized
        # eps table - INCLUDING the eps=-1 node-painted sheets - into
        # the sealed cavity. Node-PEC zeroes ALL E components at the
        # sheet plane (normal Ez included), which detunes fr 18% low
        # and inflates alpha ~25% (ratios 1.244/1.258). The ring-down
        # instrument requires conductors to live in the SIBC masks
        # alone.
        eps_push, kap_push = np.asarray(eps), np.asarray(kap)
        print("  [materials: rasterized (bisection variant)]",
              flush=True)
    else:
        # gate config: FIELD materials exactly as the canonical
        # instrument (dielectric nodes K_GND+1..K_STRIP-1; sheets stay
        # air in eps). The SIBC hooks below are still built by the
        # BOARD pathway over the rasterized mat - that construction is
        # what this gate tests.
        m3 = np.zeros_like(m3)
        m3[:, :, MM.K_GND + 1:MM.K_STRIP] = 1
        eps_push = np.array([1.0, MM.EPS_R], np.float32)
        kap_push = np.zeros(2, np.float32)
        print("  [materials: canonical fields, board-built masks]",
              flush=True)
    mflat = np.ascontiguousarray(m3.transpose(2, 1, 0)).ravel()
    e_arr, e_p = _fp(eps_push)
    k_arr, k_p = _fp(kap_push)
    assert lib.ff_yee3d_set_materials(
        ctx, mflat.ctypes.data_as(ctypes.c_char_p), e_p, k_p,
        len(eps_push)) == 0

    import os
    strip_only = os.environ.get("P22_EDGE_STRIP_ONLY") == "1"
    print(f"  [edge mask: {'STRIP-ONLY' if strip_only else 'all sheets'}]",
          flush=True)
    emask = None
    if strip_only:
        m3s = np.asarray(mat, np.uint8)
        emask = np.zeros(m3s.shape, bool)
        # strip sheet = the F.Cu plane (highest copper k)
        ks = int(np.argmin(np.abs(np.asarray(lz)
                 - st.copper_sheet_z_nm("F.Cu") / NM)))
        emask[:, :, ks] = True
    if emask is not None:
        print(f"  [edge mask cells: {int(emask.sum())}]", flush=True)
    hooks = sv._make_sibc(ctx, mat, eps, sigma, 3.35, edge_mask=emask)
    dt_s = t.dt_seconds
    from pyff.analytic import microstrip_eps_eff
    eeff = microstrip_eps_eff(MM.W_CELLS / (MM.K_STRIP - MM.K_GND - 1),
                              MM.EPS_R)
    f0 = 3e11 / (2.0 * l_cells * SC * np.sqrt(eeff))   # Hz-ish (mm/s)
    tt = np.arange(nsteps)
    fn = f0 * dt_s
    bw = 0.25 * fn
    t0 = 3.2 / bw
    src = np.zeros(nsteps, np.float32)
    n_src = 4000
    src[:n_src] = (np.exp(-(((tt[:n_src] - t0) * bw / 2) ** 2))
                   * np.sin(2 * np.pi * fn * tt[:n_src]))
    out = np.zeros(nsteps, np.float32)
    lib.ff_sibc_hybrid3_run_probe.restype = ctypes.c_int
    src_a, src_p = _fp(src)
    out_a, out_p = _fp(out)
    rc = lib.ff_sibc_hybrid3_run_probe(
        hooks["pin"].ctx, hooks["damp"].ctx, hooks["edge"].ctx, ctx,
        nsteps, 2, x0 + l_cells // 4, yc, MM.K_GND + 3, src_p,
        2, x0 + l_cells // 3, yc, MM.K_GND + 3, out_p)
    assert rc == 0, rc
    for h in hooks.values():
        h.close()
    lib.ff_yee3d_destroy(ctx)
    return np.asarray(out_a), dt_s, f0


# bisection history (per-variant Q table; L250/L350). Mechanisms
# convicted on the way to the green gate:
#  1. ported cavity: the GpuPort 50-ohm resistor column painted into
#     the sealed cavity capped control Q -> compressed separation.
#  2. rasterized eps push: node-painted eps=-1 sheets zero normal Ez
#     at the sheet plane -> fr -18%, alpha +25%.
VARIANTS = [
    {"variant": "ported+exact-snap", "q": [1902, 1436],
     "q_ctrl": [9684, 1401], "ratio": [0.251, None],
     "note": "port resistor column loads sealed cavity"},
    {"variant": "portless rasterized-mat", "q": None,
     "ratio": [1.244, 1.258], "f_res_ghz": [3.04, 2.16],
     "note": "node-PEC sheets detune fr -18%, inflate alpha"},
    {"variant": "strip-only edge mask", "ratio": "bit-identical",
     "note": "edge scope eliminated (56400 cells, flag verified)"},
    {"variant": "substrate thickness", "ratio": "x0.94 analytic",
     "note": "eliminated; strip-center column verified canonical"},
    {"variant": "canonical fields + board masks (GATE)",
     "ratio": [0.996, 0.991], "f_res_ghz": [3.71, 2.68],
     "q": [572, 492], "q_ctrl": [25688, 135431]},
]


def main():
    rep = {"id": "p22_loss", "lengths": {}, "variants": VARIANTS}
    ok = True
    for L in (250, 350):
        tr, dt_s, f0 = board_path_ring_down(L, 5.8e7, 120000)
        trc, _, _ = board_path_ring_down(L, 5.8e7 * 1e6, 120000)
        ql, fr = q_from_ringdown(tr, dt_s, f0)
        qc, _ = q_from_ringdown(trc, dt_s, f0)
        a_sim = alpha_from_q(L, ql, qc)
        a_wh = float(wheeler_alpha_c(np.array([fr]))[0])
        ratio = a_sim / a_wh
        rep["lengths"][L] = {"q": round(ql), "q_ctrl": round(qc),
                             "f_res_ghz": round(fr / 1e9, 3),
                             "ratio": round(ratio, 3)}
        ok &= 0.90 <= ratio <= 1.10
        print(f"L={L}: Q {ql:.0f}/{qc:.0f} fr {fr/1e9:.2f}GHz "
              f"ratio {ratio:.3f}", flush=True)
    rep["all_pass"] = bool(ok)
    (R / "p22_loss.json").write_text(json.dumps(rep, indent=2))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
