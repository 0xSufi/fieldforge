# SPDX-License-Identifier: Apache-2.0
"""M3.7 item 4: loss on the real-board path -> merges a "loss"
section into reports/p36_bench.json.

Gates:
  - conductor alpha through the BOARD path (synthetic wide-strip
    stripline BoardGeometry -> board_to_mom(sigma) -> L/2L gamma)
    within 5% of the exact wide-strip anchor 2 Rs sqrt(er) /
    (eta0 b) [M3.2 anchors; no w-2d/b+2d reference - it has no
    strip-face term]
  - dielectric alpha (tan_d) within 5% of the exact TEM
    pi f sqrt(er) tan_d / c0
  - hackrf_lna_c1 solved LOSSY on the GPU (sigma=5.8e7 copper,
    tan_d=0.02 FR-4): passivity STRICTLY < 1, S21 raw-vs-lossy
    shift recorded.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
R = ROOT / "validation" / "reports"

from mom.board import board_to_mom  # noqa: E402
from mom.ports import gamma_from_l2l, s_from_y, two_port_y  # noqa: E402
from pyff.model import (BoardGeometry, CopperLayerGeometry,  # noqa: E402
                        LayerRole, Polygon, Stackup, StackupLayer)

C0 = 299792458.0
ETA0 = 376.730313668
ER = 2.2
B_MM = 2.0                 # ground spacing (two 1 mm cores)
W_MM = 8.0                 # wide strip: w/b = 4 (anchor regime)
SIGMA = 5.8e7
TAND = 0.02
F = 3.0e9
NM = 1_000_000


def rect(xa, ya, xb, yb):
    return Polygon(outline=(
        (int(xa * NM), int(ya * NM)), (int(xb * NM), int(ya * NM)),
        (int(xb * NM), int(yb * NM)), (int(xa * NM), int(yb * NM))))


def _thru_geom(length_mm):
    st = Stackup(layers=(
        StackupLayer("F.Cu", LayerRole.COPPER, 0, kicad_layer=3),
        StackupLayer("core1", LayerRole.DIELECTRIC_CORE,
                     int(B_MM / 2 * NM), epsilon_r=ER),
        StackupLayer("In1.Cu", LayerRole.COPPER, 0, kicad_layer=1),
        StackupLayer("core2", LayerRole.DIELECTRIC_CORE,
                     int(B_MM / 2 * NM), epsilon_r=ER),
        StackupLayer("B.Cu", LayerRole.COPPER, 0, kicad_layer=34)))
    y0, y1 = 12.0 - W_MM / 2, 12.0 + W_MM / 2
    return BoardGeometry(
        source="synthetic://loss-thru", stackup=st,
        copper=(
            CopperLayerGeometry("F.Cu",
                                (rect(0, 0, length_mm, 24.0),),
                                net="GND"),
            CopperLayerGeometry("In1.Cu",
                                (rect(0, y0, length_mm, y1),),
                                net="SIG"),
            CopperLayerGeometry("B.Cu",
                                (rect(0, 0, length_mm, 24.0),),
                                net="GND")),
        nets=("SIG", "GND"))


def _gamma(sigma, tan_d):
    ss = []
    for ll in (24.0, 48.0):
        m = board_to_mom(_thru_geom(ll), cells_per_w=10,
                         sigma=sigma, tan_d=tan_d)
        y = two_port_y(m.rz, F)
        ss.append((s_from_y(y), ll))
    (s1, l1), (s2, l2) = ss
    return gamma_from_l2l(s1, s2, (l2 - l1) * 1e-3)


def main():
    t0 = time.time()
    out = {}
    # conductor loss anchor (wide strip)
    g_c = _gamma(SIGMA, None)
    rs = np.sqrt(np.pi * F * 4e-7 * np.pi / SIGMA)
    a_exact_c = 2 * rs * np.sqrt(ER) / (ETA0 * B_MM * 1e-3)
    out["alpha_c_np_m"] = float(np.real(g_c))
    out["alpha_c_exact"] = float(a_exact_c)
    out["alpha_c_ratio"] = float(np.real(g_c) / a_exact_c)
    # dielectric loss anchor
    g_d = _gamma(None, TAND)
    a_exact_d = np.pi * F * np.sqrt(ER) * TAND / C0
    out["alpha_d_np_m"] = float(np.real(g_d))
    out["alpha_d_exact"] = float(a_exact_d)
    out["alpha_d_ratio"] = float(np.real(g_d) / a_exact_d)
    ok = (abs(out["alpha_c_ratio"] - 1) < 0.05
          and abs(out["alpha_d_ratio"] - 1) < 0.05)
    # hackrf lossy on the GPU
    try:
        from mom.board import board_to_mom_ml, solve_iports
        from pyff.geomcache import (env_cache_path,
                                    load_geometry_cache)
        cache = load_geometry_cache(env_cache_path())
        g = cache["hackrf_lna_c1"]
        m0 = board_to_mom_ml(g)
        s0, _ = solve_iports(m0, 2.0e9)
        ml = board_to_mom_ml(g, sigma=SIGMA, tan_d=TAND)
        sl, _ = solve_iports(ml, 2.0e9)
        sv = float(np.linalg.svd(sl, compute_uv=False)[0])
        out["hackrf_pec_s21_db"] = round(float(
            20 * np.log10(abs(s0[1, 0]))), 3)
        out["hackrf_lossy_s21_db"] = round(float(
            20 * np.log10(abs(sl[1, 0]))), 3)
        out["hackrf_lossy_passivity_sv"] = sv
        out["hackrf_gpu"] = os.environ.get("FF_MOM_GPU") == "1"
        ok = ok and sv < 1.0
    except Exception as e:                       # noqa: BLE001
        out["hackrf_note"] = f"skipped: {type(e).__name__}: {e}"
        ok = False
    out["gate"] = bool(ok)
    out["wall_s"] = round(time.time() - t0, 1)
    rp = R / "p36_bench.json"
    rep = json.loads(rp.read_text()) if rp.exists() \
        else {"id": "p36_bench"}
    rep["loss"] = out
    (R / "p36_bench.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(out, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
