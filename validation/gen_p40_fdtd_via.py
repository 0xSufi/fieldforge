# SPDX-License-Identifier: Apache-2.0
"""p40 K4 FDTD reference: one-via through-stub transition, 25-50 GHz.

Fixture (shared with gen_p40_ka run_k4 via build_geom - the MoM
side imports THIS builder so the twins cannot drift):
  6-layer synthetic, er 4.2 tan_d 0.02 everywhere, copper t = 0:
    F.Cu  GND plane (z = 0)
    core1 0.3 mm
    In1.Cu SIG strip: w 0.25 mm, x 0.2..7.8, y-centered at 1.5
    core2 0.3 mm
    In2.Cu GND plane (z = 0.6)
    core3 1.2 mm
    B.Cu  (no copper - the via's far end, z = 1.8)
  board 8 x 3 mm; via at (4.0, 1.5): drill 0.3, pad 0.6,
  In1.Cu -> B.Cu. The 1.2 mm residual below the In2 truncation
  plane is an open stub: quarter-wave notch ~30.5 GHz, dead-center
  in band. FDTD barrel radius = pad/2 and antipad = drill/2 + 0.25
  (the rasterizer's conventions) - the analytic stub model uses
  THE SAME radii, so the comparison isolates the stub physics.

Conductors stay painted PEC (twin: MoM sigma=None); dielectric
loss tan_d 0.02 referenced at the notch (loss_f0 30.5 GHz).
Standard CPML solve - stripline fields die out ~e^{-pi d/b} before
the open board edge, so wall condition differences are ~1e-3.

Runs on any CUDA box with core/build/libffdtd.so (multi-arch
sm_61+sm_86: dev-box P5000 or ws3 3090; NEVER the rig).
Writes validation/reports/p40_fdtd_via.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pyff"))
R = Path(__file__).resolve().parent / "reports"

ER = 4.2
TAND = 0.02
SC = 0.05                    # mm/cell
FMAX = 55e9
F_NOTCH = 30.5e9
NSTEPS = 120000
NM = 1_000_000

BOARD_X, BOARD_Y = 8.0, 3.0
W = 0.25
Y0S, Y1S = 1.5 - W / 2, 1.5 + W / 2
X0S, X1S = 0.2, 7.8
VIA_X, VIA_Y = 4.0, 1.5
PORT_X = (0.5, 7.5)
Z_IN1, Z_IN2, Z_BCU = 0.3, 0.6, 1.8


def build_geom():
    from pyff.model import (BoardGeometry, CopperLayerGeometry,
                            LayerRole, Polygon, PortSpec, Stackup,
                            StackupLayer, Via)

    def rect(xa, ya, xb, yb):
        return Polygon(outline=(
            (int(xa * NM), int(ya * NM)),
            (int(xb * NM), int(ya * NM)),
            (int(xb * NM), int(yb * NM)),
            (int(xa * NM), int(yb * NM))))

    st = Stackup(layers=(
        StackupLayer("F.Cu", LayerRole.COPPER, 0, kicad_layer=3),
        StackupLayer("core1", LayerRole.DIELECTRIC_CORE,
                     int(0.3 * NM), epsilon_r=ER,
                     loss_tangent=TAND),
        StackupLayer("In1.Cu", LayerRole.COPPER, 0, kicad_layer=1),
        StackupLayer("core2", LayerRole.DIELECTRIC_CORE,
                     int(0.3 * NM), epsilon_r=ER,
                     loss_tangent=TAND),
        StackupLayer("In2.Cu", LayerRole.COPPER, 0, kicad_layer=2),
        StackupLayer("core3", LayerRole.DIELECTRIC_CORE,
                     int(1.2 * NM), epsilon_r=ER,
                     loss_tangent=TAND),
        StackupLayer("B.Cu", LayerRole.COPPER, 0, kicad_layer=34)))
    g = BoardGeometry(
        source="synthetic://p40-via-stub", stackup=st,
        copper=(
            CopperLayerGeometry("F.Cu",
                                (rect(0, 0, BOARD_X, BOARD_Y),),
                                net="GND"),
            CopperLayerGeometry("In1.Cu",
                                (rect(X0S, Y0S, X1S, Y1S),),
                                net="SIG"),
            CopperLayerGeometry("In2.Cu",
                                (rect(0, 0, BOARD_X, BOARD_Y),),
                                net="GND")),
        vias=(Via(x_nm=int(VIA_X * NM), y_nm=int(VIA_Y * NM),
                  drill_nm=int(0.3 * NM),
                  diameter_nm=int(0.6 * NM),
                  from_layer="In1.Cu", to_layer="B.Cu",
                  net="SIG"),),
        ports=(PortSpec("p1", int(PORT_X[0] * NM),
                        int(VIA_Y * NM), "In1.Cu", "SIG"),
               PortSpec("p2", int(PORT_X[1] * NM),
                        int(VIA_Y * NM), "In1.Cu", "SIG")),
        nets=("SIG", "GND"))
    return g


def main():
    from pyff.ffdtd_solver import FfdtdBoardSolver, GpuPort
    t0 = time.time()
    g = build_geom()
    m = 1.5                                     # margin (mm)
    lx = np.arange(-m, BOARD_X + m + SC / 2, SC)
    ly = np.arange(-m, BOARD_Y + m + SC / 2, SC)
    lz = np.arange(-m, Z_BCU + m + SC / 2, SC)
    ports = [
        GpuPort(1, PORT_X[0], VIA_Y, Z_IN1, Z_IN2, "+x", W, 50.0),
        GpuPort(2, PORT_X[1], VIA_Y, Z_IN1, Z_IN2, "-x", W, 50.0),
    ]
    sv = FfdtdBoardSolver(g, lx, ly, lz, ports, fmax_hz=FMAX)
    sv.loss_f0_hz = F_NOTCH        # tan_d exact at the stub notch
    if "--dry" in sys.argv:
        mat, eps, kap, port_cells = sv._prepare()
        print("grid", mat.shape, "eps", list(np.round(eps, 3)),
              "kap", list(np.round(kap, 5)),
              "ports", len(port_cells))
        print("DRY_OK")
        return 0
    out = sv.solve(1, nsteps=NSTEPS)
    freq = np.asarray(out["freq_hz"], float)
    r1 = out["ports"][1]
    r2 = out["ports"][2]
    s11 = r1["b"] / r1["a"]
    s21 = r2["b"] / r1["a"]
    band = (freq >= 24e9) & (freq <= 51e9)
    rep = {"id": "p40_fdtd_via", "sc_mm": SC, "nsteps": NSTEPS,
           "loss_f0_ghz": F_NOTCH / 1e9,
           "grid": [len(lx), len(ly), len(lz)],
           "f_ghz": [round(f, 4) for f in freq[band] / 1e9],
           "s21_db": [round(v, 4) for v in
                      20 * np.log10(np.abs(s21[band]) + 1e-30)],
           "s11_db": [round(v, 4) for v in
                      20 * np.log10(np.abs(s11[band]) + 1e-30)],
           "wall_s": round(time.time() - t0, 1)}
    R.mkdir(exist_ok=True)
    (R / "p40_fdtd_via.json").write_text(json.dumps(rep))
    i0 = int(np.argmin(rep["s21_db"]))
    print(f"notch {rep['f_ghz'][i0]} GHz  {rep['s21_db'][i0]} dB  "
          f"wall {rep['wall_s']}s")
    print("FDTD_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
