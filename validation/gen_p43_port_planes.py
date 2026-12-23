# SPDX-License-Identifier: Apache-2.0
"""GPU FDTD ports measured clear of the feed (pyff.port_planes)
-> reports/p43_port_planes.json.

  near      V and I two cells from the feed (0.3 mm), as until 2026-12
  product   solve_geometry_ffdtd: two planes 2.5 h and 4 h in, carried
            back to the same reference plane

Lines of 10, 20 and 40 mm are compared with an ideal line between the
reference planes: Z0 from the Hammerstad-Jensen formula, eps_eff from
the L-2L difference of the 20 and 40 mm NEAR solves - the old ports'
own data, in which everything a port adds cancels. So the reference
owes nothing to the method under test. Compared up to 3.5 GHz, above
which the finite board radiates and an ideal line is not the truth.

A coupled pair (w 1.5, s 0.5, h 0.8) has no closed form here; it is
gated on reciprocity and on not caring which planes are used.

Gates: recip <= 0.005; delay error <= 2.5 ps and at least 5x below
near; pair: recip <= 0.002, moving the planes to 2 h / 3 h changes S by
<= 0.03. NVIDIA GPU, about three minutes."""
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from pyff import port_planes  # noqa: E402
from pyff.analytic import microstrip_z0  # noqa: E402
from pyff.board_sim import (build_board_simspec,  # noqa: E402
                            ports_from_geometry)
from pyff.ffdtd_solver import FfdtdBoardSolver, s_matrix  # noqa: E402
from pyff.model import (BoardGeometry, CopperLayerGeometry,  # noqa: E402
                        LayerRole, PortSpec, Stackup, StackupLayer)
from pyff.run_board_ffdtd import (END_DB, MAX_STEPS,  # noqa: E402
                                  gpu_ports_from_spec, open_grid,
                                  solve_geometry_ffdtd)
from test_run_request import _rect, microstrip_board  # noqa: E402

R = ROOT / "validation" / "reports"
FMAX, C_MM, NM = 6e9, 299.792458e9, 1_000_000


def pair_board(length=30.0, w=1.5, s=0.5, h=0.8, er=4.3):
    st = Stackup(layers=(
        StackupLayer("F.Cu", LayerRole.COPPER, 35_000, kicad_layer=0),
        StackupLayer("core", LayerRole.DIELECTRIC_CORE, int(h * NM),
                     epsilon_r=er, loss_tangent=0.0),
        StackupLayer("B.Cu", LayerRole.COPPER, 35_000, kicad_layer=34)))
    copper = [CopperLayerGeometry(
        "B.Cu", (_rect(-6, -9, length + 6, 9),), net="GND")]
    ports = []
    for net, y in (("P", (w + s) / 2), ("N", -(w + s) / 2)):
        copper.append(CopperLayerGeometry(
            "F.Cu", (_rect(0, y - w / 2, length, y + w / 2),), net=net))
        for end, x, d in (("a", 0.0, "+x"), ("b", length, "-x")):
            ports.append(PortSpec(net + end, int(x * NM), int(y * NM),
                                  "F.Cu", net, direction=d,
                                  width_nm=int(w * NM)))
    return BoardGeometry("synthetic://pair", stackup=st,
                         copper=tuple(copper), ports=tuple(ports),
                         nets=("P", "N", "GND"))


def near(g, nets):
    bp = ports_from_geometry(g, nets=nets)
    spec = build_board_simspec(g, bp, excite_port=bp[0].number,
                               fmax_hz=FMAX, name="p43",
                               refine_nets=nets, pin_edges=False)
    sv = FfdtdBoardSolver(g, *open_grid(spec), gpu_ports_from_spec(spec),
                          fmax_hz=FMAX)
    f, s = s_matrix([sv.solve(p.number, MAX_STEPS, end_db=END_DB)
                     for p in bp])
    planes = port_planes.plan(gpu_ports_from_spec(spec), np.zeros(
        (len(sv.lx), len(sv.ly), len(sv.lz)), np.uint8),
        sv.lx, sv.ly, sv.lz)
    return f, s, sum(p.d_mm[0] for p in planes[:2])


def product(g, nets):
    with tempfile.TemporaryDirectory() as td:
        out = solve_geometry_ffdtd(g, nets, Path(td), FMAX, "p43",
                                   progress=lambda m: None)
    return out["s"], out["meta"]["port_planes"]


def recip(s, band):
    return round(float(np.max(np.abs(
        s - np.transpose(s, (0, 2, 1)))[band])), 5)


def l2l_eps_eff(f, s1, s2, dl):
    """eps_eff from eigenvalues of T(2L) T(L)^-1, median 1.2-2.5 GHz."""
    def t(s):
        s11, s12, s21, s22 = (s[:, 0, 0], s[:, 0, 1], s[:, 1, 0],
                              s[:, 1, 1])
        return np.array([[-(s11 * s22 - s12 * s21) / s21, s11 / s21],
                         [-s22 / s21, 1 / s21]]).transpose(2, 0, 1)
    ev = np.linalg.eigvals(t(s2) @ np.linalg.inv(t(s1)))
    th = np.abs(np.angle(ev)).mean(axis=1)           # < pi below 4 GHz
    b = (f >= 1.2e9) & (f <= 2.5e9)
    return float(np.median(
        (th[b] * C_MM / (2 * np.pi * f[b]) / dl) ** 2))


def ideal(f, length, z0, eeff):
    th = 2 * np.pi * f * np.sqrt(eeff) / C_MM * length
    b, c = 1j * z0 * np.sin(th) / 50, 1j * np.sin(th) / z0 * 50
    den = 2 * np.cos(th) + b + c
    s = np.empty((len(f), 2, 2), complex)
    s[:, 0, 0] = s[:, 1, 1] = (b - c) / den
    s[:, 0, 1] = s[:, 1, 0] = 2 / den
    return s


def against(f, s, ref):
    lo = (f >= 1.2e9) & (f <= 3.5e9)
    ph = np.unwrap(np.angle(s[lo, 1, 0] / ref[lo, 1, 0]))
    slope = np.sum(ph * f[lo]) / np.sum(f[lo] ** 2)
    return {"recip": recip(s, f >= 0.2 * FMAX),
            "ds_max": round(float(np.max(np.abs(s - ref)[lo])), 4),
            "delay_error_ps": round(float(-slope / 2 / np.pi * 1e12), 2)}


def main():
    t0 = time.time()
    runs = {}
    for length in (10.0, 20.0, 40.0):
        g = microstrip_board(length=length)
        f, s, off = near(g, ["SIG"])
        runs[length] = (s, off) + product(g, ["SIG"])
    z0 = microstrip_z0(3.0 / 1.6, 4.3)
    eeff = l2l_eps_eff(f, runs[20.0][0], runs[40.0][0], 20.0)
    lines = {}
    for length, (s, off, s_new, at) in runs.items():
        ref = ideal(f, length - off, z0, eeff)
        lines[f"line_{length:g}mm"] = {
            "near": against(f, s, ref), "product": against(f, s_new, ref),
            "port_planes": {str(k): v for k, v in at.items()}}
    g, band = pair_board(), f >= 0.2 * FMAX
    _, s_near, _ = near(g, ["P", "N"])
    s_new, at = product(g, ["P", "N"])
    keep = port_planes.D1_H, port_planes.D2_H
    port_planes.D1_H, port_planes.D2_H = 2.0, 3.0
    s_alt, _ = product(g, ["P", "N"])
    port_planes.D1_H, port_planes.D2_H = keep
    pair = {"near_recip": recip(s_near, band),
            "product_recip": recip(s_new, band),
            "other_planes_ds": round(float(np.max(np.abs(
                s_new - s_alt)[band])), 4),
            "port_planes": {str(k): v for k, v in at.items()}}
    gates = {k: {
        "recip": v["product"]["recip"] <= 0.005,
        "delay": abs(v["product"]["delay_error_ps"]) <= 2.5,
        "5x_below_near": (5 * abs(v["product"]["delay_error_ps"])
                          <= abs(v["near"]["delay_error_ps"]))}
        for k, v in lines.items()}
    gates["pair"] = {"recip": pair["product_recip"] <= 0.002,
                     "plane_choice": pair["other_planes_ds"] <= 0.03}
    out = {"id": "p43_port_planes", "f_max_ghz": FMAX / 1e9,
           "ideal_line": {"z0_ohm": round(z0, 2),
                          "eps_eff_l2l": round(eeff, 3)},
           "lines": lines, "pair": pair, "gates": gates,
           "gate": all(x for g_ in gates.values() for x in g_.values()),
           "wall_s": round(time.time() - t0, 1)}
    (R / "p43_port_planes.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"ideal_line": out["ideal_line"], "lines": {
        k: {q: v[q] for q in ("near", "product")}
        for k, v in lines.items()}, "pair": {
        k: v for k, v in pair.items() if k != "port_planes"},
        "gates": gates, "gate": out["gate"]}, indent=1))
    return 0 if out["gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
