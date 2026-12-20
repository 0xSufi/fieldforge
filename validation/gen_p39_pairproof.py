# SPDX-License-Identifier: Apache-2.0
"""M3.10 item 4: bridge3090 NV12_L0L0 as a TRUE differential
pair -> "pair_proof" in reports/p39_diff.json.

P and N legs of one NVHS pair extracted together (In2 corridor,
out/bridge3090_si/nvl_pair_geoms.ffgeo.json.gz), solved through the
CLI with --diff: the via at each end of each leg is a port, so 4
single-ended ports pair into 2 stations - the corridor's differential
2-port. (Until 2026-12-20 there were 8 ports: the extractor drew the
connector pads on every layer and each got a tap.)

Grid (quality plan phase 4): 4 cells across the 0.11 mm trace, cells
4x longer along the route (--cells-per-w 4 --aspect 4) - the same DOF
budget as the square 0.05 mm grid this proof was first banked on,
which drew the trace 2 cells / 0.10 mm wide.

Zdiff recipe:
 1. OPEN every port but the four via ports (Schur-reduce Y); none is
    left to open since the taps went. The mixed-mode file terminated
    every station in its reference, which hung 100 ohm across the line
    three cells from each end; reading stations 1-2 out of it measured
    that loaded line, not the pair.
 2. Mixed-mode the 4-port; image impedance sqrt(B/C) of the DD block.
 3. Keep only points near a quarter wave (|A| <= 0.4) and below the
    first box resonance. sqrt(B/C) is 0/0 at every half wave, and
    the one-cell via port's series reactance X shifts it by
    X Z0 cot(theta) - which vanishes at a quarter wave.

GATE: Zdiff within 5% of Cohn's exact coupled-stripline value for the
cross-section as modeled (width and pitch read off the In2 polygons,
plane spacing and er off the stackup). The 85 ohm design rule is
recorded next to it, NOT gated: see "rule_note" in the report.

    python validation/gen_p39_pairproof.py [--geom F] [--out DIR]
        [--before DIR]   # re-read an older run with the same recipe
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "validation"))

from gen_p39_diff import cohn_z0  # noqa: E402
from mom.cli import main as cli_main  # noqa: E402
from mom.mixedmode import mm_from_se, s_renorm  # noqa: E402
from mom.ports import s_from_y  # noqa: E402
from mom.touchstone import read_touchstone  # noqa: E402
from mom.viastub import reduce_with_loads  # noqa: E402

R = ROOT / "validation" / "reports"
GEOM = ROOT / "out" / "bridge3090_si" / "nvl_pair_geoms.ffgeo.json.gz"
OUT = ROOT / "out" / "bridge3090_si" / "pair"
NAME = "nvl_l0l0_pair"
P, N = "NV12_L0L0_P_A", "NV12_L0L0_N_A"
LEVEL, FLOOR, COVER = "In2.Cu", "In3.Cu", "In1.Cu"
RULE_OHM = 85.0
A_MAX = 0.4


def abcd(s2, z_ref):
    """(A, B, C, D) of a 2-port S referenced to z_ref."""
    s = s_renorm(s2, z_ref, 50.0)
    den = 2 * s[1, 0]
    a = ((1 + s[0, 0]) * (1 - s[1, 1]) + s[0, 1] * s[1, 0]) / den
    b = 50.0 * ((1 + s[0, 0]) * (1 + s[1, 1])
                - s[0, 1] * s[1, 0]) / den
    c = ((1 - s[0, 0]) * (1 - s[1, 1])
         - s[0, 1] * s[1, 0]) / (50.0 * den)
    d = ((1 - s[0, 0]) * (1 + s[1, 1]) + s[0, 1] * s[1, 0]) / den
    return a, b, c, d


def image_z(s2, z_ref):
    """Image impedance sqrt(B/C) of a reciprocal 2-port."""
    _a, b, c, _d = abcd(s2, z_ref)
    with np.errstate(all="ignore"):
        return np.sqrt(b / c)


def corridor_dd(s8, stations):
    """DD 2x2 block (ref 100 ohm) of the via-to-via corridor with
    every other port left OPEN. stations[:2] are the via pairs."""
    keep = [stations[0][0], stations[0][1],
            stations[1][0], stations[1][1]]
    n = s8.shape[0]
    eye = np.eye(n)
    y = (eye - s8) @ np.linalg.inv(eye + s8) / 50.0
    s4 = s_from_y(reduce_with_loads(y, keep, [0.0] * n))
    smm, _ = mm_from_se(s4, [(0, 1), (2, 3)])
    return smm[:2, :2]


def corridor_zdiff(run_dir, name=NAME):
    """Quarter-wave image-impedance Zdiff of a finished CLI run."""
    run_dir = Path(run_dir)
    rep = json.loads((run_dir / f"{name}.report.json").read_text())
    n = rep["n_ports"]
    f, s = read_touchstone(run_dir / f"{name}.s{n}p", n)
    stations = rep["diff"]["stations"]
    modes = rep["validity"]["box_modes_in_band_ghz"]
    f_box = modes[0] * 1e9 if modes else np.inf
    pts = []
    for q in range(len(f)):
        dd = corridor_dd(s[q], stations)
        a = abcd(dd, 100.0)[0]
        z = image_z(dd, 100.0)
        pts.append({"f_ghz": round(f[q] / 1e9, 4),
                    "a": round(float(abs(a)), 3),
                    "z_ohm": round(float(abs(z)), 2),
                    "used": bool(abs(a) <= A_MAX and f[q] < f_box
                                 and np.isfinite(z)
                                 and abs(z.imag) < abs(z.real))})
    used = [p["z_ohm"] for p in pts if p["used"]]
    return {"zdiff_ohm": (round(float(np.median(used)), 2)
                          if used else None),
            "n_z_points": len(used),
            "points_below_box_mode": [p for p in pts
                                      if p["f_ghz"] * 1e9 < f_box],
            "grid": rep["grid"], "n_dofs": rep["n_dofs"],
            "cells_across_w": rep["validity"].get("cells_across_w"),
            "band_mode": rep["band_mode"]}, rep


def cross_section(geometry):
    """(w, pitch, b, er) of the pair as the solver models it."""
    spans = {}
    for cl in geometry.copper:
        if cl.layer_name != LEVEL or cl.net not in (P, N):
            continue
        for poly in cl.polygons:
            v = np.asarray(poly.outline, float) / 1e6
            ext = v.max(axis=0) - v.min(axis=0)
            if cl.net not in spans or ext.max() > spans[cl.net][0]:
                spans[cl.net] = (ext.max(), ext.min(),
                                 v.mean(axis=0)[int(np.argmin(ext))],
                                 (v.min(axis=0)[int(np.argmin(ext))]
                                  + v.max(axis=0)[int(np.argmin(ext))])
                                 / 2)
    w = min(spans[P][1], spans[N][1])
    pitch = abs(spans[P][3] - spans[N][3])
    st = geometry.stackup
    b = abs(st.copper_sheet_z_nm(FLOOR)
            - st.copper_sheet_z_nm(COVER)) / 1e6
    ers = {l.epsilon_r for l in st.layers
           if l.epsilon_r and "mask" not in l.role.value}
    assert len(ers) == 1, f"mixed dielectric {ers}: Cohn needs one er"
    return float(w), float(pitch), float(b), float(ers.pop())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--geom", type=Path, default=GEOM)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--before", type=Path, default=None,
                    help="directory of an earlier run of the same "
                         "pair: re-read with this recipe and record "
                         "it as 'before'")
    ap.add_argument("--no-solve", action="store_true",
                    help="re-read --out instead of solving")
    args = ap.parse_args(argv)
    from pyff.geomcache import load_geometry_cache
    geom = load_geometry_cache(args.geom)[NAME]
    w, pitch, b, er = cross_section(geom)
    cohn = 2 * cohn_z0(w, pitch - w, b, er)[1]
    args.out.mkdir(parents=True, exist_ok=True)
    rc = 0
    if not args.no_solve:
        rc = cli_main([str(args.geom), "--name", NAME,
                       "--band", "0.2:6", "--points", "24",
                       "--gpu", "off", "--level-pick", "area",
                       "--cells-per-w", "4", "--aspect", "4",
                       "--dense-cap", "30000",
                       "--diff", f"{P},{N}",
                       "--out", str(args.out)])
    res, rep = corridor_zdiff(args.out)
    z = res["zdiff_ohm"]
    err = None if z is None else round(100 * (z / cohn - 1), 2)
    out = {"rc": rc,
           "band_mode": rep["band_mode"],
           "n_stations": len(rep["diff"]["stations"]),
           "mm_passivity_sv": rep["diff"]["mm_passivity_sv"],
           "mm_recip": rep["diff"]["mm_recip"],
           "grid": res["grid"], "n_dofs": res["n_dofs"],
           "cells_across_w": res["cells_across_w"],
           "cross_section": {"w_mm": round(w, 4),
                             "pitch_mm": round(pitch, 4),
                             "b_mm": round(b, 6), "er": er},
           "zdiff_ohm": z,
           "zdiff_cohn_ohm": round(cohn, 2),
           "zdiff_err_pct": err,
           "n_z_points": res["n_z_points"],
           "points_below_box_mode": res["points_below_box_mode"],
           "zdiff_rule_ohm": RULE_OHM,
           "zdiff_vs_rule_pct": (None if z is None else round(
               100 * (z - RULE_OHM) / RULE_OHM, 2)),
           "rule_note": (
               "not gated: the cross-section in the board file "
               f"({w:.2f} mm traces on a {pitch:.2f} mm pitch, "
               f"{b / 2:.3f} mm of er {er:g} to each plane) is a "
               f"{cohn:.0f} ohm pair analytically, so no solver "
               "should return 85 here. The stackup is seven equal "
               "dielectrics - it looks like a placeholder, not the "
               "fab stack"),
           "gate": bool(rc == 0 and err is not None
                        and abs(err) <= 5.0),
           "date": time.strftime("%Y-%m-%d"),
           "wall_s": rep["wall_s"]}
    if args.before is not None:
        bres, _ = corridor_zdiff(args.before)
        out["before"] = {
            "grid": bres["grid"], "n_dofs": bres["n_dofs"],
            "zdiff_ohm": bres["zdiff_ohm"],
            "zdiff_err_pct": round(
                100 * (bres["zdiff_ohm"] / cohn - 1), 2),
            "points_below_box_mode": bres["points_below_box_mode"],
            "as_first_banked": {
                "zdiff_ohm": 102.82, "vs_rule_pct": 20.96,
                "why_wrong": (
                    "median of sqrt(B/C) over 0.8-3 GHz read from "
                    "the mixed-mode file: taps terminated in 100 "
                    "ohm across the line, and two of the four "
                    "points sat at the first box mode and the "
                    "half-wave pole (105.7, 21.4, 99.9 ohm next "
                    "to one good 142.5)")}}
    rp = R / "p39_diff.json"
    rj = json.loads(rp.read_text()) if rp.exists() \
        else {"id": "p39_diff"}
    prev = rj.get("pair_proof") or {}
    if prev.get("n_stations", out["n_stations"]) != out["n_stations"]:
        # another network (2026-12-20: 4 stations -> 2, the two pad taps
        # per leg were ports on pads the extractor had drawn on In2)
        out["previous"] = {k: prev.get(k) for k in (
            "date", "n_stations", "n_dofs", "zdiff_ohm", "zdiff_err_pct")}
    elif "previous" in prev:
        out["previous"] = prev["previous"]
    rj["pair_proof"] = out
    if "gates" in rj.get("summary", {}):
        # the summary block is the 2026-08-04 milestone record; only
        # this proof's line is brought up to date
        rj["summary"]["gates"]["pair_proof"] = (
            f"{out['gate']}: zdiff {z} vs Cohn {cohn:.2f} "
            f"({'no usable point' if err is None else f'{err:+.2f}%'}), "
            f"re-banked {out['date']} - was "
            "'recorded (no hard gate): zdiff 102.82 vs 85'")
    rp.write_text(json.dumps(rj, indent=1))
    print(json.dumps(out, indent=1))
    return 0 if out["gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
