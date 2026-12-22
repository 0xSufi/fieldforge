# SPDX-License-Identifier: Apache-2.0
"""bridge3090 NV12_L0L0 pair in the GPU FDTD
-> reports/p48_pair_fdtd.json.

A 30 mm stripline pair on In2 between two ground planes, a via and a
short F.Cu track at each end. Through 2026-12-20 the GPU FDTD never got
a result out of it: -8 dB at the ports after 400 000 steps. What was
wrong, in the order found:

 1. The cutout ended every ground plane 3 mm from the traces, and the
    strips rang against each other. Planes cut by the cutout go on to
    the edge of the grid now.
 2. Both traces were welded to every plane at one via: a 0.13 mm
    clearance ring in cells 0.2 mm long, and via cells that carried no
    net, so the pass that keeps nets apart left them alone. Every port
    drove a short. The solver refuses such a grid now.
 3. Two ports sat on 0.5 mm capacitor pads (|S21| 1.11 one way, 0.71
    the other). A port slides off its own net's pad when the track
    behind it has room.
 4. Those two ports then sat on In2, 0.39 mm past the capacitor vias:
    the F.Cu track from pad to via runs at 1 in 12, the port walker
    wanted 1 in 20 and went on through the via. The via, the F.Cu track
    and the pads hung off the feed, half cleared, and S was 6 %
    non-reciprocal (the fields were not: probed at the feeds, the
    transfer voltages agree to 0.98 flat over the band). A port now
    stays on the layer its track end is on when that track is within 1
    in 8 of an axis; on F.Cu the pair is reciprocal to 0.1 %.

Compared with Cohn's exact coupled-stripline Zdiff for the cross-section
as modeled - what the MoM pair proof is gated on (p39_diff.json) - read
two ways: from the L and C two passive line probes on In2 give (no port
is on In2 now), and as the image impedance of the differential 2-port
near its quarter-wave points (vias and F.Cu included, so not the line).
With --mom (a finished gen_p39_pairproof run) the MoM's SDD21 is listed
next to the FDTD's; the MoM has lossy copper, the FDTD does not, and its
ports are at the vias on In2, so the two are not the same network.

Gates: rung down, passive (sv <= 1.005), reciprocal (<= 0.02). Zdiff
from the line probes is listed against Cohn, not gated since
2026-12-22: with no port on In2 nothing ties In1 to In3 near the line
(one GND via in the cutout, far off), and the probes, which read V
against In1, give 122.9 (-6.9 %) with eps_eff right (4.49); the same
probes on a synthetic pair whose planes are tied at its ports read -3.9 %,
the strip-edge bias of p47. The pair's Zdiff is gated in p39 (MoM) and
thin-layer striplines in p47. Needs KiCad, the bridge3090
board file (not a public board), a GPU and about an hour.

  python validation/gen_p48_pair_fdtd.py --bridge bridge3090.kicad_pcb
      [--geom CACHE.ffgeo.json] [--mom DIR]
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "validation"))

import gen_p39_pairproof as pairproof  # noqa: E402
from gen_p39_diff import cohn_z0  # noqa: E402
from mom.mixedmode import mm_from_se  # noqa: E402

NAME = "bridge_pair"
NETS = [pairproof.P, pairproof.N]
F_MAX = 6e9
MAX_STEPS = 1_600_000
F_LIST_GHZ = (1.5, 2.0, 3.0, 4.0, 5.0, 6.0)
# where the pair is measured from inside: on In2, its planes 3.6 and 5.2
# mm from the capacitor vias. Where its ports were until 2026-12-22
# (y -15.9, 0.4 mm from those vias, unstitched) the probes read eps_eff
# 4.69 in a 4.5 dielectric and Zdiff 122.9: the vias' near field, not
# the line. Further along the mesh is coarser (1.14 mm cells).
PROBE_Y_MM = -14.0


def probes(g, w):
    """Line probes on the two In2 traces at PROBE_Y_MM, along +y."""
    from pyff.run_board_ffdtd import line_probe
    out = []
    for q, net in enumerate(NETS):
        xs = [v[0] for c in g.copper if c.net == net
              and c.layer_name == "In2.Cu" for p in c.polygons
              for v in p.outline]
        out.append(line_probe(g, 101 + q, (min(xs) + max(xs)) / 2e6,
                              PROBE_Y_MM, "In2.Cu", "In1.Cu", "+y", w))
    return out


def geometry(board, cache):
    from pyff.geomcache import load_geometry_cache
    if cache and cache.exists():
        return load_geometry_cache(cache)[NAME]
    from pyff.board_sim import clip_geometry
    from pyff.extract import extract_geometry
    from pyff.kicad_session import headless_board
    with headless_board(board) as (_kicad, b):
        g, _ = extract_geometry(b, NETS + ["GND"], board_path=str(board))
    return clip_geometry(g, NETS, margin_mm=3.0)


def stations(sites):
    """[(iP, iN) at one end, (iP, iN) at the other], 0-based port
    indices: each net's two ports in order along the route (along y)."""
    by_net = {n: sorted((q for q, p in enumerate(sites) if p.net == n),
                        key=lambda q: sites[q].y_nm) for n in NETS}
    assert all(len(v) == 2 for v in by_net.values()), by_net
    return [(by_net[NETS[0]][e], by_net[NETS[1]][e]) for e in (0, 1)]


def dd_block(s4, st):
    smm, _ = mm_from_se(s4, st)
    return smm[:2, :2]


def image_zdiff(f, s, st, band):
    """Median |sqrt(B/C)| of the DD block over the points near a quarter
    wave (|A| <= 0.4), per cluster of such points."""
    pts = []
    for q in np.where(band)[0]:
        dd = dd_block(s[q], st)
        a = pairproof.abcd(dd, 100.0)[0]
        z = pairproof.image_z(dd, 100.0)
        if abs(a) <= pairproof.A_MAX and np.isfinite(z) \
                and abs(z.imag) < abs(z.real):
            pts.append((float(f[q]), float(abs(z))))
    clusters, cur = [], []
    for fq, z in pts:
        if cur and fq - cur[-1][0] > 0.2e9:
            clusters.append(cur)
            cur = []
        cur.append((fq, z))
    if cur:
        clusters.append(cur)
    return [{"f_ghz": round(float(np.median([p[0] for p in c])) / 1e9, 2),
             "z_ohm": round(float(np.median([p[1] for p in c])), 1),
             "n": len(c)} for c in clusters]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bridge", type=Path,
                    help="bridge3090 board file (not a public board)")
    ap.add_argument("--geom", type=Path,
                    help="geometry cache holding 'bridge_pair' instead of "
                         "extracting it")
    ap.add_argument("--mom", type=Path,
                    help="a finished gen_p39_pairproof run directory")
    args = ap.parse_args()
    from pyff.board_sim import ports_from_geometry
    from pyff.run_board_ffdtd import solve_geometry_ffdtd
    t0 = time.time()
    g = geometry(args.bridge, args.geom)
    w, pitch, b, er = pairproof.cross_section(g)
    cohn = 2 * float(cohn_z0(w, pitch - w, b, er)[1])
    bports = ports_from_geometry(g, nets=NETS)
    sites = [p for p in g.ports if p.net in NETS]
    # ports_from_geometry numbers the sites it keeps in their own order
    assert [(p.x_mm, p.y_mm) for p in bports] == [
        (q.x_nm / 1e6, q.y_nm / 1e6) for q in sites]
    st = stations(sites)
    with tempfile.TemporaryDirectory() as td:
        out = solve_geometry_ffdtd(g, NETS, Path(td), F_MAX, NAME,
                                   nsteps=MAX_STEPS,
                                   progress=lambda m: print(m, flush=True),
                                   line_probes=probes(g, w))
    f, s = out["freq"], out["s"]
    band = f >= 0.2 * F_MAX
    sv = float(max(np.linalg.svd(m, compute_uv=False)[0] for m in s[band]))
    rec = float(np.max(np.abs(s - s.transpose(0, 2, 1))[band]))
    planes = out["meta"]["port_planes"]
    lines = out["meta"]["line_probes"]
    zd = sorted({v["pair_zdiff_ohm"] for v in lines.values()
                 if "pair_zdiff_ohm" in v})
    rd = out["meta"]["ring_down"]
    mom = None
    if args.mom:
        from mom.touchstone import read_touchstone
        rep = json.loads((args.mom / f"{pairproof.NAME}.report.json")
                         .read_text())
        fm, sm = read_touchstone(args.mom / f"{pairproof.NAME}.s4p", 4)
        mst = [tuple(x) for x in rep["diff"]["stations"][:2]]
    rows = []
    for x in F_LIST_GHZ:
        k = int(np.argmin(np.abs(f - x * 1e9)))
        dd = dd_block(s[k], st)
        row = {"f_ghz": round(float(f[k]) / 1e9, 3),
               "sdd21_db": round(float(20 * np.log10(abs(dd[1, 0]))), 2),
               "sdd11_db": round(float(20 * np.log10(abs(dd[0, 0]))), 1)}
        if args.mom:
            km = int(np.argmin(np.abs(fm - x * 1e9)))
            dm = dd_block(sm[km], mst)
            row["mom_f_ghz"] = round(float(fm[km]) / 1e9, 3)
            row["mom_sdd21_db"] = round(
                float(20 * np.log10(abs(dm[1, 0]))), 2)
            mom = True
        rows.append(row)
    rep = {
        "id": "p48_pair_fdtd", "date": time.strftime("%Y-%m-%d"),
        "before": {"steps": 400000, "end_db": [-8, -9],
                   "note": "commit 1cdcd24: not rung down, no S"},
        "before_ports_moved": {
            "recip": 0.0609, "passivity_sv": 0.98711,
            "note": "commit f51abb9: capacitor-end ports on In2, 0.39 mm "
                    "past their vias"},
        "cells": out["meta"]["cells"],
        "ports": [{"number": p.number, "net": q.net, "layer": p.layer,
                   "x_mm": round(p.x_mm, 3), "y_mm": round(p.y_mm, 3),
                   "direction": p.direction}
                  for p, q in zip(bports, sites)],
        "ring_down": rd,
        "passivity_sv": round(sv, 5), "recip": round(rec, 5),
        "port_planes": planes, "line_probes": lines,
        "cross_section": {"w_mm": w, "pitch_mm": pitch, "b_mm": b,
                          "er": er},
        "zdiff_cohn_ohm": round(cohn, 2),
        "zdiff_line_probes_ohm": zd[0] if len(zd) == 1 else zd,
        "zdiff_image": image_zdiff(f, s, st, band),
        "mom_zdiff_ohm": json.loads(
            (ROOT / "validation" / "reports" / "p39_diff.json")
            .read_text())["pair_proof"]["zdiff_ohm"],
        "dd": rows, "mom_listed": bool(mom),
        "wall_s": round(time.time() - t0, 1)}
    rep["zdiff_err_pct"] = (
        round(100 * (zd[0] / cohn - 1), 2) if len(zd) == 1 else None)
    rep["gates"] = {
        "rung_down": bool(rd["rung_down"]),
        "passive": bool(sv <= 1.005),
        "reciprocal": bool(rec <= 0.02)}
    rep["zdiff_not_gated"] = (
        "line probes read V against In1; In1 and In3 are not tied near "
        "the line (no port on In2, one GND via in the cutout)")
    rep["gate"] = all(rep["gates"].values())
    (ROOT / "validation" / "reports" / "p48_pair_fdtd.json").write_text(
        json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in (
        "ring_down", "passivity_sv", "recip", "zdiff_cohn_ohm",
        "zdiff_line_probes_ohm", "zdiff_image", "gates", "gate")}, indent=1))
    return 0 if rep["gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
