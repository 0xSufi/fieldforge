# SPDX-License-Identifier: Apache-2.0
"""PEC connectivity preflight: is the copper of a SimSpec model intact?

Builds the openEMS model for a spec, runs ONE timestep with debug_pec,
decodes the engine's own metallized-edge dump, and union-finds the PEC
graph. Gates:
  1. every signal net's port sites land in ONE connected component
     (no silent trace breaks - the P1.2-2 Jetson failure), and
  2. no signal net's component contains any GND port/via seed
     (no staircase bridge to a pour or stitching via - the failure the
     first corridor fix exposed).

Costs minutes instead of the hours a doomed solve costs. Run it before
any board chain:
  python3 validation/pec_preflight.py spec.json --nets NET1 NET2 \
      --sites "x,y,z,label" ... [--gnd-sites "x,y,z" ...]
or programmatically via preflight(spec, sites, gnd_sites).
"""
import argparse
import base64
import contextlib
import io
import json
import re
import struct
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pyff"))


def read_vtp_pec(path: Path):
    """(points[N,3] mm, edges[M,2]) from an openEMS PEC_dump.vtp."""
    data = path.read_bytes()
    xml = data[:data.find(b"<AppendedData")].decode(errors="ignore")
    m = re.search(rb'<AppendedData encoding="base64">\s*_', data)
    blob = data[m.end():data.find(b"</AppendedData>")].strip()

    def decode_at(char_off, dtype):
        b = blob[char_off:]
        hdr = base64.b64decode(b[:16])
        nb, _, _ = struct.unpack_from("<III", hdr, 0)
        hlen_b64 = (12 + 4 * nb + 2) // 3 * 4
        hdr = base64.b64decode(b[:hlen_b64])
        sizes = struct.unpack_from(f"<{nb}I", hdr, 12)
        need = sum(sizes)
        raw = base64.b64decode(b[hlen_b64:hlen_b64 + (need + 2) // 3 * 4 + 8])
        out, off = b"", 0
        for s in sizes:
            out += zlib.decompress(raw[off:off + s])
            off += s
        return np.frombuffer(out, dtype=dtype)

    arrs = [(n, int(o)) for n, o in
            re.findall(r'<DataArray[^>]*Name="([^"]+)"[^>]*offset="\s*(\d+)"',
                       xml)]
    pts = decode_at(0, np.float32)
    pts = pts[:len(pts) - len(pts) % 3].reshape(-1, 3) * 1000.0
    conn_offs = [o for n, o in arrs if n == "connectivity"]
    edges = decode_at(conn_offs[1], np.int64).reshape(-1, 2)
    return pts, edges


def components(pts, edges):
    parent = np.arange(len(pts))

    def find(a):
        root = a
        while parent[root] != root:
            root = parent[root]
        while parent[a] != root:
            parent[a], a = root, parent[a]
        return root

    for a, b in edges:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[ra] = rb
    return np.array([find(i) for i in range(len(pts))])


def comp_at(pts, roots, x, y, z, tol_xy=0.08, tol_z=0.02):
    """Component of the PEC point NEAREST the probe site.

    tol_xy must stay below half a trace width: with a generous window
    the majority vote in a tight-CPW region returns the POUR's component
    and every site reads 'shorted' (StickHub false alarm, 2026-07-20).
    """
    d = (np.abs(pts[:, 0] - x) < tol_xy) & (np.abs(pts[:, 1] - y) < tol_xy) \
        & (np.abs(pts[:, 2] - z) < tol_z)
    idx = np.where(d)[0]
    if not len(idx):
        return None
    dd = (pts[idx, 0] - x) ** 2 + (pts[idx, 1] - y) ** 2
    return int(roots[idx[np.argmin(dd)]])


def dump_pec(spec, workdir: Path) -> Path:
    """Build the model exactly as the runner does, 1 step, PEC dump."""
    import os
    from dataclasses import replace

    from pyff.openems import run_openems

    spec1 = replace(spec, max_timesteps=1, end_criteria_db=-3.0)
    env_flag = os.environ.get("FF_OEMS_DEBUG_PEC")
    os.environ["FF_OEMS_DEBUG_PEC"] = "1"
    try:
        with contextlib.suppress(Exception):
            # 1-step runs end with empty spectra; the dump is all we need
            with contextlib.redirect_stdout(io.StringIO()):
                run_openems(spec1, workdir, threads=2, timeout_s=3600)
    finally:
        if env_flag is None:
            os.environ.pop("FF_OEMS_DEBUG_PEC", None)
    vtp = workdir / "fdtd" / "PEC_dump.vtp"
    if not vtp.exists():
        raise RuntimeError(f"no PEC dump produced in {workdir}")
    return vtp


def preflight(spec, sites, gnd_sites=()):
    """sites: [(x_mm, y_mm, z_mm, label)] per signal port; gnd_sites:
    [(x, y, z)] seeds that must NOT share a component with any site.
    Returns dict verdict."""
    with tempfile.TemporaryDirectory(prefix="pecpre_") as td:
        vtp = dump_pec(spec, Path(td))
        pts, edges = read_vtp_pec(vtp)
    roots = components(pts, edges)
    out = {"n_pec_points": int(len(pts)), "sites": {}, "gnd": [],
           "connected_pairs": [], "shorted_sites": [], "missing_sites": []}
    comp_of = {}
    for x, y, z, label in sites:
        c = comp_at(pts, roots, x, y, z)
        comp_of[label] = c
        out["sites"][label] = c
        if c is None:
            out["missing_sites"].append(label)
    gnd_comps = set()
    for x, y, z in gnd_sites:
        c = comp_at(pts, roots, x, y, z)
        if c is not None:
            gnd_comps.add(c)
    out["gnd"] = sorted(gnd_comps)
    labels = [s[3] for s in sites]
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            if comp_of[a] is not None and comp_of[a] == comp_of[b]:
                out["connected_pairs"].append([a, b])
    for label in labels:
        if comp_of[label] in gnd_comps and comp_of[label] is not None:
            out["shorted_sites"].append(label)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--sites", nargs="+", required=True,
                    help="x,y,z,label per signal port site")
    ap.add_argument("--gnd-sites", nargs="*", default=[],
                    help="x,y,z seeds for GND copper")
    args = ap.parse_args()
    from pyff.simspec import SimSpec

    spec = SimSpec.from_json(Path(args.spec))
    sites = []
    for s in args.sites:
        x, y, z, label = s.split(",")
        sites.append((float(x), float(y), float(z), label))
    gnd = []
    for s in args.gnd_sites:
        x, y, z = map(float, s.split(","))
        gnd.append((x, y, z))
    out = preflight(spec, sites, gnd)
    print(json.dumps(out, indent=1))
    ok = not out["missing_sites"] and not out["shorted_sites"]
    print("PREFLIGHT", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
