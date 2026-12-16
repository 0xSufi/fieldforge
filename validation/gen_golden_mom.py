# SPDX-License-Identifier: Apache-2.0
"""Golden outputs for the refactor-sensitive product path (quality plan,
phase 3): the board bridge (mom.board.board_to_mom_ml), the product CLI
(python -m mom) and the FDTD material rasterizer.

  python validation/gen_golden_mom.py --bank    # (re)write the goldens
  python validation/gen_golden_mom.py --check   # compare, exit 1 on drift

The banked file (validation/golden/mom_goldens.npz) was generated from
commit 9336ec5 - the tree BEFORE the quality-plan refactors - so the
check proves the split bridge/CLI/rasterizer compute what the monoliths
did.

Two comparison modes:
  strict   (default for --check; FF_GOLDEN_STRICT=1 in the test)
           masks/meta/reports exact, numeric arrays to 1e-12. This is
           the refactor gate. It holds on the box + environment that
           banked the file: the original code is bitwise reproducible
           run to run there.
  portable (--portable; the test's default) numeric arrays to 1e-8,
           report floats to 1e-9 abs + 1e-4 rel, everything else exact.
           A different numpy/BLAS build moves S by ~1e-11 and the
           noise-floor report fields (recip ~1e-12) by more than their
           own size, so strict is not a cross-machine property.

tests/test_mom_golden.py runs the comparison in the mom tier.
Everything here is CPU and deterministic (--gpu off, fixed geometry).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "validation"))

GOLDEN = ROOT / "validation" / "golden" / "mom_goldens.npz"
S_TOL = 1e-12                 # strict: the refactor gate
S_TOL_PORTABLE = 1e-8         # across numpy/BLAS builds
JSON_ATOL, JSON_RTOL = 1e-9, 1e-4
# report fields that legitimately vary run to run
VOLATILE = ("wall_s", "solve_walls_s")


# ---------------------------------------------------------------- geometry

def _rect(xa, ya, xb, yb):
    from pyff.model import Polygon
    nm = 1_000_000
    return Polygon(outline=(
        (int(xa * nm), int(ya * nm)), (int(xb * nm), int(ya * nm)),
        (int(xb * nm), int(yb * nm)), (int(xa * nm), int(yb * nm))))


def microstrip_geom(a_mm=16.0, b_mm=8.4, w=(3.6, 4.8), pour_gap=None):
    """B.Cu plane + In1.Cu strip (the tests/test_mom_m34 fixture)."""
    from pyff.model import (BoardGeometry, CopperLayerGeometry,
                            LayerRole, Stackup, StackupLayer)
    st = Stackup(layers=(
        StackupLayer("In1.Cu", LayerRole.COPPER, 0, kicad_layer=1),
        StackupLayer("core1", LayerRole.DIELECTRIC_CORE, 1_000_000,
                     epsilon_r=2.2),
        StackupLayer("B.Cu", LayerRole.COPPER, 0, kicad_layer=34)))
    copper = [
        CopperLayerGeometry("In1.Cu", (_rect(0, w[0], a_mm, w[1]),),
                            net="SIG"),
        CopperLayerGeometry("B.Cu", (_rect(0, 0, a_mm, b_mm),),
                            net="GND")]
    if pour_gap is not None:
        copper.append(CopperLayerGeometry(
            "In1.Cu", (_rect(0, 0, a_mm, pour_gap[0]),
                       _rect(0, pour_gap[1], a_mm, b_mm)), net="GND"))
    return BoardGeometry(
        source="synthetic://m34", stackup=st,
        outline=_rect(0, 0, a_mm, b_mm),
        copper=tuple(copper), nets=("SIG", "GND"))


def padstack_geom():
    """The TC1 pad-stack trap (tests/test_mom_m39 level_pick fixture)."""
    from pyff.model import (BoardGeometry, CopperLayerGeometry,
                            LayerRole, Stackup, StackupLayer)
    die = [StackupLayer(f"core{i}", LayerRole.DIELECTRIC_CORE,
                        1_000_000, epsilon_r=4.0) for i in (1, 2, 3)]
    st = Stackup(layers=(
        StackupLayer("F.Cu", LayerRole.COPPER, 0, kicad_layer=3), die[0],
        StackupLayer("In1.Cu", LayerRole.COPPER, 0, kicad_layer=1), die[1],
        StackupLayer("In2.Cu", LayerRole.COPPER, 0, kicad_layer=2), die[2],
        StackupLayer("B.Cu", LayerRole.COPPER, 0, kicad_layer=34)))
    gnd = _rect(0, 0, 30.0, 24.0)
    return BoardGeometry(
        source="synthetic://padstack-trap", stackup=st,
        copper=(
            CopperLayerGeometry("F.Cu", (_rect(6, 11, 24, 13),),
                                net="SIG"),
            CopperLayerGeometry("In1.Cu", (gnd,), net="GND"),
            CopperLayerGeometry("In2.Cu", (_rect(6, 11.5, 7, 12.5),),
                                net="SIG"),
            CopperLayerGeometry("B.Cu", (gnd,), net="GND")),
        nets=("SIG", "GND"))


def fdtd_geom():
    """4-layer line with a holed plane and a via (tests/test_model)."""
    from pyff.model import (BoardGeometry, CopperLayerGeometry,
                            LayerRole, Polygon, PortSpec, Stackup,
                            StackupLayer, Via)
    st = Stackup(layers=(
        StackupLayer("F.Cu", LayerRole.COPPER, 35_000, kicad_layer=3),
        StackupLayer("prepreg 1", LayerRole.DIELECTRIC_PREPREG, 200_000,
                     epsilon_r=4.4, loss_tangent=0.02),
        StackupLayer("In1.Cu", LayerRole.COPPER, 35_000, kicad_layer=1),
        StackupLayer("core", LayerRole.DIELECTRIC_CORE, 1_065_000,
                     epsilon_r=4.6, loss_tangent=0.015),
        StackupLayer("In2.Cu", LayerRole.COPPER, 35_000, kicad_layer=2),
        StackupLayer("prepreg 2", LayerRole.DIELECTRIC_PREPREG, 200_000,
                     epsilon_r=4.4, loss_tangent=0.02),
        StackupLayer("B.Cu", LayerRole.COPPER, 35_000, kicad_layer=34)))
    trace = Polygon(outline=((0, 0), (10_000_000, 0),
                             (10_000_000, 300_000), (0, 300_000)))
    plane = Polygon(
        outline=((-1_000_000, -1_000_000), (11_000_000, -1_000_000),
                 (11_000_000, 1_300_000), (-1_000_000, 1_300_000)),
        holes=(((4_000_000, 100_000), (4_600_000, 100_000),
                (4_600_000, 500_000), (4_000_000, 500_000)),))
    return BoardGeometry(
        source="synthetic://four-layer-msl", stackup=st,
        copper=(CopperLayerGeometry("F.Cu", (trace,), net="SIG"),
                CopperLayerGeometry("In1.Cu", (plane,), net="GND")),
        vias=(Via(x_nm=500_000, y_nm=150_000, drill_nm=300_000,
                  diameter_nm=600_000, from_layer="F.Cu",
                  to_layer="In1.Cu", net="GND"),),
        ports=(PortSpec("P1", 0, 150_000, "F.Cu", "SIG"),),
        nets=("SIG", "GND"))


# ---------------------------------------------------------------- cases

def bridge_cases():
    """name -> (geometry, board_to_mom_ml kwargs, solve freq or None)."""
    import gen_p38_thick_board as tb
    import gen_p39_diff as gd
    thru = tb.thru_geom(12.0)
    return {
        "thru_pec": (thru, dict(cells_per_w=4), 2e9),
        "thru_lossy": (thru, dict(cells_per_w=4, sigma=5.8e7,
                                  tan_d=0.02), 2e9),
        "thru_thick35": (thru, dict(cells_per_w=4, thickness_um=35.0),
                         2e9),
        "thru_thick_stackup": (thru, dict(cells_per_w=4,
                                          thickness_um="stackup"), None),
        "msl_mask": (microstrip_geom(), dict(dx_mm=0.3), None),
        "msl_pour_mask": (microstrip_geom(pour_gap=(2.4, 6.0)),
                          dict(dx_mm=0.3), None),
        "msl_pour_drop": (microstrip_geom(pour_gap=(2.4, 6.0)),
                          dict(dx_mm=0.3, pour_mode="drop"), None),
        "padstack_deepest": (padstack_geom(), dict(cells_per_w=4), None),
        "padstack_area": (padstack_geom(), dict(cells_per_w=4,
                                                level_pick="area"), 2e9),
        "pair": (gd.coupled_geom(10.0), dict(cells_per_w=4), 2e9),
        "pair_lossy_thick": (gd.coupled_geom(10.0),
                             dict(cells_per_w=4, sigma=5.8e7, tan_d=0.02,
                                  thickness_um="stackup"), 2e9),
    }


def cli_cases():
    """name -> (geometry key, entry name, extra argv)."""
    return {
        "cli_single": ("thru", "tiny", ["--band", "2:2"]),
        "cli_single_pec": ("thru", "tiny", ["--band", "2:2",
                                            "--loss", "off"]),
        "cli_thick": ("thru", "tiny", ["--band", "2:2", "--thick"]),
        "cli_linear": ("thru", "tiny", ["--band", "1:3", "--sweep",
                                        "linear", "--points", "3"]),
        "cli_band": ("thru", "tiny", ["--band", "1:3", "--points", "5",
                                      "--grid", "11"]),
        "cli_materials": ("thru", "tiny", [
            "--band", "2:2", "--debye", "--roughness", "hammerstad:1.0"]),
        "cli_diff": ("pair", "pair", ["--band", "2:2", "--diff",
                                      "SIGP,SIGN"]),
        "cli_area": ("padstack", "trap", ["--band", "2:2",
                                          "--level-pick", "area"]),
    }


# ---------------------------------------------------------------- runners

def _jsonable(o):
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, complex):
        return [o.real, o.imag]
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    return o


def _write_cache(path, name, g):
    from pyff.geomcache import save_geometry_cache
    return save_geometry_cache(path.with_suffix(".ffgeo.json"), {name: g})


def run_bridge(out):
    from mom.board import board_to_mom_ml, solve_iports
    for key, (g, kw, f) in bridge_cases().items():
        m = board_to_mom_ml(g, **kw)
        for i, r in enumerate(m.rz.rz):
            out[f"bridge/{key}/mask_{i}"] = np.asarray(r.mask, bool)
        doc = {"n": int(m.rz.n), "ifaces": list(m.rz.ifaces),
               "ports": _jsonable(m.ports), "meta": _jsonable(m.meta)}
        out[f"bridge/{key}/json"] = np.array(
            json.dumps(doc, sort_keys=True))
        if f is not None:
            s, y = solve_iports(m, f)
            out[f"bridge/{key}/s"] = np.asarray(s, complex)
            out[f"bridge/{key}/y"] = np.asarray(y, complex)


def run_cli(out):
    import gen_p38_thick_board as tb
    import gen_p39_diff as gd
    from mom.cli import main as cli_main
    from mom.touchstone import read_touchstone
    geoms = {"thru": tb.thru_geom(12.0), "pair": gd.coupled_geom(10.0),
             "padstack": padstack_geom()}
    for key, (gk, name, extra) in cli_cases().items():
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            cache = _write_cache(td / "in", name, geoms[gk])
            argv = [str(cache), "--name", name, "--gpu", "off",
                    "--cells-per-w", "4", "--out", str(td / "o")] + extra
            with contextlib.redirect_stdout(io.StringIO()):
                rc = cli_main(argv)
            assert rc == 0, key
            rep = json.loads((td / "o" / f"{name}.report.json").read_text())
            for k in VOLATILE:
                rep.pop(k, None)
            n = rep["n_ports"]
            f, s = read_touchstone(td / "o" / rep["touchstone"], n)
            out[f"cli/{key}/f"] = f
            out[f"cli/{key}/s"] = s
            if rep.get("diff"):
                fm, sm = read_touchstone(
                    td / "o" / rep["diff"]["mm_touchstone"], n)
                out[f"cli/{key}/s_mm"] = sm
            out[f"cli/{key}/json"] = np.array(
                json.dumps(rep, sort_keys=True))


def run_raster(out):
    from pyff.canonical import LineSpec, microstrip_spec
    from pyff.ffdtd_driver import grid_tables_from_lines
    from pyff.ffdtd_solver import rasterize_materials
    g = fdtd_geom()
    lx = list(np.linspace(-1.0, 11.0, 41))
    ly = list(np.linspace(-1.0, 1.3, 13))
    lz = list(np.linspace(-0.3, 1.9, 23))
    spec = microstrip_spec(LineSpec(w_mm=2.8, h_mm=1.51, eps_r=4.5,
                                    length_mm=30, fmax_hz=6e9))
    cases = {
        "via_line": (g, lx, ly, lz, None),
        "via_line_lossy": (g, lx, ly, lz, 3e9),
        "coupon": (spec.geometry, list(spec.grid_x), list(spec.grid_y),
                   list(spec.grid_z), None),
    }
    for key, (geo, x, y, z, f0) in cases.items():
        t = grid_tables_from_lines(x, y, z)
        mat, eps, kap = rasterize_materials(geo, t, x, y, z,
                                            loss_f0_hz=f0)
        out[f"raster/{key}/mat"] = np.asarray(mat)
        out[f"raster/{key}/eps"] = np.asarray(eps, float)
        out[f"raster/{key}/kap"] = np.asarray(kap, float)


def compute(parts=("bridge", "cli", "raster")):
    out = {}
    if "bridge" in parts:
        run_bridge(out)
    if "cli" in parts:
        run_cli(out)
    if "raster" in parts:
        run_raster(out)
    return out


# ---------------------------------------------------------------- compare

def _json_diff(a, b, path="", strict=True):
    if type(a) is not type(b) and not (
            isinstance(a, (int, float)) and isinstance(b, (int, float))):
        return [f"{path}: type {type(a).__name__} != {type(b).__name__}"]
    if isinstance(a, dict):
        d = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                d.append(f"{path}.{k}: only in "
                         f"{'golden' if k in a else 'current'}")
            else:
                d += _json_diff(a[k], b[k], f"{path}.{k}", strict)
        return d
    if isinstance(a, list):
        if len(a) != len(b):
            return [f"{path}: len {len(a)} != {len(b)}"]
        d = []
        for i, (x, y) in enumerate(zip(a, b)):
            d += _json_diff(x, y, f"{path}[{i}]", strict)
        return d
    if a == b:
        return []
    if (not strict and isinstance(a, float) and isinstance(b, float)
            and abs(a - b) <= JSON_ATOL + JSON_RTOL * abs(a)):
        return []
    return [f"{path}: {a!r} != {b!r}"]


def compare(golden, current, strict=True):
    """-> (problems, stats). See the module docstring for the modes."""
    tol = S_TOL if strict else S_TOL_PORTABLE
    problems, worst, bitwise, n_num = [], 0.0, 0, 0
    for k in sorted(set(golden) | set(current)):
        if k not in golden or k not in current:
            problems.append(f"{k}: only in "
                            f"{'golden' if k in golden else 'current'}")
            continue
        a, b = np.asarray(golden[k]), np.asarray(current[k])
        if k.endswith("/json"):
            for d in _json_diff(json.loads(str(a[()])),
                                json.loads(str(b[()])), k, strict)[:8]:
                problems.append(d)
            continue
        if a.shape != b.shape:
            problems.append(f"{k}: shape {a.shape} != {b.shape}")
            continue
        if a.dtype.kind in "bui":
            if not np.array_equal(a, b):
                problems.append(f"{k}: {int(np.sum(a != b))} cells differ")
            continue
        n_num += 1
        if np.array_equal(a, b):
            bitwise += 1
            continue
        err = float(np.max(np.abs(a - b)))
        worst = max(worst, err)
        if not err <= tol:
            problems.append(f"{k}: max |d| {err:.3e} > {tol:g}")
    return problems, {"mode": "strict" if strict else "portable",
                      "numeric_arrays": n_num, "bitwise_equal": bitwise,
                      "worst_abs_diff": worst}


def load(path=GOLDEN):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--bank", action="store_true")
    g.add_argument("--check", action="store_true")
    ap.add_argument("--file", type=Path, default=GOLDEN)
    ap.add_argument("--portable", action="store_true",
                    help="cross-machine tolerances instead of strict")
    args = ap.parse_args(argv)
    cur = compute()
    if args.bank:
        args.file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.file, **cur)
        print(f"banked {len(cur)} arrays -> {args.file}")
        return 0
    problems, stats = compare(load(args.file), cur,
                              strict=not args.portable)
    print(json.dumps(stats))
    for p in problems:
        print("DRIFT", p)
    print("GOLDEN MATCH" if not problems else
          f"GOLDEN MISMATCH ({len(problems)})")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
