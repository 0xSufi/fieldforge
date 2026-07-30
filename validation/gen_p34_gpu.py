# SPDX-License-Identifier: Apache-2.0
"""M3.5 gauntlet v3 (GPU path) -> reports/p34_gpu.json.

The 13-net gauntlet through the GPU dense path (FF_MOM_GPU=1: cupy
single-source fill + mixed-precision LU) with per-net CPU-vs-GPU
wall + dS, the matrix-free spectral path for nets whose pour-metal
models exceed the dense budget, and Touchstone export per solved
net. Runs on the rig: needs cupy and FF_GEOMS_PKL (extracted on the
dev box, .m34_work/gauntlet_geoms.pkl)."""
import json
import os
import pickle
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pyff"))
sys.path.insert(0, str(ROOT / "validation"))
R = ROOT / "validation" / "reports"

from gen_p33_gauntlet import NETS  # noqa: E402

GPU_CAP = 32000        # complex128 + complex64 factors in 24 GB
F = 2.0e9
OUT = Path(os.environ.get("FF_P34_OUT", "/data2/fieldforge/p34"))


def touchstone(path, s, f):
    """Single-point Touchstone v1 (RI, 50 ohm)."""
    n = s.shape[0]
    lines = ["! FieldForge M3.5 GPU gauntlet, one point",
             "# HZ S RI R 50"]
    if n == 1:
        lines.append(f"{f:.6e} {s[0, 0].real:.9e} "
                     f"{s[0, 0].imag:.9e}")
    elif n == 2:
        o = (s[0, 0], s[1, 0], s[0, 1], s[1, 1])
        lines.append(f"{f:.6e} " + " ".join(
            f"{v.real:.9e} {v.imag:.9e}" for v in o))
    else:
        head = f"{f:.6e}"
        for i in range(n):
            row = s[i]
            for c0 in range(0, n, 4):
                vals = " ".join(f"{v.real:.9e} {v.imag:.9e}"
                                for v in row[c0:c0 + 4])
                lines.append(f"{head} {vals}" if head else
                             f"  {vals}")
                head = ""
    path.write_text("\n".join(lines) + "\n")


def _quality(s):
    sv = float(np.linalg.svd(s, compute_uv=False)[0])
    rec = float(np.max(np.abs(s - s.T))) if s.shape[0] > 1 else 0.0
    return sv, rec


def solve_both(m, name):
    """Dense CPU-vs-GPU on one model."""
    from mom.board import solve_iports
    os.environ.pop("FF_MOM_GPU", None)
    t0 = time.time()
    s_cpu, _ = solve_iports(m, F)
    w_cpu = round(time.time() - t0, 1)
    os.environ["FF_MOM_GPU"] = "1"
    t0 = time.time()
    s_gpu, _ = solve_iports(m, F)
    w_gpu = round(time.time() - t0, 1)
    os.environ.pop("FF_MOM_GPU", None)
    sv, rec = _quality(s_gpu)
    ds = float(np.max(np.abs(s_gpu - s_cpu)))
    touchstone(OUT / f"{name}.s{s_gpu.shape[0]}p", s_gpu, F)
    return {"solved_2ghz": True, "path": "gpu_dense",
            "wall_cpu_s": w_cpu, "wall_gpu_s": w_gpu,
            "speedup": round(w_cpu / max(w_gpu, 1e-9), 1),
            "ds_gpu_vs_cpu": ds, "passivity_sv": round(sv, 6),
            "recip": rec,
            "clean": bool(sv <= 1 + 1e-9 and rec < 1e-9
                          and ds < 1e-6)}


def solve_spectral(m, name):
    """Matrix-free bordered GMRES on the rig GPU."""
    import cupy
    from mom.spectral import solve_iports_spectral
    t0 = time.time()
    s, _, info = solve_iports_spectral(m, F, xp=cupy, tol=1e-7,
                                       maxiter=2400)
    wall = round(time.time() - t0, 1)
    sv, rec = _quality(s)
    relres = max(info["relres"])
    # iterative-solver quality standard, stated explicitly: an
    # S from a tol=1e-7 Krylov solve carries ~relres-level recip/
    # passivity error by construction - the strict dense gates
    # (recip < 1e-9) are only meaningful for direct solves, so
    # spectral rows never count toward solved_clean
    out = {"path": "spectral_gmres", "wall_gpu_s": wall,
           "gmres_iters": [int(i) for i in info["iters"]],
           "gmres_relres_max": relres,
           "passivity_sv": round(sv, 6), "recip": rec}
    if sv <= 1 + 1e-5 and rec < 1e-4 and relres < 1e-6:
        out.update(solved_2ghz=True, clean_iterative=True)
        touchstone(OUT / f"{name}.s{s.shape[0]}p", s, F)
    else:
        out["solve_blocked"] = (
            f"spectral GMRES stagnation: relres {relres:.1e} - "
            "Jacobi-only preconditioning plateaus ~1e-5 on the "
            "pour-metal EFIE (needs multilevel/near-field "
            "preconditioner - M3.6)")
    return out


def fill_gate():
    """Item-1 gate numbers on the hackrf native grid (24.5k)."""
    import cupy as cp
    from mom.board import board_to_mom_ml
    from mom.via import extend_with_vias
    cache = pickle.loads(
        Path(os.environ["FF_GEOMS_PKL"]).read_bytes())
    m = board_to_mom_ml(cache["hackrf_lna_c1"], cells_per_w=8,
                        dense_cap=None)
    ml = m.rz
    vias = m.meta["vias"] + m.meta["iports"]
    nt = ml.n + len(vias)

    def fill(xp):
        zz = xp.zeros((nt, nt), complex)
        ml.assemble(F, xp=xp, out=zz[:ml.n, :ml.n])
        extend_with_vias(ml, F, None, vias, xp=xp, out=zz)
        return zz

    ml.rz[0]._tables()
    t0 = time.time()
    zzc = fill(np)
    w_cpu = time.time() - t0
    zzg = fill(cp)                       # warm-up
    cp.cuda.Stream.null.synchronize()
    del zzg
    t0 = time.time()
    zzg = fill(cp)
    cp.cuda.Stream.null.synchronize()
    w_gpu = time.time() - t0
    rel = float(np.max(np.abs(cp.asnumpy(zzg) - zzc))
                / np.max(np.abs(zzc)))
    del zzg, zzc
    cp.get_default_memory_pool().free_all_blocks()
    return {"case": "hackrf_lna_c1 native 8 c/w, n=24490+2",
            "cpu_fill_s": round(w_cpu, 2),
            "gpu_fill_s": round(w_gpu, 2),
            "speedup": round(w_cpu / w_gpu, 1),
            "match_rel": rel,
            "gate": bool(w_cpu / w_gpu >= 20 and rel < 1e-10)}


def main():
    cache = pickle.loads(
        Path(os.environ["FF_GEOMS_PKL"]).read_bytes())
    from mom.board import BridgeError, board_to_mom_ml
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, board, nets in NETS:
        row = {"net": name}
        try:
            g = cache[name]
            m = board_to_mom_ml(g)
            row.update(status="mapped", n_dofs=m.rz.n,
                       iports=len(m.meta["iports"]))
            try:
                sel = m
                if m.rz.n > GPU_CAP:
                    m2 = board_to_mom_ml(g, pour_mode="drop")
                    if m2.rz.n <= GPU_CAP and len(
                            m2.meta["iports"]) >= 2:
                        sel = m2
                        row.update(pour_mode="drop",
                                   n_dofs_drop=m2.rz.n)
                    else:
                        sel = None
                if sel is not None:
                    if len(sel.meta["iports"]) >= 2:
                        row.update(**solve_both(sel, name))
                elif len(m.meta["iports"]) >= 2:
                    row.update(**solve_spectral(m, name))
            except Exception as e:               # noqa: BLE001
                row.update(solve_blocked=
                           f"solve: {type(e).__name__}: {e}"[:160])
        except BridgeError as e:
            row.update(status="blocked", reason=str(e)[:160])
        except Exception as e:                   # noqa: BLE001
            row.update(status="error",
                       reason=f"{type(e).__name__}: {e}"[:160])
            traceback.print_exc()
        print(json.dumps(row), flush=True)
        rows.append(row)
    rep = {"id": "p34_gpu",
           "gates": {"m35a_fill": fill_gate()},
           "map_table": rows}
    n_map = sum(1 for r in rows if r.get("status") == "mapped")
    n_solved = sum(1 for r in rows if r.get("clean"))
    rep["mapped_clean"] = n_map
    rep["solved_clean"] = n_solved
    rep["target_met"] = bool(n_solved >= 10)
    R.mkdir(exist_ok=True)
    (R / "p34_gpu.json").write_text(json.dumps(rep, indent=1))
    print(f"mapped {n_map}/13, solved {n_solved} clean on the GPU "
          f"paths, target (>=10): {rep['target_met']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
