# SPDX-License-Identifier: Apache-2.0
"""p40 K5: solve ONE frequency point of the bridge3090 pair on the
GPU and exit (crash-cycling driver pattern - binyu@server reboots
under sustained GPU load, so every invocation is a short burst
that leaves a durable .npz behind).

  python3 p40_point_solve.py --cache <bridge-cache.pkl> \
      --f-hz 3.2e9 --solver spectral --out points/prod_0007.npz

Loads the CACHED MomBoardModel (rasterization already paid),
applies the K5 material config (huray 0.5 roughness + per-frequency
Djordjevic stack pinned to the layer Dk / tan_d 0.02 at 1 GHz),
solves dense (GPU mixed LU) or spectral (K3 lossy matrix-free),
writes {s, freq, wall_s, iters, relres} and exits 0.
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pyff"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--f-hz", type=float, required=True)
    ap.add_argument("--solver",
                    choices=("dense", "spectral", "dense-hostlu",
                             "dense-gpulu", "dense-cpu"),
                    required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tan-d", type=float, default=0.02)
    args = ap.parse_args()

    import cupy
    from mom.board import solve_iports
    from mom.materials import debye_layers, huray
    from mom.shielded import Stack
    from mom.spectral import solve_iports_spectral

    t0 = time.time()
    out = Path(args.out)
    if out.exists():
        # an orphaned solve (ssh died, process survived) already
        # finished this point - never solve twice
        print(f"POINT_OK {args.f_hz / 1e9:.4f} GHz cached")
        return 0
    model = pickle.loads(Path(args.cache).read_bytes())
    ml = model.rz
    if hasattr(ml, "set_rough"):
        ml.set_rough(huray(0.5))
    ml.set_stack(Stack(debye_layers(ml.stack.layers, args.f_hz,
                                    args.tan_d), ml.stack.iface))
    info = {}
    if args.solver == "spectral":
        s, y, inf = solve_iports_spectral(model, args.f_hz,
                                          xp=cupy)
        info = {"iters": inf["iters"],
                "relres": [float(r) for r in inf["relres"]]}
    elif args.solver == "dense-hostlu":
        # GPU fill (the expensive modal sums, ~1 min at 150 W) +
        # HOST complex128 LU on the 128-thread EPYC (the 24*n^2
        # VRAM peak of the all-GPU mixed solve does not fit at
        # 32.6k DOFs; spectral FGMRES stagnates in the Ka
        # resonance forest per the banked M3.6 verdict). Numerics
        # identical to the CPU dense product path.
        import mom.rooftop as _rt
        from mom.ports import s_from_y
        from mom.rooftop import _free_pool
        from mom.via import extend_with_vias
        # gather-tile temps at _TILE=4096 spike ~10 GB next to the
        # 17 GB matrix (convicted: 23.9 GB pool OOM); 1024 keeps
        # the peak ~2.5 GB - tiling is exact at any size
        _rt._TILE = 1024
        ml = model.rz
        vias = model.meta["vias"] + model.meta["iports"]
        np_ = len(model.meta["iports"])
        nt = ml.n + len(vias)
        zz = cupy.zeros((nt, nt), complex)
        ml.assemble(args.f_hz, xp=cupy, out=zz[:ml.n, :ml.n])
        _free_pool(cupy)
        extend_with_vias(ml, args.f_hz, None, vias, xp=cupy,
                         out=zz)
        _free_pool(cupy)
        t_fill = time.time() - t0
        zz_h = cupy.asnumpy(zz)
        del zz
        _free_pool(cupy)
        n0 = ml.n + len(model.meta["vias"])
        rhs = np.zeros((nt, np_))
        for q in range(np_):
            rhs[n0 + q, q] = 1.0
        sol = np.linalg.solve(zz_h, rhs)
        y = sol[n0:n0 + np_, :]
        s = s_from_y(np.asarray(y))
        info = {"fill_gpu_s": round(t_fill, 1),
                "host_lu_s": round(time.time() - t0 - t_fill, 1)}
    elif args.solver == "dense-gpulu":
        # p40 K5 final form for the crash-prone server: every
        # SUSTAINED load stays on the 150 W-capped GPU (45 min of
        # capped GEMM proven stable); the host only parks the
        # c128 matrix and does memory-bound zgemv matvecs for the
        # FGMRES-IR polish. The 128-thread host GETRF of
        # dense-hostlu spiked the PSU and rebooted the box
        # (crash #3) - eliminated here. Same mixed-precision
        # numerics as mom.gpu.solve_mixed (c64 LU preconditioner
        # + c128 IR), rearranged across the PCIe boundary.
        import mom.rooftop as _rt
        from cupyx.scipy.linalg import lu_factor, lu_solve
        from mom.ports import s_from_y
        from mom.rooftop import _free_pool
        from mom.via import extend_with_vias
        _rt._TILE = 1024
        ml = model.rz
        vias = model.meta["vias"] + model.meta["iports"]
        np_ = len(model.meta["iports"])
        nt = ml.n + len(vias)
        zz = cupy.zeros((nt, nt), complex)
        ml.assemble(args.f_hz, xp=cupy, out=zz[:ml.n, :ml.n])
        _free_pool(cupy)
        extend_with_vias(ml, args.f_hz, None, vias, xp=cupy,
                         out=zz)
        _free_pool(cupy)
        t_fill = time.time() - t0
        # equilibrate on GPU, park the c128 operator on the host
        d = cupy.sqrt(cupy.abs(cupy.diagonal(zz)))
        d = cupy.where(d > 0, d, 1.0)
        zz /= d[:, None]
        zz /= d[None, :]
        zz_h = cupy.asnumpy(zz)
        del zz                 # free the c128 BEFORE the c64 factor
        _free_pool(cupy)       # lives - GPU peak max(17, 8.5) GB
        a32_h = zz_h.astype(np.complex64)      # host cast, no BLAS
        a32 = cupy.asarray(np.asfortranarray(a32_h))
        del a32_h
        a32[cupy.arange(nt), cupy.arange(nt)] += \
            cupy.complex64(1e-5)
        lu, piv = lu_factor(a32, overwrite_a=True,
                            check_finite=False)
        del a32
        t_lu = time.time() - t0 - t_fill
        d_h = cupy.asnumpy(d)
        n0 = ml.n + len(model.meta["vias"])
        y = np.empty((np_, np_), complex)
        worst, it_max = 0.0, 0
        # FGMRES, not Richardson: plain refinement DIVERGES on
        # these matrices (solve_mixed conviction). _fgmres is
        # xp-generic - host vectors + host matvec, GPU c64-LU
        # preconditioner through a PCIe round-trip closure
        # (vectors are 0.5 MB - negligible)
        from mom.gpu import _fgmres

        def mv(v):
            return zz_h @ v                # host, memory-bound

        def prec(v):
            return cupy.asnumpy(lu_solve(
                (lu, piv), cupy.asarray(v.astype(np.complex64)),
                check_finite=False)).astype(complex)

        for q in range(np_):
            b = np.zeros(nt, complex)
            b[n0 + q] = 1.0 / d_h[n0 + q]
            x, rel, it = _fgmres(mv, prec, b, np, 1e-10)
            worst = max(worst, rel)
            it_max = max(it_max, it)
            y[:, q] = (x / d_h)[n0:n0 + np_]
        if worst > 1e-7:
            raise SystemExit(f"IR stalled: relres {worst:.2e}")
        s = s_from_y(np.asarray(y))
        info = {"fill_gpu_s": round(t_fill, 1),
                "lu_gpu_s": round(t_lu, 1),
                "ir_relres": worst, "ir_steps": it_max}
    elif args.solver == "dense-cpu":
        # EPYC numpy path (the box tolerates CPU; thread count is
        # driven by OMP_NUM_THREADS from the caller)
        import os
        os.environ.pop("FF_MOM_GPU", None)
        s, y = solve_iports(model, args.f_hz)
    else:
        import os
        os.environ["FF_MOM_GPU"] = "1"
        s, y = solve_iports(model, args.f_hz)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, s=np.asarray(s, complex), f_hz=args.f_hz,
             solver=args.solver, wall_s=time.time() - t0,
             info=json.dumps(info))
    print(f"POINT_OK {args.f_hz / 1e9:.4f} GHz "
          f"{time.time() - t0:.1f}s {info.get('iters', '')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
