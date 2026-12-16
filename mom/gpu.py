# SPDX-License-Identifier: Apache-2.0
"""GPU dense-solve helpers for the shielded MoM (M3.5).

The fill itself is single-source: RooftopZ / MultiRooftopZ /
extend_with_vias take an array module (`xp`) and run identically on
numpy or cupy (see mom.rooftop / mom.via). This module owns the parts
that are GPU-policy, not physics:

  * env-flag plumbing (FF_MOM_GPU=1 routes solve_iports to cupy)
  * the mixed-precision dense solve: GeForce FP64 runs at 1/64 rate,
    so a complex128 LU on a 3090 LOSES to the 128-thread EPYC. The
    classic fix: factor in complex64 (FP32 ~ 35 TFLOPS), then
    iterative refinement with complex128 residuals through the
    ORIGINAL matrix - each step multiplies the error by
    O(eps_32 * cond), so a few steps reach float64-level solution
    accuracy for any matrix with cond << 1/eps_32 ~ 1e7. Falls back
    to a complex128 LU if refinement stalls (ill-conditioned)."""
from __future__ import annotations

import os

import numpy as np


def want_gpu():
    return os.environ.get("FF_MOM_GPU") == "1"


def get_cupy():
    import cupy
    return cupy


_USABLE = None


def gpu_usable():
    """(ok, reason): can cupy actually RUN a kernel on this device?

    `import cupy` succeeding proves nothing - a cupy wheel built for
    an older CUDA imports fine on a newer card and then dies on the
    first kernel launch with CUDA_ERROR_NO_BINARY_FOR_GPU (seen on an
    RTX 5070 Ti with cupy-cuda12x 13.6). So --gpu auto probes with the
    operations the fill really uses: a compiled elementwise complex
    kernel and a reduction. Cached per process."""
    global _USABLE
    if _USABLE is None:
        try:
            import cupy
            a = cupy.arange(4, dtype=cupy.float64)
            v = cupy.sqrt(cupy.asarray(a - 1.5, complex)).sum()
            complex(v)                       # force the host sync
            _USABLE = (True, "cupy device ok")
        except ImportError:
            _USABLE = (False, "cupy not installed")
        except Exception as e:              # noqa: BLE001
            first = (str(e).splitlines() or [""])[0]
            _USABLE = (False, f"{type(e).__name__}: {first}"[:160])
    return _USABLE


def _fgmres(matvec, prec, b, xp, tol, m=60, restarts=4,
            verbose=False):
    """Flexible GMRES (Saad): right-preconditioned, CGS2
    orthogonalization (two classical Gram-Schmidt passes as batched
    GEMVs - one host sync per iteration instead of one per basis
    vector; the reorthogonalization pass restores MGS-level
    stability), Givens least-squares. Tolerates a NOISY
    preconditioner (a complex64 LU apply carries eps32*cond
    backward noise - flexible storage of the preconditioned vectors
    makes that harmless where plain restarted GMRES falls apart).
    Residual is monotone by construction. Returns (x, rel, iters)."""
    bnorm = float(xp.linalg.norm(b))
    n = b.shape[0]
    x = prec(b)
    total = 0
    for outer in range(restarts):
        r = b - matvec(x)
        beta = float(xp.linalg.norm(r))
        if not np.isfinite(beta):
            return x, np.inf, total
        if beta / bnorm < tol:
            return x, beta / bnorm, total
        dt = r.dtype
        vv = xp.empty((m + 1, n), dt)
        zz = xp.empty((m, n), dt)
        vv[0] = r / beta
        h = np.zeros((m + 1, m), complex)
        cs = np.ones(m, complex)
        sn = np.zeros(m, complex)
        g = np.zeros(m + 1, complex)
        g[0] = beta
        k = 0
        for j in range(m):
            zj = prec(vv[j])
            zz[j] = zj
            w = matvec(zj).astype(dt, copy=False)
            vj = vv[:j + 1]
            hc = vj.conj() @ w
            w = w - vj.T @ hc
            hc2 = vj.conj() @ w              # CGS2 reorth pass
            w = w - vj.T @ hc2
            hcol = hc + hc2
            h[:j + 1, j] = (hcol.get() if hasattr(hcol, "get")
                            else hcol)
            hsub = float(xp.linalg.norm(w))
            h[j + 1, j] = hsub
            for i in range(j):                # apply old rotations
                t = cs[i] * h[i, j] + sn[i] * h[i + 1, j]
                h[i + 1, j] = (-np.conj(sn[i]) * h[i, j]
                               + np.conj(cs[i]) * h[i + 1, j])
                h[i, j] = t
            # new rotation zeroing h[j+1, j]
            a_, b_ = h[j, j], h[j + 1, j]
            rho = np.hypot(abs(a_), abs(b_))
            if rho == 0:
                k = j + 1
                break
            cs[j] = np.conj(a_) / rho
            sn[j] = np.conj(b_) / rho
            h[j, j] = rho
            h[j + 1, j] = 0.0
            g[j + 1] = -np.conj(sn[j]) * g[j]
            g[j] = cs[j] * g[j]
            k = j + 1
            total += 1
            if abs(g[j + 1]) / bnorm < tol or j == m - 1 \
                    or hsub == 0.0:
                break
            vv[j + 1] = w / hsub
        y = np.linalg.solve(h[:k, :k], g[:k]).astype(
            np.dtype(dt))
        x = x + zz[:k].T @ xp.asarray(y)
        if verbose:
            print(f"  fgmres outer {outer}: est rel "
                  f"{abs(g[k]) / bnorm:.2e} after {total} iters",
                  flush=True)
        if abs(g[k]) / bnorm < tol:
            break
    r = b - matvec(x)
    return x, float(xp.linalg.norm(r)) / bnorm, total


def solve_mixed(zz, rhs, xp, tol=1e-10, lam=1e-5, verbose=False):
    # tol 1e-10, not 1e-9: S-reciprocity lands at ~solver-tol on
    # multi-port nets (cp_main_cv_a read recip 1.7e-9 at tol 1e-9,
    # tripping the strict 1e-9 clean gate); the extra FGMRES
    # iteration costs ~0.1 s
    """Solve zz @ x = rhs on the GPU: symmetric diagonal
    equilibration (the MoM diagonal spans ~10 decades - rooftop vs
    via rows), complex64 LU factors, FGMRES-IR polish with the
    complex128 operator. Plain Richardson refinement DIVERGES on
    these matrices (cond > 1/eps32 even equilibrated - convicted on
    hackrf native, rel 6e-5 -> 1e-4 -> ...); flexible GMRES turns
    the noisy complex64 factor into a preconditioner instead of an
    iterator, so the FP64 work is one n^2 matvec per iteration -
    GeForce-friendly. CONSUMES zz (equilibrated in place). Returns
    (x, relres, n_iter); n_iter = -1 flags the complex128-LU
    fallback (FGMRES stalled)."""
    from cupyx.scipy.linalg import lu_factor, lu_solve
    d = xp.sqrt(xp.abs(xp.diagonal(zz)))
    d = xp.where(d > 0, d, 1.0)
    zz /= d[:, None]
    zz /= d[None, :]
    b_all = (rhs / d[:, None]).astype(complex)
    # Tikhonov shift on the c64 copy only: the equilibrated matrix
    # has unit-modulus diagonal but cond ~ 1e8 > 1/eps32, so an
    # UNshifted c64 U carries near-zero pivots whose triangular
    # solves overflow on Krylov directions. lam caps ||M^-1|| at
    # ~1/lam; FGMRES against the TRUE c128 operator absorbs the
    # (lam + eps32)-sized preconditioner defect at ~2 orders of
    # residual per iteration (measured on hackrf native).
    # F-order from birth: cupyx lu_factor needs column-major and
    # silently F-copies a C-order input even with overwrite_a -
    # a SECOND full c64 matrix. Peak drops n^2*8 bytes (convicted:
    # 28k-DOF edge-augmented Pozar hit 25.5 GB and OOM'd on 24 GB;
    # the assignment casts c128 -> c64 elementwise, no temp)
    a32 = xp.empty(zz.shape, xp.complex64, order='F')
    a32[...] = zz
    n_ = a32.shape[0]
    a32[xp.arange(n_), xp.arange(n_)] += xp.complex64(lam)
    lu, piv = lu_factor(a32, overwrite_a=True, check_finite=False)
    del a32

    def prec(v):
        return lu_solve((lu, piv), v.astype(xp.complex64),
                        check_finite=False).astype(complex)

    x = xp.empty_like(b_all)
    worst = 0.0
    iters = 0
    for c in range(b_all.shape[1]):
        xc, rel, it = _fgmres(lambda v: zz @ v, prec,
                              b_all[:, c], xp, tol,
                              verbose=verbose)
        if verbose:
            print(f"  col {c}: {it} iters rel {rel:.2e}",
                  flush=True)
        x[:, c] = xc
        worst = max(worst, rel if np.isfinite(rel) else np.inf)
        iters = max(iters, it)
    if not np.isfinite(worst) or worst > 1e-7:
        # stalled: exact c128 LU - on the HOST. The 128-thread
        # EPYC does a 24.5k zgetrf in ~34 s vs ~72 s for the
        # GeForce's 1/64-rate FP64; PCIe for the matrix is ~2 s.
        del lu, piv
        xh = np.linalg.solve(xp.asnumpy(zz), xp.asnumpy(b_all))
        x = xp.asarray(xh)
        r = b_all - zz @ x
        worst = float(xp.linalg.norm(r) / xp.linalg.norm(b_all))
        iters = -1
    return x / d[:, None], worst, iters
