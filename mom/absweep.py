# SPDX-License-Identifier: Apache-2.0
"""Adaptive band synthesis (M3.7, Sonnet-ABS-class).

Vector fitting (Gustavsen & Semlyen, IEEE Trans. Power Delivery
14(3), 1999) builds a rational S(f) model with COMMON stable poles
from a handful of solved points; adaptive sampling adds solve
points where two candidate models (n and n-1 pole pairs) disagree
most, until they agree within tol everywhere on the band and the
model reproduces every solved point. The solver is the expensive
oracle (~seconds/point on the GPU); the model evaluates in
microseconds.
"""
from __future__ import annotations

import numpy as np


def _basis(s, poles):
    npo = len(poles)
    a = np.empty((len(s), npo + 1), complex)
    for k, p in enumerate(poles):
        a[:, k] = 1.0 / (s - p)
    a[:, npo] = 1.0
    return a


def _vf_once(s, h, poles):
    """One vector-fitting iteration: ALL responses stacked with a
    SHARED sigma (complex least squares - residues of complex
    poles are complex; positive-f evaluation only, so conjugate
    pairing is not enforced). Returns relocated poles."""
    npo = len(poles)
    npts, nresp = h.shape
    bas = _basis(s, poles)
    pb = bas[:, :npo]
    a = np.zeros((npts * nresp, (npo + 1) * nresp + npo), complex)
    rhs = np.empty(npts * nresp, complex)
    for j in range(nresp):
        r0 = j * npts
        a[r0:r0 + npts, j * (npo + 1):(j + 1) * (npo + 1)] = bas
        a[r0:r0 + npts, -npo:] = -h[:, j, None] * pb
        rhs[r0:r0 + npts] = h[:, j]
    x, *_ = np.linalg.lstsq(a, rhs, rcond=None)
    ct = x[-npo:]
    # zeros of sigma = eigs(diag(poles) - ones * ct)
    am = np.diag(poles) - np.outer(np.ones(npo), ct)
    new = np.linalg.eigvals(am)
    new = np.where(new.real > 0, -new.conj(), new)
    return new


def _residues(s, h, poles):
    """Residues + d for each response with fixed poles (complex
    LS)."""
    bas = _basis(s, poles)
    res = np.empty((len(poles) + 1, h.shape[1]), complex)
    for j in range(h.shape[1]):
        x, *_ = np.linalg.lstsq(bas, h[:, j], rcond=None)
        res[:, j] = x
    return res


def _start_poles(f0, f1, npairs):
    fr = np.linspace(f0, f1, npairs)
    w = 2 * np.pi * fr
    return np.concatenate(
        [(-0.01 + 1j) * w, (-0.01 - 1j) * w])


class RationalS:
    """Fitted rational S(f): common poles, per-entry residues."""

    def __init__(self, poles, res, shape):
        self.poles = poles
        self.res = res
        self.shape = shape

    def __call__(self, f):
        s = 2j * np.pi * np.atleast_1d(f)
        npo = len(self.poles)
        a = np.empty((len(s), npo + 1), complex)
        for k, p in enumerate(self.poles):
            a[:, k] = 1.0 / (s - p)
        a[:, npo] = 1.0
        flat = a @ self.res
        out = flat.reshape(len(s), *self.shape)
        return out[0] if np.isscalar(f) else out


def fit_rational(freqs, s_mats, npairs, iters=6):
    """Vector-fit ALL S entries with common poles."""
    freqs = np.asarray(freqs, float)
    s = 2j * np.pi * freqs
    shape = s_mats[0].shape
    h = np.stack([m.reshape(-1) for m in s_mats])
    poles = _start_poles(freqs[0], freqs[-1], npairs)
    for _ in range(iters):
        poles = _vf_once(s, h, poles)
    res = _residues(s, h, poles)
    return RationalS(poles, res, shape)


def _err_db(a, b, floor=1e-8):
    """max per-entry |dB| difference where either side is above
    the floor (nulls excluded - dB of noise is meaningless)."""
    am, bm = np.abs(a), np.abs(b)
    m = (am > floor) | (bm > floor)
    if not np.any(m):
        return 0.0
    return float(np.max(np.abs(
        20 * np.log10(np.maximum(am[m], floor))
        - 20 * np.log10(np.maximum(bm[m], floor)))))


def absweep(solve_fn, f0, f1, tol_db=0.05, max_pts=16,
            npairs=None, verbose=False):
    """Adaptive band synthesis. solve_fn(f) -> S matrix (the
    expensive oracle). Returns (model, solved_freqs, info).
    Strategy: fit two candidate models (n and n-1 pole pairs);
    the next sample goes where they disagree most on a dense
    grid; stop when the models agree within tol_db everywhere
    AND both reproduce every solved point within tol_db."""
    freqs = list(np.linspace(f0, f1, 5))
    smat = [solve_fn(f) for f in freqs]
    dense = np.linspace(f0, f1, 601)
    info = {"solved": [], "disagree_db": []}
    while True:
        n2 = max(2, (npairs or max(3, len(freqs) // 2)))
        m_a = fit_rational(freqs, smat, n2)
        m_b = fit_rational(freqs, smat, max(2, n2 - 1))
        da = m_a(dense)
        db = m_b(dense)
        dis = np.array([_err_db(da[i], db[i])
                        for i in range(len(dense))])
        self_err = max(_err_db(m_a(f), sm)
                       for f, sm in zip(freqs, smat))
        info["disagree_db"].append(float(dis.max()))
        if verbose:
            print(f"  absweep: {len(freqs)} pts, disagree "
                  f"{dis.max():.3f} dB, self {self_err:.3f} dB",
                  flush=True)
        if (dis.max() < tol_db and self_err < tol_db) \
                or len(freqs) >= max_pts:
            break
        fnew = float(dense[int(np.argmax(dis))])
        # avoid resampling an existing point
        if min(abs(fnew - f) for f in freqs) < (f1 - f0) / 600:
            order = np.argsort(dis)[::-1]
            for idx in order:
                fnew = float(dense[int(idx)])
                if min(abs(fnew - f) for f in freqs) \
                        >= (f1 - f0) / 600:
                    break
        freqs.append(fnew)
        smat.append(solve_fn(fnew))
        order = np.argsort(freqs)
        freqs = [freqs[i] for i in order]
        smat = [smat[i] for i in order]
    info["solved"] = [float(f) for f in freqs]
    info["converged"] = bool(dis.max() < tol_db
                             and self_err < tol_db)
    info["max_smag"] = float(max(np.max(np.abs(m_a(f)))
                                 for f in dense))
    return m_a, freqs, info
