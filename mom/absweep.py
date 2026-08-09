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


def _weights(h):
    """Bounded relative weighting (M3.8, closing the M3.7 ladder):
    unweighted LS fits the sharp benchmark filter to 0.21 dB
    worst-case (skirts under-weighted); 1/|S| floored at -80 dB
    lets skirt rows dominate at 1e4x (0.38 dB); 1/sqrt|S|
    destabilizes (10.7 dB). Flooring the weight at the -30 dB
    LEVEL bounds the row-norm ratio at ~32x - relative (~dB)
    accuracy down to the -30 dB skirts without letting noise-floor
    rows swamp the fit."""
    return 1.0 / np.maximum(np.abs(h), 10 ** (-30 / 20))


def _vf_once(s, h, poles):
    """One vector-fitting iteration: ALL responses stacked with a
    SHARED sigma (complex least squares - residues of complex
    poles are complex; positive-f evaluation only, so conjugate
    pairing is not enforced), inverse-magnitude weighted. Returns
    relocated poles."""
    npo = len(poles)
    npts, nresp = h.shape
    bas = _basis(s, poles)
    pb = bas[:, :npo]
    wt = _weights(h)
    a = np.zeros((npts * nresp, (npo + 1) * nresp + npo), complex)
    rhs = np.empty(npts * nresp, complex)
    for j in range(nresp):
        r0 = j * npts
        w = wt[:, j, None]
        a[r0:r0 + npts, j * (npo + 1):(j + 1) * (npo + 1)] = \
            bas * w
        a[r0:r0 + npts, -npo:] = -h[:, j, None] * pb * w
        rhs[r0:r0 + npts] = h[:, j] * wt[:, j]
    x, *_ = np.linalg.lstsq(a, rhs, rcond=None)
    ct = x[-npo:]
    # zeros of sigma = eigs(diag(poles) - ones * ct)
    am = np.diag(poles) - np.outer(np.ones(npo), ct)
    new = np.linalg.eigvals(am)
    new = np.where(new.real > 0, -new.conj(), new)
    return new


def _residues(s, h, poles):
    """Residues + d for each response with fixed poles (complex
    LS, inverse-magnitude weighted)."""
    bas = _basis(s, poles)
    wt = _weights(h)
    res = np.empty((len(poles) + 1, h.shape[1]), complex)
    for j in range(h.shape[1]):
        w = wt[:, j, None]
        x, *_ = np.linalg.lstsq(bas * w, h[:, j] * wt[:, j],
                                rcond=None)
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


def _pick_order(freqs, s_mats, orders, tol_db):
    """Smallest pole-pair count that SELF-fits every solved point
    within tol (M3.8). Leave-one-out CV was convicted here: its
    median over held-out points favors the smooth-skirt majority
    and picked 3 pairs for an N=3 resonant filter (0.83 dB);
    self-fit rejects underfit orders directly, and vector fitting
    parks genuinely unused poles harmlessly at higher orders."""
    freqs = np.asarray(freqs, float)
    for k in orders:
        try:
            m = fit_rational(freqs, s_mats, k)
        except np.linalg.LinAlgError:
            continue
        if max(_err_db(m(f), sm)
               for f, sm in zip(freqs, s_mats)) < tol_db:
            return k
    return orders[-1]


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
    excl_soft = (f1 - f0) / 100
    while True:
        # order by leave-one-out CV over a small candidate range
        # (M3.8); n2 >= 3 so the n and n-1 candidate models always
        # differ (equal orders read disagree = 0 = false
        # convergence)
        if npairs:
            n2 = max(3, npairs)
        else:
            hi = max(4, min(8, len(freqs) - 2))
            n2 = max(3, _pick_order(freqs, smat,
                                    list(range(3, hi + 1)),
                                    tol_db))
        try:
            m_a = fit_rational(freqs, smat, n2)
            m_b = fit_rational(freqs, smat, max(2, n2 - 1))
        except np.linalg.LinAlgError:
            # LAPACK gave up on this sample set (bridge3090 repaired-
            # board trap: SVD non-convergence at 6 points). More data
            # usually conditions the fit; otherwise report an unfit
            # sweep and let the caller fall back to a points sweep.
            info["fit_error"] = "LinAlgError in vector fit"
            if len(freqs) >= max_pts:
                info["solved"] = [float(f) for f in freqs]
                info["converged"] = False
                return None, freqs, info
            gaps = np.diff(freqs)
            fnew = float(freqs[int(np.argmax(gaps))]
                         + gaps.max() / 2)
            if verbose:
                print(f"  absweep: fit LinAlgError at {len(freqs)} "
                      f"pts, sampling {fnew / 1e9:.3f} GHz",
                      flush=True)
            freqs.append(fnew)
            smat.append(solve_fn(fnew))
            order = np.argsort(freqs)
            freqs = [freqs[i] for i in order]
            smat = [smat[i] for i in order]
            continue
        da = m_a(dense)
        db = m_b(dense)
        dis = np.array([_err_db(da[i], db[i])
                        for i in range(len(dense))])
        self_err = max(_err_db(m_a(f), sm)
                       for f, sm in zip(freqs, smat))
        viol = np.array([max(0.0, float(np.max(np.abs(m_a(f))))
                             - 1.0) for f in dense])
        info["disagree_db"].append(float(dis.max()))
        if verbose:
            print(f"  absweep: {len(freqs)} pts, disagree "
                  f"{dis.max():.3f} dB, self {self_err:.3f} dB",
                  flush=True)
        if (dis.max() < tol_db and self_err < tol_db
                and viol.max() < 1e-6) \
                or len(freqs) >= max_pts:
            break
        # exploration-weighted pick: disagreement discounted by
        # proximity to existing samples (a raw argmax clusters its
        # whole budget on one feature - convicted: 4 of 12 points
        # within 115 MHz while a skirt point missed the gate; a
        # HARD exclusion radius instead starves genuinely narrow
        # features)
        dmin = np.min(np.abs(dense[:, None]
                             - np.asarray(freqs)[None, :]), axis=1)
        score = dis * dmin / (dmin + excl_soft)
        # a passivity violation IS model error: sample where the
        # fit goes active so the next fit is pinned there
        # (convicted: 4% activity between samples, unclamped and
        # unsampled)
        score = score + 100.0 * viol * dmin / (dmin + excl_soft)
        fnew = float(dense[int(np.argmax(score))])
        if min(abs(fnew - f) for f in freqs) < (f1 - f0) / 600:
            break                 # nothing informative left
        freqs.append(fnew)
        smat.append(solve_fn(fnew))
        order = np.argsort(freqs)
        freqs = [freqs[i] for i in order]
        smat = [smat[i] for i in order]
    info["solved"] = [float(f) for f in freqs]
    info["converged"] = bool(dis.max() < tol_db
                             and self_err < tol_db)
    smax = float(max(np.max(np.abs(m_a(f))) for f in dense))
    if 1.0 < smax <= 1.02:
        # passivity clamp: a marginally active fit (rational
        # models overshoot slightly between samples) is scaled
        # back uniformly; > 2% active means the fit is wrong, so
        # it is reported, not hidden
        m_a.res *= (1.0 - 1e-6) / smax
        smax = float(max(np.max(np.abs(m_a(f))) for f in dense))
    info["max_smag"] = smax
    info["npairs"] = int(len(m_a.poles) // 2)
    return m_a, freqs, info
