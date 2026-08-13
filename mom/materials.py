# SPDX-License-Identifier: Apache-2.0
"""Dispersive dielectrics + conductor surface roughness (K1, p40).

Djordjevic-Sarkar wideband Debye: under this codebase's e^{+jwt}
convention (loss = NEGATIVE imaginary part, eps = eps' - j eps''),

    eps(f) = eps_inf + a * ln[(f2 + jf) / (f1 + jf)]

is causal (its only singularities f = j f1, j f2 sit in the upper
half of the complex-f plane; e^{+jwt} needs analyticity in the lower
half). (a, eps_inf) are calibrated EXACTLY from (Dk, Df) at f_ref:
Im eps(f_ref) = a Im L(f_ref) and both unknowns are real, so

    a       = -Dk * Df / Im L(f_ref)
    eps_inf =  Dk - a * Re L(f_ref).

Between f1 and f2, Im L ~ -pi/2 (near-constant tan_d) and Re L falls
logarithmically (slow Dk droop) - the standard wideband-Debye shape.

Roughness: multiplicative K(f) >= 1 on the Leontovich Zs (applied to
the full complex Zs - resistance AND internal inductance - the
Simbeor/industry convention).
  hammerstad(rq_um): K = 1 + (2/pi) atan(1.4 (Rq/delta)^2), saturates
    at 2 - adequate below ~15 GHz / mild profiles.
  huray(r_um, sr): K = 1 + sr * 1.5 / (1 + d/r + d^2/(2 r^2)) with
    sphere radius r and surface ratio sr = N 4 pi r^2 / A_flat. sr is
    a FIT parameter; the default 2.0 is the cannonball-stack
    ballpark, not a measurement - pass vendor-fit values for real
    stackups.

kk_residual: numeric subtracted Kramers-Kronig reconstruction of
eps' from eps'' (log grid, regularized PV, analytic truncation-tail
correction) - the causality gate for p40_ka. The PV identity
int_0^inf dx/(x^2-w^2) = 0 makes the subtraction exact up to the
finite-grid tails, which are added back in closed form.
"""
from __future__ import annotations

import numpy as np

MU0 = 4.0e-7 * np.pi
_trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy 1.x/2.x


def _ds_l(f, f1, f2):
    f = np.asarray(f, float)
    return np.log((f2 + 1j * f) / (f1 + 1j * f))


def djordjevic(dk, df, f_ref=1.0e9, f1=1.0e4, f2=1.0e12):
    """Callable eps_r(f) (complex, Im <= 0), pinned to eps' = dk and
    tan_d = df at f_ref."""
    l_ref = _ds_l(f_ref, f1, f2)
    a = -dk * df / l_ref.imag
    eps_inf = dk - a * l_ref.real

    def eps(f):
        return eps_inf + a * _ds_l(f, f1, f2)

    eps.dk, eps.df, eps.f_ref = dk, df, f_ref
    eps.f1, eps.f2 = f1, f2
    eps.eps_inf, eps.a = float(eps_inf), float(a)
    return eps


def kk_residual(eps_fn, f_lo=1.0e8, f_hi=6.0e10, n_eval=25,
                n_grid=200001, x_min=1.0e2, x_max=1.0e16):
    """max |eps'_KK - eps'_model| / eps'_model over [f_lo, f_hi].

    Subtracted KK on a log grid:
      eps'(w) - eps_inf
        = (2/pi) int_0^inf [x e''(x) - w e''(w)] / (x^2 - w^2) dx
          + (2/pi) w e''(w) * T(w)
    where the regularized integrand is finite at x = w and T(w) is
    the analytic tail of the subtraction term outside [x_min, x_max]
    (the full PV integral of dx/(x^2-w^2) over [0, inf) vanishes):
      int dx/(x^2-w^2) = (1/2w) ln|(x-w)/(x+w)|.
    """
    x = np.logspace(np.log10(x_min), np.log10(x_max), n_grid)
    e2 = -np.imag(eps_fn(x))                     # eps'' >= 0
    eps_inf = float(np.real(eps_fn(1.0e18)))
    fs = np.logspace(np.log10(f_lo), np.log10(f_hi), n_eval)
    worst = 0.0
    for w in fs:
        e2w = float(-np.imag(eps_fn(w)))
        den = x * x - w * w
        num = x * e2 - w * e2w
        # regularized integrand: finite limit d/dx[x e''(x)]/(2w)
        # at x = w; patch the (at most one) grid point nearest the
        # singularity with that limit
        i0 = int(np.argmin(np.abs(x - w)))
        with np.errstate(divide="ignore", invalid="ignore"):
            g = num / den
        h = max(w * 1e-4, 1.0)
        dnum = ((x[i0] + h) * float(-np.imag(eps_fn(x[i0] + h)))
                - (x[i0] - h) * float(-np.imag(eps_fn(x[i0] - h)))) \
            / (2 * h)
        g[i0] = dnum / (x[i0] + w)
        val = _trapz(g, x)
        # analytic truncation tails of the subtraction term
        t_lo = (1.0 / (2 * w)) * np.log(abs((x_min - w) / (x_min + w)))
        t_hi = -(1.0 / (2 * w)) * np.log(abs((x_max - w) / (x_max + w)))
        val += w * e2w * (t_lo + t_hi)
        e1_kk = eps_inf + (2.0 / np.pi) * val
        e1_md = float(np.real(eps_fn(w)))
        worst = max(worst, abs(e1_kk - e1_md) / abs(e1_md))
    return float(worst)


def skin_depth(freq, sigma):
    return 1.0 / np.sqrt(np.pi * freq * MU0 * sigma)


def hammerstad(rq_um, sigma=5.8e7):
    """K(f) for RMS roughness Rq (um). Saturates at 2."""
    rq = rq_um * 1e-6

    def k(freq):
        d = skin_depth(freq, sigma)
        return 1.0 + (2.0 / np.pi) * np.arctan(1.4 * (rq / d) ** 2)

    k.model, k.rq_um = "hammerstad", rq_um
    return k


def huray(r_um, sr=2.0, sigma=5.8e7):
    """Single-term Huray snowball K(f): sphere radius r (um),
    surface ratio sr = N 4 pi r^2 / A_flat (fit parameter)."""
    r = r_um * 1e-6

    def k(freq):
        d = skin_depth(freq, sigma)
        return 1.0 + sr * 1.5 / (1.0 + d / r + d * d / (2 * r * r))

    k.model, k.r_um, k.sr = "huray", r_um, sr
    return k


def parse_roughness(spec, sigma=5.8e7):
    """CLI spec -> K(f) callable. 'hammerstad:RQ_UM' or
    'huray:R_UM[:SR]'; None/'' -> None (smooth)."""
    if not spec:
        return None
    parts = spec.split(":")
    if parts[0] == "hammerstad" and len(parts) == 2:
        return hammerstad(float(parts[1]), sigma=sigma)
    if parts[0] == "huray" and len(parts) in (2, 3):
        sr = float(parts[2]) if len(parts) == 3 else 2.0
        return huray(float(parts[1]), sr=sr, sigma=sigma)
    raise ValueError(f"bad roughness spec {spec!r} (want "
                     "hammerstad:RQ_UM or huray:R_UM[:SR])")


def debye_layers(base_layers, freq, tan_d, f_ref=1.0e9):
    """Per-frequency Stack layers: every dielectric layer (real base
    eps != 1) gets Djordjevic eps(f) pinned to (its base eps, tan_d)
    at f_ref; air layers stay lossless. base_layers = ((eps, t), ...)
    with eps the REAL design Dk (any constant-tan_d imag part is
    dropped via .real)."""
    out = []
    for e, t in base_layers:
        er = float(np.real(e))
        if er != 1.0:
            out.append((complex(djordjevic(er, tan_d, f_ref)(freq)),
                        t))
        else:
            out.append((1.0, t))
    return tuple(out)
