# SPDX-License-Identifier: Apache-2.0
"""Surface-impedance (SIBC) fit for conductor sheets (P1.2, ff-p12-main).

Thick-foil surface impedance (t >> delta, one face):
    Zs(w) = (1+j) sqrt(w mu / (2 sigma)) = sqrt(j w mu / sigma)
Copper 35 um foil: delta = 0.66/sqrt(f_GHz) um, so t/delta > 6 above
150 MHz - the thick-foil form holds over the whole SI band.

Rational fit of sqrt(s):  sqrt(s) ~ r_inf + sum_p r_p s/(s + p_p)
with log-spaced poles and least-squares residues on a log frequency
grid (the s/(s+p) basis is well conditioned for sqrt - unlike the
Debye basis, a plain lstsq is stable here; measured <0.5% over 3
decades with 6 poles).

Time-domain recursive convolution (per sheet cell, per tangential
component), exponential integrator:
    E_t^{n+1} = Zs0 * Js + sum_p psi_p,
    psi_p <- A_p psi_p + B_p Js,        A_p = exp(-p_p dt)
    Zs0 = r_inf + sum_p r_p (1 - B_p'/..)   [see ade export below]
where Js is the sheet current from the adjacent H planes.

Normalized units: the kernels use eta0 = 1, c = 1, lengths in grid
scale units. Zs_norm = Zs_SI / eta0; w_norm = w_SI * scale_mm / c0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ETA0 = 376.730313668
C0_MM_S = 299_792_458_000.0
MU0 = 4e-7 * np.pi


@dataclass
class SibcFit:
    r_inf: float                # normalized instantaneous term
    r: np.ndarray               # normalized residues
    p: np.ndarray               # pole rates, normalized 1/time
    k_scale: float              # sqrt(mu/(sigma)) prefactor, normalized

    def zs_norm(self, w_norm):
        """Fitted Zs (normalized) at normalized angular frequency."""
        s = 1j * np.asarray(w_norm, dtype=np.float64)
        return self.k_scale * (self.r_inf
                               + np.sum(self.r[:, None] * s[None, :]
                                        / (s[None, :] + self.p[:, None]),
                                        axis=0))

    def zs_exact_norm(self, w_norm):
        w = np.asarray(w_norm, dtype=np.float64)
        return self.k_scale * np.sqrt(1j * w)

    def ade(self, dt_norm: float):
        """(zs0, A[], B[]) for the recursive-convolution update.

        Js convolved with zs(t): with exponential integration of each
        pole branch s/(s+p) = 1 - p/(s+p):
            contribution = r_q Js - [state_q],
            state_q <- A_q state_q + r_q (1 - A_q) Js
        so E = k (r_inf + sum r_q) Js - k sum state_q, states updated
        with the CURRENT Js after use.
        """
        A = np.exp(-self.p * dt_norm)
        zs0 = self.k_scale * (self.r_inf + float(np.sum(self.r)))
        B = (self.k_scale * self.r * (1.0 - A))
        return float(zs0), A.astype(np.float64), B.astype(np.float64)


def fit_sibc(sigma_s_per_m: float, f_lo_hz: float, f_hi_hz: float,
             scale_mm: float, n_poles: int = 6) -> SibcFit:
    """Fit normalized Zs(w) for a conductor over [f_lo, f_hi]."""
    t_unit = scale_mm / C0_MM_S                      # seconds per norm-time
    w_lo = 2 * np.pi * f_lo_hz * t_unit
    w_hi = 2 * np.pi * f_hi_hz * t_unit
    # sqrt(s) fit on the normalized band (dimensionless shape function)
    poles = np.logspace(np.log10(w_lo / 3), np.log10(w_hi * 3), n_poles)
    w = np.logspace(np.log10(w_lo), np.log10(w_hi), 200)
    s = 1j * w
    target = np.sqrt(s)
    basis = s[:, None] / (s[:, None] + poles[None, :])
    A = np.hstack([np.ones((len(w), 1)), basis])
    M = np.vstack([A.real, A.imag])
    y = np.concatenate([target.real, target.imag])
    coef, *_ = np.linalg.lstsq(M, y, rcond=None)
    r_inf, r = float(coef[0]), coef[1:]

    # prefactor: Zs = sqrt(j w_SI mu / sigma) / eta0, w_SI = w_norm/t_unit
    k = np.sqrt(MU0 / (sigma_s_per_m * t_unit)) / ETA0
    return SibcFit(r_inf=r_inf, r=np.asarray(r), p=poles, k_scale=float(k))
