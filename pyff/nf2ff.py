# SPDX-License-Identifier: Apache-2.0
"""Near-to-far-field transform (P1.5 tier V3 seed).

Surface equivalence on a closed box: Js = n x H, Ms = -n x E on the
box faces (frequency domain, from per-face time-series DFT), then the
free-space radiation integrals in the far-field approximation:

  N(theta,phi) = surf_int Js exp(+j k r'.rhat) dA
  L(theta,phi) = surf_int Ms exp(+j k r'.rhat) dA
  E_theta = -j k eta0/(4 pi R) (N_theta + L_phi/eta0)   (x e^{-jkR})
  E_phi   = -j k eta0/(4 pi R) (N_phi  - L_theta/eta0)

Validation target: openEMS nf2ff on the identical patch case within
1 dB (report p15_nf2ff).

Units: geometry in mm, f in Hz; internally SI. Fields are the
FieldForge normalized (eta0 = 1) values: H_SI = H_norm / eta0 with
E_SI = E_norm, so Js_SI = Js_norm/eta0 and the eta0 factors below use
that convention explicitly.
"""

from __future__ import annotations

import numpy as np

ETA0 = 376.730313668
C0 = 299_792_458.0

FACES = ("x_lo", "x_hi", "y_lo", "y_hi", "z_lo", "z_hi")
_NORMALS = {"x_lo": (-1, 0, 0), "x_hi": (1, 0, 0),
            "y_lo": (0, -1, 0), "y_hi": (0, 1, 0),
            "z_lo": (0, 0, -1), "z_hi": (0, 0, 1)}


def face_dft(frames, dt_frame_s, f_hz):
    """frames: (nt, ..., 6) time series of the 6 field comps on one
    face -> complex (..., 6) phasors at f_hz (single-bin DFT with a
    Hann window, normalized so a pure tone returns its amplitude)."""
    nt = frames.shape[0]
    w = np.hanning(nt)
    ph = np.exp(-2j * np.pi * f_hz * dt_frame_s * np.arange(nt))
    norm = np.sum(w) / 2.0
    return np.tensordot(w * ph, frames, axes=(0, 0)) / norm


def far_field(faces, f_hz, theta, phi):
    """faces: dict face_name -> dict with
        'E': (na, nb, 3) complex, 'H': (na, nb, 3) complex,
        'pts_mm': (na, nb, 3) float face point coords,
        'dA_mm2': (na, nb) float cell areas.
    theta, phi: 1D arrays (rad). Returns (E_theta, E_phi) complex
    arrays (ntheta, nphi), far-field pattern with the 1/R and e^{-jkR}
    factored out."""
    k = 2 * np.pi * f_hz / C0
    th = theta[:, None]
    ph_ = phi[None, :]
    rhat = np.stack([np.sin(th) * np.cos(ph_) * np.ones_like(ph_),
                     np.sin(th) * np.sin(ph_) * np.ones_like(ph_),
                     np.cos(th) * np.ones_like(ph_)], axis=-1)
    that = np.stack([np.cos(th) * np.cos(ph_) * np.ones_like(ph_),
                     np.cos(th) * np.sin(ph_) * np.ones_like(ph_),
                     -np.sin(th) * np.ones_like(ph_)], axis=-1)
    phat = np.stack([-np.sin(ph_) * np.ones_like(th),
                     np.cos(ph_) * np.ones_like(th),
                     np.zeros_like(th * ph_)], axis=-1)

    N = np.zeros(rhat.shape, dtype=complex)
    L = np.zeros(rhat.shape, dtype=complex)
    for name, f in faces.items():
        n = np.array(_NORMALS[name], dtype=float)
        E = f["E"]
        H = f["H"] / ETA0          # normalized H -> SI
        Js = np.cross(np.broadcast_to(n, E.shape), H)
        Ms = -np.cross(np.broadcast_to(n, E.shape), E)
        r_m = f["pts_mm"] * 1e-3
        dA = f["dA_mm2"][..., None] * 1e-6
        # phase = exp(+j k r'.rhat): loop over angle grid via tensordot
        rdotr = np.tensordot(rhat, r_m, axes=([-1], [-1]))  # (nt,np,na,nb)
        phase = np.exp(1j * k * rdotr)
        for comp in range(3):
            N[..., comp] += np.sum(phase * (Js[..., comp] * dA[..., 0]),
                                   axis=(-2, -1))
            L[..., comp] += np.sum(phase * (Ms[..., comp] * dA[..., 0]),
                                   axis=(-2, -1))
    Nth = np.sum(N * that, axis=-1)
    Nph = np.sum(N * phat, axis=-1)
    Lth = np.sum(L * that, axis=-1)
    Lph = np.sum(L * phat, axis=-1)
    pref = -1j * k / (4 * np.pi)
    E_th = pref * (ETA0 * Nth + Lph)
    E_ph = pref * (ETA0 * Nph - Lth)
    return E_th, E_ph


def directivity_db(E_th, E_ph, theta, phi):
    """Normalized radiation intensity in dB (peak = directivity-shaped;
    absolute gain calibration lands with the validation run)."""
    U = np.abs(E_th) ** 2 + np.abs(E_ph) ** 2
    dth = theta[1] - theta[0]
    dph = phi[1] - phi[0]
    P = np.sum(U * np.sin(theta)[:, None]) * dth * dph
    D = 4 * np.pi * U / max(P, 1e-30)
    return 10 * np.log10(np.maximum(D, 1e-12))
