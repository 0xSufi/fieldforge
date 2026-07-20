# SPDX-License-Identifier: Apache-2.0
"""NF2FF analytic gate: Hertzian dipole surface fields on a box must
reproduce the textbook sin(theta) pattern (D=1.76 dB, phi-uniform)."""
import numpy as np

from pyff.nf2ff import C0, ETA0, directivity_db, far_field


def _dipole_faces(f=3e9, n=24):
    k = 2 * np.pi * f / C0
    side = 0.4 * C0 / f * 1e3
    ax = np.linspace(-side / 2, side / 2, n)

    def fields(pts_mm):
        r_m = pts_mm * 1e-3
        x, y, z = r_m[..., 0], r_m[..., 1], r_m[..., 2]
        r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
        th = np.arccos(np.clip(z / r, -1, 1))
        ph = np.arctan2(y, x)
        e = np.exp(-1j * k * r)
        Er = ETA0 / (2 * np.pi) * np.cos(th) * (
            1 / r ** 2 + 1 / (1j * k * r ** 3)) * e
        Eth = 1j * k * ETA0 / (4 * np.pi) * np.sin(th) * (
            1 / r + 1 / (1j * k * r ** 2) - 1 / (k ** 2 * r ** 3)) * e
        Hph = 1j * k / (4 * np.pi) * np.sin(th) * (
            1 / r + 1 / (1j * k * r ** 2)) * e
        rh = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph),
                       np.cos(th)], -1)
        thh = np.stack([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph),
                        -np.sin(th)], -1)
        phh = np.stack([-np.sin(ph), np.cos(ph), np.zeros_like(ph)], -1)
        return (Er[..., None] * rh + Eth[..., None] * thh,
                Hph[..., None] * phh * ETA0)

    faces = {}
    axes = {"x_lo": (0, -1), "x_hi": (0, 1), "y_lo": (1, -1),
            "y_hi": (1, 1), "z_lo": (2, -1), "z_hi": (2, 1)}
    for name, (axis, sign) in axes.items():
        A, B = np.meshgrid(ax, ax, indexing="ij")
        pts = np.zeros((n, n, 3))
        order = [i for i in range(3) if i != axis]
        pts[..., order[0]] = A
        pts[..., order[1]] = B
        pts[..., axis] = sign * side / 2
        E, H = fields(pts)
        faces[name] = {"E": E, "H": H, "pts_mm": pts,
                       "dA_mm2": (ax[1] - ax[0]) ** 2 * np.ones((n, n))}
    return faces, f


def test_dipole_pattern():
    faces, f = _dipole_faces()
    theta = np.linspace(0.05, np.pi - 0.05, 61)
    phi = np.linspace(0, 2 * np.pi, 73)
    Eth, Eph = far_field(faces, f, theta, phi)
    D = directivity_db(Eth, Eph, theta, phi)
    imax = np.unravel_index(np.argmax(D), D.shape)
    assert abs(np.degrees(theta[imax[0]]) - 90) < 5
    assert abs(D.max() - 1.76) < 0.15, D.max()
    assert D[30].max() - D[30].min() < 0.1          # phi-uniform
    pat = D[:, 0] - D[:, 0].max()
    ref = 20 * np.log10(np.sin(theta))
    assert np.max(np.abs(pat - (ref - ref.max()))) < 0.5
