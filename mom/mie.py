# SPDX-License-Identifier: Apache-2.0
"""Exact Mie series: monostatic (backscatter) RCS of a PEC sphere.

Reference for the M3.1 gate. Convention: sigma/(pi a^2) as a function
of ka; the classic resonance-region curve (peak ~3.66 at ka~1)."""
from __future__ import annotations

import numpy as np
from scipy.special import spherical_jn, spherical_yn


def pec_sphere_backscatter(ka, n_terms=None):
    """sigma / (pi a^2) for a PEC sphere, exact series."""
    ka = float(ka)
    N = n_terms or max(10, int(ka + 4 * ka ** (1 / 3) + 10))
    n = np.arange(1, N + 1)
    jn = spherical_jn(n, ka)
    jnp = spherical_jn(n, ka, derivative=True)
    yn = spherical_yn(n, ka)
    ynp = spherical_yn(n, ka, derivative=True)
    hn = jn + 1j * yn
    # Riccati-Bessel derivatives: [x z_n(x)]' = z_n + x z_n'
    psi_p = jn + ka * jnp
    xi_p = hn + ka * (jnp + 1j * ynp)
    an = jn / hn                       # TM (from psi/xi at the surface)
    bn = psi_p / xi_p                  # TE
    s = np.sum((-1) ** n * (2 * n + 1) * (bn - an))
    return float(np.abs(s) ** 2 / ka ** 2)
